"""Training loop for the U-Net on the LGG FLAIR dataset.

Scope, stated plainly. Present: class balancing (a weighted sampler over slices
plus a positive-class weight in the loss), pooled Dice/IoU on a patient-level
validation split, and best-val-Dice checkpoint selection -- which is load
bearing rather than a nicety, because with no LR schedule the curve is noisy
enough that the final epoch is not reliably the best one.

Absent: augmentation, LR schedule, gradient clipping, early stopping, and any
held-out test split. The validation split is used to select the checkpoint, so
the numbers this produces are real measurements but not a clean generalisation
estimate. See PLAN.md for the full run and its caveats.

Run it on the 5-patient debug subset (the package is not installed; `src` goes
on the path the same way `pyproject.toml` puts it there for pytest):

    PYTHONPATH=src python -m unet_seg.train --patients 5 --epochs 1
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from unet_seg.data import (
    LGGSegmentationDataset,
    discover_patients,
    patient_level_split,
)
from unet_seg.model import MASK_THRESHOLD, UNet

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "kaggle_3m"


# --- loss --------------------------------------------------------------------


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """1 - soft Dice, computed per image and averaged over the batch.

    "Soft" because it uses the sigmoid probabilities directly rather than a
    thresholded mask — thresholding has zero gradient, so a hard Dice cannot be
    optimised. `eps` smooths both numerator and denominator, which keeps the
    all-empty case (empty mask, empty prediction) at a loss of 0 instead of 0/0.
    """
    probabilities = torch.sigmoid(logits)
    dims = tuple(range(1, logits.ndim))  # everything but the batch axis
    intersection = (probabilities * targets).sum(dims)
    cardinality = probabilities.sum(dims) + targets.sum(dims)
    dice = (2.0 * intersection + eps) / (cardinality + eps)
    return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """BCE + soft Dice, with an optional positive-class weight on the BCE term.

    The two terms fail in opposite directions, which is the reason to sum them.
    Most slices here are mostly background, so BCE alone is minimised well by
    predicting background everywhere; Dice pushes against exactly that. Dice
    alone is unstable when the target is empty and gives a weak signal early in
    training, which is where BCE's dense per-pixel gradient carries it.

    `pos_weight` scales the loss on foreground pixels, countering the ~1%
    foreground rate. Deliberately *not* set from the raw pixel statistics: the
    balanced sampler (see `make_balanced_sampler`) already lifts tumour slices
    to ~50% of what the model sees, so the loss faces a much milder imbalance
    than the raw numbers suggest. A pos_weight derived from raw stats would
    over-correct on top of the sampler and buy false positives. Treated as a
    tunable knob, starting low.

    The failure signature to watch for is pooled val Dice plateauing low while
    train loss keeps falling — that is over-prediction of foreground, and the
    fix is a *lower* pos_weight, not more epochs.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: float | None = None,
    ) -> None:
        super().__init__()
        # BCEWithLogitsLoss registers pos_weight as its own buffer, so moving
        # this module with `.to(device)` carries the weight along with it —
        # a plain float attribute would leave it on the CPU and fail at loss
        # time. The loss must therefore be `.to(device)`d like the model.
        weight = None if pos_weight is None else torch.tensor(float(pos_weight))
        self.bce = nn.BCEWithLogitsLoss(pos_weight=weight)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return (
            self.bce_weight * self.bce(logits, targets)
            + self.dice_weight * soft_dice_loss(logits, targets)
        )


# --- metrics -----------------------------------------------------------------


@dataclass
class SegmentationMetrics:
    """Dice and IoU accumulated over a whole split, not averaged per image.

    This is a deliberate choice and it changes the number materially. Roughly
    two thirds of LGG slices contain no abnormality at all. Under a per-image
    average, every one of those slices scores ~1.0 whenever the model correctly
    predicts nothing, and the mean becomes a report on how often the model says
    "empty" — a model that *always* says empty would score around 0.65. Pooling
    intersections and cardinalities across the split instead means empty slices
    can only ever hurt (via false positives) and the score reflects agreement on
    the pixels that actually matter.

    Both metrics are monotonic in each other, so they will rise and fall
    together; IoU is reported because it is the stricter of the two and is what
    most segmentation literature outside medical imaging quotes.
    """

    intersection: float = 0.0
    prediction_sum: float = 0.0
    target_sum: float = 0.0

    def update(
        self, logits: torch.Tensor, targets: torch.Tensor, threshold: float = MASK_THRESHOLD
    ) -> None:
        predictions = (torch.sigmoid(logits) > threshold).float()
        self.intersection += float((predictions * targets).sum())
        self.prediction_sum += float(predictions.sum())
        self.target_sum += float(targets.sum())

    @property
    def dice(self) -> float:
        denominator = self.prediction_sum + self.target_sum
        # No foreground anywhere in truth or prediction: perfect agreement.
        return 1.0 if denominator == 0 else 2.0 * self.intersection / denominator

    @property
    def iou(self) -> float:
        union = self.prediction_sum + self.target_sum - self.intersection
        return 1.0 if union == 0 else self.intersection / union


# --- train / eval ------------------------------------------------------------


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """One pass over the training split. Returns mean loss per sample."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        # Weight by batch size: the last batch is usually short, so a plain mean
        # over batches would over-weight it.
        total_loss += loss.detach().item() * images.size(0)
        total_samples += images.size(0)

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, SegmentationMetrics]:
    """Loss and pooled Dice/IoU over the validation split."""
    model.eval()
    metrics = SegmentationMetrics()
    total_loss = 0.0
    total_samples = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        total_loss += float(criterion(logits, masks)) * images.size(0)
        total_samples += images.size(0)
        metrics.update(logits, masks)

    return total_loss / max(total_samples, 1), metrics


# --- wiring ------------------------------------------------------------------


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tumour_flags(dataset: LGGSegmentationDataset) -> np.ndarray:
    """Boolean per slice: does this mask contain any foreground?

    Reads every mask once (~40 s for the full train split). Only the mask files
    are touched, not the images, and the result is computed once per run rather
    than per epoch.
    """
    flags = np.empty(len(dataset), dtype=bool)
    for i, pair in enumerate(dataset.slices):
        flags[i] = bool(np.any(np.asarray(Image.open(pair.mask_path)) > 0))
    return flags


def make_balanced_sampler(
    flags: np.ndarray, tumour_fraction: float = 0.5, seed: int = 0
) -> WeightedRandomSampler:
    """Sampler that draws tumour-bearing slices at `tumour_fraction` of a batch.

    Empty slices are **kept, not discarded**. They are real inference inputs —
    roughly two thirds of any scan — and the model has to learn to predict
    nothing on them. Dropping them would produce a model that lights up on
    every empty slice it meets. This reweights how often each kind is drawn; it
    does not remove anything.

    Sampling is with replacement over `len(flags)` draws, so an "epoch" stays
    the same length but is no longer a strict pass over the data: some tumour
    slices appear more than once, some empty slices not at all. That is the
    intended trade and it applies to *training only* — the val loader is left
    at the true 34.9% distribution so the reported metric describes the real
    problem, not the resampled one.
    """
    if not 0.0 < tumour_fraction < 1.0:
        raise ValueError(f"tumour_fraction must be in (0, 1), got {tumour_fraction}")
    n_tumour = int(flags.sum())
    n_empty = len(flags) - n_tumour
    if n_tumour == 0 or n_empty == 0:
        raise ValueError(
            f"need both classes to balance, got {n_tumour} tumour / {n_empty} empty"
        )

    # Per-sample weight = share of the target mass / how many share it.
    weights = np.where(
        flags, tumour_fraction / n_tumour, (1.0 - tumour_fraction) / n_empty
    )
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(flags),
        replacement=True,
        generator=generator,
    )


def build_loaders(
    data_root: Path,
    n_patients: int | None,
    batch_size: int,
    val_fraction: float,
    seed: int,
    num_workers: int,
    tumour_fraction: float | None = 0.5,
) -> tuple[DataLoader, DataLoader, list[str], list[str]]:
    """Patient-level split, then a loader per side.

    The split runs on patient ids before any dataset is constructed, so there is
    exactly one place the train/val boundary is drawn — see `data.py`.

    `tumour_fraction=None` disables balancing and shuffles normally.
    """
    all_ids = sorted(discover_patients(data_root))
    if n_patients is not None:
        # Sorted-then-truncated, so `--patients 5` names the same 5 every run.
        all_ids = all_ids[:n_patients]

    train_ids, val_ids = patient_level_split(all_ids, val_fraction=val_fraction, seed=seed)
    train_ds = LGGSegmentationDataset.from_root(data_root, train_ids)
    val_ds = LGGSegmentationDataset.from_root(data_root, val_ids)

    if tumour_fraction is None:
        sampler, shuffle = None, True
    else:
        flags = tumour_flags(train_ds)
        print(
            f"train balance: {int(flags.sum())} tumour / {int((~flags).sum())} empty "
            f"-> sampling at {tumour_fraction:.0%} tumour"
        )
        sampler, shuffle = make_balanced_sampler(flags, tumour_fraction, seed), False

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
    )
    # No sampler here, ever: val must stay at the true class distribution.
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, train_ids, val_ids


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--patients",
        type=int,
        default=None,
        help="use only the first N patients by sorted id (default: all 110)",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-width", type=int, default=32)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=4.0,
        help="BCE positive-class weight. Kept low because the sampler already "
        "balances slices; raise only if the model under-predicts foreground",
    )
    parser.add_argument(
        "--tumour-fraction",
        type=float,
        default=0.5,
        help="share of sampled training slices that are tumour-bearing "
        "(default 0.5); use --no-balance to sample naturally instead",
    )
    parser.add_argument(
        "--no-balance",
        action="store_true",
        help="disable the balanced sampler (train on the natural 34.9%% tumour rate)",
    )
    parser.add_argument(
        "--save-to",
        type=Path,
        default=None,
        help="optional path to write weights to; best-val-Dice epoch is kept",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=None,
        help="optional CSV to append the per-epoch curve to",
    )
    args = parser.parse_args(argv)

    seed_everything(args.seed)
    device = resolve_device(args.device)

    train_loader, val_loader, train_ids, val_ids = build_loaders(
        args.data_root,
        args.patients,
        args.batch_size,
        args.val_fraction,
        args.seed,
        args.num_workers,
        tumour_fraction=None if args.no_balance else args.tumour_fraction,
    )

    model = UNet(in_channels=1, out_channels=1, base_width=args.base_width).to(device)
    # .to(device) matters here: the loss carries pos_weight as a buffer.
    criterion = BCEDiceLoss(pos_weight=args.pos_weight).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device: {device}   params: {n_params:,}   pos_weight: {args.pos_weight}")
    print(f"train: {len(train_ids)} patients / {len(train_loader.dataset)} slices")
    print(f"val:   {len(val_ids)} patients / {len(val_loader.dataset)} slices")

    if args.history is not None:
        args.history.parent.mkdir(parents=True, exist_ok=True)
        with args.history.open("w", newline="") as fh:
            csv.writer(fh).writerow(
                ["epoch", "train_loss", "val_loss", "val_dice", "val_iou", "seconds"]
            )

    best_dice = -1.0
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, metrics = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - started

        print(
            f"epoch {epoch:>3}  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  "
            f"val_dice {metrics.dice:.4f}  val_iou {metrics.iou:.4f}  [{elapsed:.0f}s]",
            flush=True,
        )
        if args.history is not None:
            with args.history.open("a", newline="") as fh:
                csv.writer(fh).writerow(
                    [
                        epoch,
                        f"{train_loss:.6f}",
                        f"{val_loss:.6f}",
                        f"{metrics.dice:.6f}",
                        f"{metrics.iou:.6f}",
                        f"{elapsed:.1f}",
                    ]
                )

        # Keep the best-val-Dice weights, not the last epoch's. With no LR
        # schedule the curve is noisy, and the final epoch is not reliably the
        # best one.
        if args.save_to is not None and metrics.dice > best_dice:
            best_dice = metrics.dice
            args.save_to.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.save_to)

    if args.save_to is not None:
        print(f"best val Dice {best_dice:.4f} -> weights at {args.save_to}")


if __name__ == "__main__":
    main()
