"""Score the held-out test split — once.

This is a **separate entry point on purpose**. `train.py` records the test
patient ids and builds no loader for them; this module is the only place in the
codebase that loads and scores them. Keeping it out of the training path means
training can never reach the test set by accident — the discipline is structural,
not remembered. Running this is *irreversible*: once the test split has been
looked at it stops being a clean estimate of generalisation and there is no
second one, so this is meant to be run deliberately, once, against a checkpoint
chosen before looking.

The checkpoint under test is `models/unet_v2.pt` (epoch 18 of the v2 run, the
best-val-Dice epoch — selected on the *val* split, before this number existed).

What it reports and why:

* **Pooled Dice and IoU** over the 16 test patients — the same pixel-weighted
  metric the rest of the project quotes (see `train.SegmentationMetrics`), so the
  headline is comparable in *kind* to v1/v2's val numbers even though it is not
  comparable in value (those are selection statistics on different splits).
* **A per-patient cluster bootstrap CI**, resampling *patients* and not slices.
  Slices within one scan are near-duplicates; resampling them would fabricate
  precision the data does not contain. At n=16 the interval is wide by
  construction — expect roughly ±0.11 — which is the finding, not a defect: it is
  wider than any gain v2 plausibly delivers over v1, so this number cannot
  separate the two models.
* **Per-patient min / median / max** pooled Dice. The distribution *is* the
  finding — v1's per-patient Dice ran 0.10–0.95 — and a single pooled scalar
  hides it completely.

Before scoring, a **manifest gate** re-derives the split from the seed and
fractions recorded in `models/split_v2.json` and refuses to run unless all three
id lists reproduce exactly. That is what guarantees the set being scored here is
the set that was held out, and not some drifted re-derivation of it.

    PYTHONPATH=src python -m unet_seg.heldout_eval
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from unet_seg.data import (
    LGGSegmentationDataset,
    discover_patients,
    stratified_patient_split,
)
from unet_seg.failure_analysis import SliceRecord, collect_records, pooled_dice_iou
from unet_seg.model import MASK_THRESHOLD, UNet

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = _ROOT / "data" / "kaggle_3m"
DEFAULT_MANIFEST = _ROOT / "models" / "split_v2.json"
# The one checkpoint this is meant to score, named here rather than left to the
# caller so "score exactly one, chosen before looking" is the default and not a
# thing to remember. Epoch 18 of the v2 run; selected on the val split.
DEFAULT_CHECKPOINT = _ROOT / "models" / "unet_v2.pt"

# Bootstrap defaults. 10,000 resamples makes the percentile endpoints stable to
# the fourth decimal across seeds; seed 0 makes the reported interval itself
# reproducible rather than jittering run to run.
DEFAULT_BOOTSTRAP = 10_000
DEFAULT_BOOTSTRAP_SEED = 0
DEFAULT_CI = 95.0


def verify_manifest(
    data_root: Path, manifest_path: Path
) -> tuple[list[str], dict]:
    """Re-derive the split and confirm it reproduces the manifest exactly.

    Returns the test patient ids and the parsed manifest on success. Raises on
    any mismatch: if the split the current code produces has drifted from the one
    recorded when the checkpoint was trained, then "the test set" is no longer a
    well-defined object and nothing downstream should run.
    """
    manifest = json.loads(manifest_path.read_text())
    all_ids = sorted(discover_patients(data_root))
    split = stratified_patient_split(
        all_ids,
        val_fraction=manifest["val_fraction"],
        test_fraction=manifest["test_fraction"],
        seed=manifest["seed"],
    )

    print("Manifest gate")
    print(f"  manifest          {manifest_path}")
    print(f"  discovered        {len(all_ids)} patients")
    mismatches = []
    for name in ("train", "val", "test"):
        derived = list(getattr(split, name))
        recorded = list(manifest[name])
        match = derived == recorded
        if not match:
            mismatches.append(name)
        print(
            f"  {name:<5s}             derived {len(derived):>3d} / recorded "
            f"{len(recorded):>3d}   {'OK' if match else 'MISMATCH'}"
        )

    if mismatches:
        raise SystemExit(
            "Manifest gate FAILED: re-deriving the split from seed "
            f"{manifest['seed']} does not reproduce {', '.join(mismatches)} in "
            f"{manifest_path}. The recorded test set and the code-derived one "
            "have diverged; refusing to score a set that is not the one held out."
        )
    print("  all three id lists reproduce exactly")
    return list(split.test), manifest


# --- per-patient aggregation -------------------------------------------------


def per_patient_counts(
    records: list[SliceRecord],
) -> dict[str, tuple[int, int, int]]:
    """patient_id -> (tp, pred_area, gt_area) summed over that patient's slices.

    Pooling happens *within* a patient here — every slice of a scan, tumour or
    empty, contributes to that patient's three counts. The bootstrap and the
    per-patient distribution both resample these triples, never individual
    slices, which is the whole point: the patient is the independent unit.
    """
    sums: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for r in records:
        acc = sums[r.patient_id]
        acc[0] += r.tp
        acc[1] += r.pred_area
        acc[2] += r.gt_area
    return {pid: (tp, pred, gt) for pid, (tp, pred, gt) in sums.items()}


def _dice(tp: float, pred: float, gt: float) -> float:
    denom = pred + gt
    return 1.0 if denom == 0 else 2.0 * tp / denom


def _iou(tp: float, pred: float, gt: float) -> float:
    union = pred + gt - tp
    return 1.0 if union == 0 else tp / union


def bootstrap_pooled_ci(
    counts: dict[str, tuple[int, int, int]],
    n_resamples: int = DEFAULT_BOOTSTRAP,
    ci: float = DEFAULT_CI,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, tuple[float, float]]:
    """Cluster bootstrap over patients: CI for the pooled Dice and IoU.

    Each resample draws n patients with replacement, then *re-pools* the metric
    over the drawn patients' (tp, pred, gt) sums — so a patient that is drawn
    twice counts twice, exactly as bootstrap intends. The statistic is the pooled
    metric, matching the headline; the CI it produces is therefore a CI for the
    headline number and not for some per-patient average that is never reported.

    Returns ``{"dice": (lo, hi), "iou": (lo, hi)}`` at the requested central
    interval.
    """
    triples = np.array(list(counts.values()), dtype=np.float64)  # (n_patients, 3)
    n = len(triples)
    if n == 0:
        raise ValueError("no patients to bootstrap over")

    rng = np.random.default_rng(seed)
    dice_samples = np.empty(n_resamples)
    iou_samples = np.empty(n_resamples)
    for b in range(n_resamples):
        idx = rng.integers(0, n, n)
        tp, pred, gt = triples[idx].sum(axis=0)
        dice_samples[b] = _dice(tp, pred, gt)
        iou_samples[b] = _iou(tp, pred, gt)

    lo_q = (100.0 - ci) / 2.0
    hi_q = 100.0 - lo_q
    return {
        "dice": (float(np.percentile(dice_samples, lo_q)), float(np.percentile(dice_samples, hi_q))),
        "iou": (float(np.percentile(iou_samples, lo_q)), float(np.percentile(iou_samples, hi_q))),
    }


# --- reporting ---------------------------------------------------------------


def report(
    records: list[SliceRecord],
    test_ids: list[str],
    checkpoint: Path,
    n_resamples: int,
    ci: float,
    bootstrap_seed: int,
) -> None:
    pooled_dice, pooled_iou = pooled_dice_iou(records)
    counts = per_patient_counts(records)

    # Per-patient pooled scores, ordered by Dice so the tails are legible.
    rows = []
    for pid in sorted(counts):
        tp, pred, gt = counts[pid]
        rows.append((pid, _dice(tp, pred, gt), _iou(tp, pred, gt), gt))
    rows.sort(key=lambda r: r[1])

    dices = np.array([r[1] for r in rows])
    ious = np.array([r[2] for r in rows])

    print(f"\nHeld-out test split — {checkpoint.name}")
    print(f"  test patients     {len(test_ids)}")
    print(f"  test slices       {len(records)}")
    print(f"  threshold         {MASK_THRESHOLD}")

    print("\nPooled over all test slices (pixel-weighted)")
    print(f"  Dice              {pooled_dice:.4f}")
    print(f"  IoU               {pooled_iou:.4f}")

    ci_bounds = bootstrap_pooled_ci(counts, n_resamples, ci, bootstrap_seed)
    d_lo, d_hi = ci_bounds["dice"]
    i_lo, i_hi = ci_bounds["iou"]
    d_half = (d_hi - d_lo) / 2.0
    i_half = (i_hi - i_lo) / 2.0
    print(
        f"\nPatient cluster bootstrap ({n_resamples:,} resamples, "
        f"seed {bootstrap_seed}, resampling patients not slices)"
    )
    print(f"  Dice {int(ci)}% CI      [{d_lo:.4f}, {d_hi:.4f}]   (±{d_half:.4f} half-width)")
    print(f"  IoU  {int(ci)}% CI      [{i_lo:.4f}, {i_hi:.4f}]   (±{i_half:.4f} half-width)")

    print("\nPer-patient pooled Dice — distribution across the 16 patients")
    print(f"  min               {dices.min():.4f}")
    print(f"  median            {float(np.median(dices)):.4f}")
    print(f"  max               {dices.max():.4f}")
    print(f"  (IoU  min/median/max  {ious.min():.4f} / {float(np.median(ious)):.4f} / {ious.max():.4f})")

    print("\n  per patient (pooled over all that patient's slices, sorted by Dice)")
    print(f"    {'patient':<26s} {'GT px':>8s} {'Dice':>8s} {'IoU':>8s}")
    for pid, d, i, gt in rows:
        print(f"    {pid:<26s} {gt:>8,} {d:>8.4f} {i:>8.4f}")

    print(
        f"\n  The {int(ci)}% interval half-width is ±{d_half:.4f} at n={len(test_ids)}. "
        "That is wider than\n"
        "  any gain v2 plausibly delivers over v1, so this number cannot separate the\n"
        "  two models. v1's 0.7906 and v2's 0.8232 are both selection statistics, each\n"
        "  the best epoch chosen on its own (different, and differently sized) val\n"
        "  split; neither is comparable to this held-out figure or to the other."
    )


# --- wiring ------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="the ONE checkpoint to score; defaults to the pre-committed models/unet_v2.pt",
    )
    parser.add_argument("--base-width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--ci", type=float, default=DEFAULT_CI)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    args = parser.parse_args(argv)

    # Gate first, before the checkpoint is even loaded: if the split cannot be
    # reproduced there is nothing worth scoring.
    test_ids, _ = verify_manifest(args.data_root, args.manifest)

    from unet_seg.train import resolve_device

    device = resolve_device(args.device)
    dataset = LGGSegmentationDataset.from_root(args.data_root, test_ids)

    model = UNet(in_channels=1, out_channels=1, base_width=args.base_width, depth=args.depth)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    print(f"\ndevice: {device}   checkpoint: {args.checkpoint}")
    records = collect_records(model, dataset, device, batch_size=args.batch_size)

    report(
        records,
        test_ids,
        args.checkpoint,
        args.bootstrap,
        args.ci,
        args.bootstrap_seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
