"""Failure-mode analysis for the trained U-Net on the validation split.

The pooled Dice this project reports (0.7906 best epoch) is a *pixel-weighted*
number over the whole split. It is the right headline metric -- see the argument
in `train.SegmentationMetrics` -- but it is a single scalar over 710 slices with
wildly different content, and it hides the distribution completely. This module
takes that distribution apart.

The organising decision is that **ground truth is stratified before anything is
computed**, because the two strata do not share a meaningful metric:

* **Empty slices** (no abnormality in truth). Dice here is degenerate: it is 1.0
  when the model correctly predicts nothing and 0.0 the instant it predicts a
  single pixel, with nothing in between. Averaging that against real Dice scores
  produces a number that means nothing. These slices get a *false-positive*
  metric instead -- how often the model lights up at all, and how big the
  spurious region is when it does.
* **Tumour-bearing slices.** These get per-slice Dice plus a TP/FN/FP
  decomposition, which separates the two failure directions that a single Dice
  cannot: missing lesion (FN) and over-calling background (FP).

Everything is computed at `MASK_THRESHOLD` from `model.py` -- the same constant
the reported metric and the inference service use. A threshold sweep is a
separate question and deliberately not answered here; moving the threshold would
trade FN against FP and make these numbers describe a model nobody has deployed.

Run it (the package is not installed; `src` goes on the path as elsewhere):

    PYTHONPATH=src python -m unet_seg.failure_analysis --figures            # v0.1
    PYTHONPATH=src python -m unet_seg.failure_analysis --variant v2 --figures  # v0.2 val

`--variant` selects a checkpoint-and-split profile (see `PROFILES`); v1 is the
default so the bare command still reproduces the published v0.1 analysis. The
first run does a forward pass per slice and caches a per-slice CSV; subsequent
runs can re-report from that cache with `--reuse-records`.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from unet_seg.data import (
    LGGSegmentationDataset,
    discover_patients,
    patient_level_split,
    stratified_patient_split,
)
from unet_seg.model import MASK_THRESHOLD, UNet

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = _ROOT / "data" / "kaggle_3m"

# The split gate's tolerance. The expected metrics themselves live per-profile
# below: they are asserted rather than merely printed because every finding in
# this module is a statement about *one* model on *one* split, and if either has
# moved the analysis is describing something else and should stop rather than
# quietly report numbers that no longer connect to a published result.
GATE_TOLERANCE = 5e-4


@dataclass(frozen=True)
class AnalysisProfile:
    """Everything that binds a failure-analysis run to one checkpoint-and-split.

    The four things that must move together -- the checkpoint, the gate targets
    it was selected at, the split that produced them, and where the per-slice
    records and figures are written -- are bundled into one frozen object per
    model version. Adding v2 therefore cannot silently shift v1's targets: the
    two are independent values, not a set of module globals mutated by a flag.
    The records and figure paths differ between profiles precisely so a v2 run
    can never overwrite v1's committed history.
    """

    name: str
    checkpoint: Path
    expected_dice: float
    expected_iou: float
    records: Path
    figure_dir: Path
    split: str  # "two_way" (v0.1) or "stratified" (v0.2, scored on its val split)
    val_fraction: float
    test_fraction: float | None
    seed: int


PROFILES: dict[str, AnalysisProfile] = {
    # v0.1 -- the published two-way split. These numbers are the repository's
    # verifiable history: reproducing 0.7906 / 0.6537 is what lets anyone with
    # the v1 checkpoint confirm every figure and claim in the v0.1 record, so
    # they must never drift. Records and figures keep their original committed
    # paths (docs/val-slice-records.csv is additionally pinned by a data test).
    "v1": AnalysisProfile(
        name="v1",
        checkpoint=_ROOT / "models" / "unet_full.pt",
        expected_dice=0.7906,
        expected_iou=0.6537,
        records=_ROOT / "docs" / "val-slice-records.csv",
        figure_dir=_ROOT / "docs" / "figures",
        split="two_way",
        val_fraction=0.2,
        test_fraction=None,
        seed=0,
    ),
    # v0.2 -- the site-stratified three-way split. The analysis runs on its *val*
    # split only; the test split is scored exactly once for the headline (see
    # heldout_eval) and is deliberately kept off this descriptive surface so it
    # never becomes a tuning target. Its records and figures live under their own
    # paths so v1's committed artefacts are never touched.
    "v2": AnalysisProfile(
        name="v2",
        checkpoint=_ROOT / "models" / "unet_v2.pt",
        expected_dice=0.8232,
        expected_iou=0.6995,
        records=_ROOT / "docs" / "val-slice-records-v2.csv",
        figure_dir=_ROOT / "docs" / "figures" / "v2",
        split="stratified",
        val_fraction=0.15,
        test_fraction=0.15,
        seed=0,
    ),
}

# Backwards-compatible aliases: v1's targets and paths were module-level
# constants before profiles existed. Sourced from the profile so there is one
# source of truth, not two that can disagree.
DEFAULT_CHECKPOINT = PROFILES["v1"].checkpoint
DEFAULT_RECORDS = PROFILES["v1"].records
EXPECTED_DICE = PROFILES["v1"].expected_dice
EXPECTED_IOU = PROFILES["v1"].expected_iou


# --- per-slice record --------------------------------------------------------


@dataclass(frozen=True)
class SliceRecord:
    """One validation slice, reduced to the counts every statistic derives from.

    Deliberately stores raw pixel counts rather than derived scores. Dice, IoU,
    precision and recall are all functions of (tp, fp, fn), so keeping the counts
    means a new question can be answered from the cached CSV without re-running
    inference -- and means the pooled metric can be reconstructed exactly, which
    is what the gate below checks.
    """

    patient_id: str
    slice_index: int
    n_slices_in_scan: int
    gt_area: int
    pred_area: int
    tp: int
    fp: int
    fn: int

    @property
    def has_tumour(self) -> bool:
        return self.gt_area > 0

    @property
    def dice(self) -> float | None:
        """Per-slice Dice, or None where ground truth is empty.

        None rather than 1.0-or-0.0 on purpose. An empty-truth slice has no Dice
        worth reporting (see the module docstring), and returning a number here
        would let it be averaged into a population it does not belong to. The
        callers that want empty slices ask for them explicitly.
        """
        if not self.has_tumour:
            return None
        denominator = self.pred_area + self.gt_area
        return 2.0 * self.tp / denominator if denominator else 0.0

    @property
    def is_complete_miss(self) -> bool:
        """Tumour present, not one pixel of it recovered -- Dice exactly 0.000."""
        return self.has_tumour and self.tp == 0

    @property
    def relative_position(self) -> float:
        """Where this slice sits in its scan, 0.0 (first) to 1.0 (last).

        Slice indices run 1..N per patient and N varies (20 to 40 here), so the
        raw index is not comparable across patients. This normalises it, which is
        what makes "misses cluster at the ends of scans" a testable statement.
        """
        if self.n_slices_in_scan <= 1:
            return 0.0
        return (self.slice_index - 1) / (self.n_slices_in_scan - 1)


# --- collection --------------------------------------------------------------


@torch.no_grad()
def collect_records(
    model: torch.nn.Module,
    dataset: LGGSegmentationDataset,
    device: torch.device,
    threshold: float = MASK_THRESHOLD,
    batch_size: int = 16,
    progress: bool = True,
) -> list[SliceRecord]:
    """One forward pass over the split, reduced to a record per slice.

    Batched for speed but *unshuffled and unsampled*, so records come back in
    dataset order and line up with `dataset.slices` -- which is what lets the
    figure renderer find a slice again by index.
    """
    model.eval()

    slices_per_patient: dict[str, int] = defaultdict(int)
    for pair in dataset.slices:
        slices_per_patient[pair.patient_id] += 1

    records: list[SliceRecord] = []
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    cursor = 0
    for images, masks in loader:
        logits = model(images.to(device))
        predictions = (torch.sigmoid(logits) > threshold).float().cpu()

        # Sum over channel/height/width, leaving one number per batch item.
        dims = (1, 2, 3)
        tp = (predictions * masks).sum(dims)
        pred_area = predictions.sum(dims)
        gt_area = masks.sum(dims)

        for i in range(images.size(0)):
            pair = dataset.slices[cursor + i]
            records.append(
                SliceRecord(
                    patient_id=pair.patient_id,
                    slice_index=pair.slice_index,
                    n_slices_in_scan=slices_per_patient[pair.patient_id],
                    gt_area=int(gt_area[i]),
                    pred_area=int(pred_area[i]),
                    tp=int(tp[i]),
                    fp=int(pred_area[i] - tp[i]),
                    fn=int(gt_area[i] - tp[i]),
                )
            )
        cursor += images.size(0)
        if progress:
            print(f"\r  {cursor}/{len(dataset)} slices", end="", file=sys.stderr)

    if progress:
        print(file=sys.stderr)
    return records


def write_records(records: list[SliceRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [f.name for f in fields(SliceRecord)]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=names)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def read_records(path: Path) -> list[SliceRecord]:
    with path.open(newline="") as fh:
        return [
            SliceRecord(
                patient_id=row["patient_id"],
                **{
                    name: int(row[name])
                    for name in (
                        "slice_index",
                        "n_slices_in_scan",
                        "gt_area",
                        "pred_area",
                        "tp",
                        "fp",
                        "fn",
                    )
                },
            )
            for row in csv.DictReader(fh)
        ]


# --- pooled metrics and the split gate ---------------------------------------


def pooled_dice_iou(records: list[SliceRecord]) -> tuple[float, float]:
    """Reconstruct the headline metric from the records.

    Identical arithmetic to `train.SegmentationMetrics`, just accumulated from
    cached counts instead of live tensors. Matching it to four decimals is the
    gate's evidence that this module is looking at the same model and the same
    split as the published number.
    """
    intersection = sum(r.tp for r in records)
    prediction_sum = sum(r.pred_area for r in records)
    target_sum = sum(r.gt_area for r in records)

    denominator = prediction_sum + target_sum
    dice = 1.0 if denominator == 0 else 2.0 * intersection / denominator
    union = prediction_sum + target_sum - intersection
    iou = 1.0 if union == 0 else intersection / union
    return dice, iou


def run_split_gate(
    records: list[SliceRecord],
    val_ids: list[str],
    expected_dice: float = EXPECTED_DICE,
    expected_iou: float = EXPECTED_IOU,
) -> bool:
    """Check the split and the pooled metric before any analysis is reported.

    Returns True on a pass. On failure the caller stops: every downstream
    statistic is a claim about a specific checkpoint, and if this does not
    reproduce then the analysis is silently about a different model.

    ``expected_dice`` / ``expected_iou`` default to v1's published targets so an
    external caller that predates profiles keeps its old behaviour; the CLI
    passes the selected profile's targets explicitly.
    """
    dice, iou = pooled_dice_iou(records)
    dice_ok = abs(dice - expected_dice) < GATE_TOLERANCE
    iou_ok = abs(iou - expected_iou) < GATE_TOLERANCE

    print("Split gate")
    print(f"  val patients      {len(val_ids)}")
    print(f"  val slices        {len(records)}")
    print(
        f"  pooled Dice       {dice:.4f}  (expected {expected_dice:.4f})  "
        f"{'OK' if dice_ok else 'MISMATCH'}"
    )
    print(
        f"  pooled IoU        {iou:.4f}  (expected {expected_iou:.4f})  "
        f"{'OK' if iou_ok else 'MISMATCH'}"
    )
    return dice_ok and iou_ok


# --- reporting helpers -------------------------------------------------------


def _quantiles(values: list[float], points: tuple[float, ...] = (0, 10, 25, 50, 75, 90, 100)) -> str:
    if not values:
        return "(none)"
    qs = np.percentile(values, points)
    return "  ".join(f"p{int(p)} {q:.4f}" for p, q in zip(points, qs))


def _histogram_row(label: str, count: int, total: int, width: int = 24) -> str:
    share = count / total if total else 0.0
    filled = int(round(share * width))
    bar = "#" * filled + "." * (width - filled)
    return f"  {label:<22s} {count:>4d}  {share:>6.1%}  {bar}"


# --- the analyses ------------------------------------------------------------


def report_stratification(records: list[SliceRecord]) -> None:
    """The split of the split -- how much of val is empty, before any metric."""
    tumour = [r for r in records if r.has_tumour]
    empty = [r for r in records if not r.has_tumour]
    total = len(records)

    print("\nGround-truth stratification")
    print(f"  tumour-bearing    {len(tumour):>4d}  {len(tumour) / total:.1%}")
    print(f"  empty             {len(empty):>4d}  {len(empty) / total:.1%}")
    print(f"  total             {total:>4d}")


def report_empty_slices(records: list[SliceRecord]) -> None:
    """False positives on empty ground truth: rate *and* magnitude.

    Rate alone is not enough. A model that fires a 3-pixel speck on 20% of empty
    slices and one that paints a 500-pixel blob on 20% of them have the same
    false-positive rate and completely different clinical characters -- the first
    is noise a morphological open would remove, the second is a confident wrong
    answer. So the size distribution is reported alongside.
    """
    empty = [r for r in records if not r.has_tumour]
    if not empty:
        print("\nEmpty slices: none in this split")
        return

    fired = [r for r in empty if r.pred_area > 0]
    print(f"\nEmpty slices (n={len(empty)}) -- false-positive behaviour")
    print(f"  slices with any prediction   {len(fired):>4d}  {len(fired) / len(empty):.1%}")
    print(f"  slices left correctly empty  {len(empty) - len(fired):>4d}  "
          f"{1 - len(fired) / len(empty):.1%}")

    if not fired:
        print("  no false positives at all")
        return

    areas = [float(r.pred_area) for r in fired]
    print(f"  total false-positive pixels  {int(sum(areas)):,}")
    print(f"  FP area when it fires:       {_quantiles(areas)}")

    # Size banding. The threshold between "speck" and "blob" is arbitrary but
    # the shape of the distribution across bands is not.
    bands = [(1, 10), (11, 50), (51, 200), (201, 1000), (1001, 10**9)]
    print("  FP area distribution over the slices that fired:")
    for low, high in bands:
        count = sum(1 for r in fired if low <= r.pred_area <= high)
        label = f"{low}-{high} px" if high < 10**9 else f"{low}+ px"
        print(_histogram_row(label, count, len(fired)))


def report_tumour_slices(records: list[SliceRecord]) -> None:
    """Per-slice Dice distribution and the TP/FN/FP decomposition."""
    tumour = [r for r in records if r.has_tumour]
    if not tumour:
        print("\nTumour-bearing slices: none in this split")
        return

    dice = [r.dice for r in tumour]
    misses = [r for r in tumour if r.is_complete_miss]

    print(f"\nTumour-bearing slices (n={len(tumour)}) -- per-slice Dice")
    print(f"  {_quantiles(dice)}")
    print(f"  mean {np.mean(dice):.4f}   sd {np.std(dice):.4f}")

    print("  distribution:")
    bands = [(0.0, 0.0), (0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    for low, high in bands:
        if low == high == 0.0:
            count = len(misses)
            label = "exactly 0.000"
        else:
            count = sum(1 for d in dice if low < d <= high)
            label = f"{low:.1f} < Dice <= {high:.1f}"
        print(_histogram_row(label, count, len(tumour)))

    total_tp = sum(r.tp for r in tumour)
    total_fn = sum(r.fn for r in tumour)
    total_fp = sum(r.fp for r in tumour)
    print("\n  TP/FN/FP decomposition over tumour-bearing slices:")
    print(f"    true positive   {total_tp:>8,} px")
    print(f"    false negative  {total_fn:>8,} px   (lesion missed)")
    print(f"    false positive  {total_fp:>8,} px   (background over-called)")
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    print(f"    recall {recall:.4f}   precision {precision:.4f}")
    print(
        f"    -> errors are {'FN-dominated (misses)' if total_fn > total_fp else 'FP-dominated (over-calls)'}"
        f", FN:FP = {total_fn / max(total_fp, 1):.2f}:1"
    )

    # How much of the total missed lesion mass is in the complete misses? This is
    # the number that decides whether the left tail is a curiosity or the main
    # event.
    if misses:
        miss_fn = sum(r.fn for r in misses)
        print(
            f"\n  complete misses hold {miss_fn:,} of {total_fn:,} FN px "
            f"({miss_fn / total_fn:.1%}) across {len(misses)} slices "
            f"({len(misses) / len(tumour):.1%} of tumour-bearing slices)"
        )


def report_complete_misses(records: list[SliceRecord]) -> None:
    """Characterise the Dice-0.000 slices: whose, how big, and where in the scan.

    This is the lead the analysis was built for. 26% of tumour-bearing slices
    score exactly zero, and the pooled metric cannot show it because those slices
    contribute their (small) lesion area to the denominator and nothing to the
    numerator -- they are absorbed rather than surfaced.
    """
    tumour = [r for r in records if r.has_tumour]
    misses = [r for r in tumour if r.is_complete_miss]
    if not misses:
        print("\nComplete misses: none")
        return

    print(f"\nComplete misses (Dice exactly 0.000, n={len(misses)})")

    # --- 1. lesion size ------------------------------------------------------
    miss_areas = [float(r.gt_area) for r in misses]
    hit_areas = [float(r.gt_area) for r in tumour if not r.is_complete_miss]
    print("\n  by lesion size (GT area, px)")
    print(f"    missed slices  {_quantiles(miss_areas)}")
    print(f"    recovered      {_quantiles(hit_areas)}")
    print(
        f"    median GT area: {np.median(miss_areas):.0f} px missed vs "
        f"{np.median(hit_areas):.0f} px recovered"
    )

    # Miss rate per size bin -- the direct test of the small-lesion hypothesis.
    print("\n  miss rate by GT-area bin")
    bins = [(1, 50), (51, 150), (151, 400), (401, 1000), (1001, 2500), (2501, 10**9)]
    print(f"    {'bin':<16s} {'n':>4s} {'missed':>7s} {'rate':>7s} {'pooled Dice':>12s}")
    for low, high in bins:
        members = [r for r in tumour if low <= r.gt_area <= high]
        if not members:
            continue
        missed = sum(1 for r in members if r.is_complete_miss)
        bin_dice, _ = pooled_dice_iou(members)
        label = f"{low}-{high} px" if high < 10**9 else f"{low}+ px"
        print(
            f"    {label:<16s} {len(members):>4d} {missed:>7d} "
            f"{missed / len(members):>6.1%} {bin_dice:>12.4f}"
        )

    # --- 2. patients ---------------------------------------------------------
    by_patient: dict[str, list[SliceRecord]] = defaultdict(list)
    for record in tumour:
        by_patient[record.patient_id].append(record)

    print("\n  by patient (tumour-bearing slices only)")
    print(f"    {'patient':<26s} {'n':>3s} {'missed':>7s} {'rate':>7s} {'pooled Dice':>12s}")
    rows = []
    for patient, members in by_patient.items():
        missed = sum(1 for r in members if r.is_complete_miss)
        patient_dice, _ = pooled_dice_iou(members)
        rows.append((missed / len(members), patient, len(members), missed, patient_dice))
    for rate, patient, n, missed, patient_dice in sorted(rows, reverse=True):
        print(f"    {patient:<26s} {n:>3d} {missed:>7d} {rate:>6.1%} {patient_dice:>12.4f}")

    n_patients_with_misses = sum(1 for r in rows if r[3] > 0)
    top3 = sorted(rows, key=lambda r: -r[3])[:3]
    print(
        f"\n    {n_patients_with_misses} of {len(rows)} val patients have at least one "
        f"complete miss; the worst 3 hold {sum(r[3] for r in top3)} of {len(misses)} "
        f"({sum(r[3] for r in top3) / len(misses):.0%})"
    )

    # --- 3. position within the scan ----------------------------------------
    print("\n  by relative position within the scan (0.0 = first slice, 1.0 = last)")
    print(f"    {'band':<16s} {'n':>4s} {'missed':>7s} {'rate':>7s} {'median GT px':>13s}")
    edges = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0001)]
    for low, high in edges:
        members = [r for r in tumour if low <= r.relative_position < high]
        if not members:
            continue
        missed = sum(1 for r in members if r.is_complete_miss)
        median_area = np.median([r.gt_area for r in members])
        print(
            f"    {low:.1f}-{min(high, 1.0):.1f}{'':<10s} {len(members):>4d} {missed:>7d} "
            f"{missed / len(members):>6.1%} {median_area:>13.0f}"
        )

    # Is position doing any work once size is controlled for? Compare the median
    # lesion size in the miss-heavy bands against the rest; if the miss rate
    # tracks lesion size, position is a proxy and not an independent effect.
    print(
        "\n    Read with the median GT area column: tumour extent tapers at the ends "
        "of a scan, so position and lesion size are confounded by construction."
    )


@torch.no_grad()
def report_threshold_sweep(
    model: torch.nn.Module,
    dataset: LGGSegmentationDataset,
    device: torch.device,
    thresholds: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
    batch_size: int = 16,
) -> None:
    """Recount at several thresholds in a single forward pass.

    This exists to answer one question the main report raises and cannot settle:
    the model leaves an enormous false-positive budget unspent (see
    `report_empty_slices`), so it looks under-confident, and the obvious cheap
    fix is to threshold lower. This measures whether that works instead of
    assuming it.

    It is *not* part of the gated report and does not change `MASK_THRESHOLD`.
    Everything else in this module is deliberately fixed at the deployed
    threshold; this is the one place that varies it, and it is reported as its
    own table so no number here can be mistaken for a headline metric.

    One pass, all thresholds: the expensive part is the forward pass, and
    re-running it per threshold would be eight times the cost for identical
    logits.
    """
    model.eval()
    totals = {
        t: {"tp": 0.0, "pred": 0.0, "gt": 0.0, "misses": 0, "fired": 0, "fp": 0.0}
        for t in thresholds
    }
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    for images, masks in loader:
        probabilities = torch.sigmoid(model(images.to(device))).cpu()
        dims = (1, 2, 3)
        gt_area = masks.sum(dims)
        for threshold in thresholds:
            predictions = (probabilities > threshold).float()
            tp = (predictions * masks).sum(dims)
            pred_area = predictions.sum(dims)

            bucket = totals[threshold]
            bucket["tp"] += float(tp.sum())
            bucket["pred"] += float(pred_area.sum())
            bucket["gt"] += float(gt_area.sum())
            bucket["misses"] += int(((gt_area > 0) & (tp == 0)).sum())
            bucket["fired"] += int(((gt_area == 0) & (pred_area > 0)).sum())
            bucket["fp"] += float(pred_area[gt_area == 0].sum())

    print("\nThreshold sweep (not gated; MASK_THRESHOLD stays 0.5)")
    print(
        f"  {'thr':>5} {'pooled Dice':>12} {'complete misses':>16} "
        f"{'empty fired':>12} {'FP px on empty':>15}"
    )
    for threshold in thresholds:
        bucket = totals[threshold]
        dice = 2 * bucket["tp"] / (bucket["pred"] + bucket["gt"])
        marker = "  <- deployed" if threshold == MASK_THRESHOLD else ""
        print(
            f"  {threshold:>5.2f} {dice:>12.4f} {bucket['misses']:>16d} "
            f"{bucket['fired']:>12d} {int(bucket['fp']):>15,}{marker}"
        )


def report_per_patient(records: list[SliceRecord]) -> None:
    """Pooled Dice per patient, with the slice counts that qualify it.

    Slice counts are printed next to every score on purpose. A patient with 4
    tumour-bearing slices can post a spectacular or catastrophic Dice on noise
    alone, and ranking patients without showing n invites reading those as
    findings.
    """
    by_patient: dict[str, list[SliceRecord]] = defaultdict(list)
    for record in records:
        by_patient[record.patient_id].append(record)

    print("\nPer-patient pooled Dice (all slices; tumour-slice count in brackets)")
    print(
        f"  {'patient':<26s} {'slices':>7s} {'tumour':>7s} {'GT px':>8s} "
        f"{'pooled Dice':>12s} {'FP px':>8s}"
    )
    rows = []
    for patient, members in by_patient.items():
        tumour_n = sum(1 for r in members if r.has_tumour)
        patient_dice, _ = pooled_dice_iou(members)
        gt_px = sum(r.gt_area for r in members)
        fp_px = sum(r.fp for r in members)
        rows.append((patient_dice, patient, len(members), tumour_n, gt_px, fp_px))

    for patient_dice, patient, n, tumour_n, gt_px, fp_px in sorted(rows):
        flag = "  <- n<10" if tumour_n < 10 else ""
        print(
            f"  {patient:<26s} {n:>7d} {tumour_n:>7d} {gt_px:>8,} "
            f"{patient_dice:>12.4f} {fp_px:>8,}{flag}"
        )

    scores = [r[0] for r in rows]
    print(f"\n  across {len(rows)} patients: median {np.median(scores):.4f}   "
          f"min {min(scores):.4f}   max {max(scores):.4f}")
    print(
        "  Patients with no tumour anywhere score 1.0 only if nothing was predicted; "
        "read those rows with the GT px column."
    )


# --- figure rendering --------------------------------------------------------
#
# Rebuilt as committed source for docs/figures/val-prediction-example.png, which
# until now existed only as a PNG produced by a throwaway script. PIL rather than
# matplotlib: the figure is four 256x256 rasters with text around them, which is
# a compositing job, not a plotting one -- and matplotlib is not in the venv, so
# adding it as a dependency to draw no axes would be a poor trade.

BACKGROUND = (16, 18, 22)
LABEL_COLOUR = (235, 237, 240)
LEGEND_COLOUR = (160, 166, 175)

OVERLAY_ALPHA = 0.45
GT_COLOUR = (250, 204, 21)  # yellow
PRED_COLOUR = (96, 165, 250)  # blue
TP_COLOUR = (63, 185, 80)  # green
FN_COLOUR = (217, 70, 239)  # magenta -- missed
FP_COLOUR = (34, 211, 238)  # cyan -- over-called

MARGIN = 12
PANEL_GAP = 12
LABEL_Y = 8
PANEL_Y = 30
CAPTION_GAP = 10
SWATCH = 12
# Caption fields are visually separated by spacing rather than punctuation, so
# they read as a row of facts and not a sentence. Uniform, unlike the hand-built
# original -- the previously committed PNG used 2/3/3 spaces, which shifts the
# caption a few pixels but changes nothing it says.
CAPTION_SEPARATOR = "   "

# Arial first: it is what rendered the committed figure, so this reproduces it
# on the machine the figure came from. The rest are fallbacks so the module is
# not macOS-only -- the layout is identical, only glyph shapes differ.
FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def _blend(base: np.ndarray, mask: np.ndarray, colour: tuple[int, int, int]) -> np.ndarray:
    """Alpha-composite a flat colour onto an RGB base wherever `mask` is set.

    Semi-transparent rather than opaque so the anatomy stays visible underneath —
    an opaque mask hides exactly the tissue a reader needs to see to judge
    whether the boundary is plausible.
    """
    out = base.astype(np.float32).copy()
    tint = np.array(colour, dtype=np.float32)
    out[mask] = (1.0 - OVERLAY_ALPHA) * out[mask] + OVERLAY_ALPHA * tint
    return np.clip(out, 0, 255).astype(np.uint8)


def render_panels(
    flair: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    caption_fields: list[str],
    path: Path,
) -> None:
    """Four-panel figure: input, truth, prediction, error map.

    The error map is the panel that earns its place. Truth and prediction side by
    side require the reader to do the diff by eye; colouring TP/FN/FP directly
    shows *which direction* the model erred, which is the whole subject of this
    module.

    Args:
        flair: (H, W) float32 in [0, 1] -- the model's actual input.
        truth: (H, W) bool ground-truth mask.
        prediction: (H, W) bool thresholded prediction.
    """
    grey = np.repeat((flair * 255).astype(np.uint8)[:, :, None], 3, axis=2)

    tp = truth & prediction
    fn = truth & ~prediction
    fp = ~truth & prediction

    error = _blend(_blend(_blend(grey, tp, TP_COLOUR), fn, FN_COLOUR), fp, FP_COLOUR)
    panels = [
        ("FLAIR (model input)", grey),
        ("Ground truth", _blend(grey, truth, GT_COLOUR)),
        ("Prediction", _blend(grey, prediction, PRED_COLOUR)),
        ("Error map", error),
    ]

    # Panel size comes from the data, not a constant. The slices here are all
    # 256x256, but deriving it means a figure rendered at any other size lays
    # out correctly instead of pasting into a canvas sized for something else.
    panel_h, panel_w = grey.shape[:2]
    width = MARGIN * 2 + panel_w * len(panels) + PANEL_GAP * (len(panels) - 1)
    caption_y = PANEL_Y + panel_h + CAPTION_GAP
    legend_y = caption_y + 24
    height = legend_y + SWATCH + MARGIN

    canvas = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    label_font = _load_font(15)
    small_font = _load_font(13)

    for i, (title, array) in enumerate(panels):
        x = MARGIN + i * (panel_w + PANEL_GAP)
        canvas.paste(Image.fromarray(array), (x, PANEL_Y))
        draw.text((x, LABEL_Y), title, font=label_font, fill=LABEL_COLOUR)

    draw.text(
        (MARGIN, caption_y), CAPTION_SEPARATOR.join(caption_fields),
        font=small_font, fill=LABEL_COLOUR,
    )

    legend = [
        (TP_COLOUR, f"true positive {int(tp.sum())} px"),
        (FN_COLOUR, f"missed {int(fn.sum())} px"),
        (FP_COLOUR, f"false positive {int(fp.sum())} px"),
    ]
    # Advance is kept as a float (text widths are fractional) but each item is
    # placed on a whole pixel, so the swatch edge and its label stay aligned
    # instead of drifting apart by a pixel as the fractions accumulate.
    x = float(MARGIN)
    for colour, text in legend:
        left = int(x)
        draw.rectangle(
            [left, legend_y, left + SWATCH - 1, legend_y + SWATCH - 1], fill=colour
        )
        draw.text((left + 17, legend_y - 2), text, font=small_font, fill=LEGEND_COLOUR)
        x += 17 + small_font.getlength(text) + 22

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _slice_arrays(dataset: LGGSegmentationDataset, index: int) -> tuple[np.ndarray, np.ndarray]:
    """FLAIR and truth for one dataset position, via the shared preprocessing."""
    flair, mask = dataset[index]
    return flair.squeeze(0).numpy(), mask.squeeze(0).numpy().astype(bool)


def _predict_one(
    model: torch.nn.Module, flair: np.ndarray, device: torch.device, threshold: float
) -> np.ndarray:
    with torch.no_grad():
        logits = model(torch.from_numpy(flair)[None, None].to(device))
        return (torch.sigmoid(logits) > threshold).squeeze().cpu().numpy()


def render_figures(
    model: torch.nn.Module,
    dataset: LGGSegmentationDataset,
    records: list[SliceRecord],
    device: torch.device,
    out_dir: Path,
    threshold: float = MASK_THRESHOLD,
) -> None:
    """Regenerate the README example plus representative failure overlays.

    Selection is by rule, not by eye. The README slice is the one nearest the
    joint median of per-slice Dice and lesion area among tumour-bearing slices;
    the failure examples are the complete misses nearest the 25th/50th/75th
    percentile of missed-lesion size. Picking illustrative slices by hand is how
    a figure ends up flattering the model.
    """
    tumour = [(i, r) for i, r in enumerate(records) if r.has_tumour]
    dice_values = np.array([r.dice for _, r in tumour])
    areas = np.array([float(r.gt_area) for _, r in tumour])
    median_dice, median_area = np.median(dice_values), np.median(areas)

    # Normalised distance so the two scales are comparable.
    cost = ((dice_values - median_dice) / dice_values.std()) ** 2 + (
        (areas - median_area) / areas.std()
    ) ** 2
    index, record = tumour[int(np.argmin(cost))]

    print(f"\nFigures -> {out_dir}")
    print(
        f"  representative slice: {record.patient_id} slice {record.slice_index} "
        f"(Dice {record.dice:.4f}, GT {record.gt_area} px; "
        f"medians {median_dice:.4f} / {median_area:.0f} px)"
    )

    flair, truth = _slice_arrays(dataset, index)
    prediction = _predict_one(model, flair, device, threshold)
    render_panels(
        flair,
        truth,
        prediction,
        [
            record.patient_id,
            f"slice {record.slice_index}",
            "held-out validation patient",
            f"Dice {record.dice:.4f} @ threshold {threshold}",
        ],
        out_dir / "val-prediction-example.png",
    )

    misses = [(i, r) for i, r in tumour if r.is_complete_miss]
    if not misses:
        return
    miss_areas = np.array([float(r.gt_area) for _, r in misses])
    for percentile, name in ((25, "small"), (50, "median"), (75, "large")):
        target = np.percentile(miss_areas, percentile)
        index, record = misses[int(np.argmin(np.abs(miss_areas - target)))]
        flair, truth = _slice_arrays(dataset, index)
        prediction = _predict_one(model, flair, device, threshold)
        out = out_dir / f"val-complete-miss-{name}.png"
        render_panels(
            flair,
            truth,
            prediction,
            [
                record.patient_id,
                f"slice {record.slice_index} of {record.n_slices_in_scan}",
                f"complete miss -- {record.gt_area} px lesion, 0 recovered",
                f"Dice 0.0000 @ threshold {threshold}",
            ],
            out,
        )
        print(
            f"  complete miss ({name}, p{percentile} of missed lesion size): "
            f"{record.patient_id} slice {record.slice_index}, {record.gt_area} px -> {out.name}"
        )


# --- wiring ------------------------------------------------------------------


def build_val_dataset(
    profile: AnalysisProfile, data_root: Path
) -> tuple[LGGSegmentationDataset, list[str]]:
    """Rebuild exactly the validation split the profile's checkpoint was scored on.

    Calls the same split function training used, with the same arguments, rather
    than re-deriving or hard-coding the patient list -- so the split cannot drift
    from the one the checkpoint was validated on. The two-way path reproduces
    v0.1's split bit-for-bit; the stratified path takes the *val* side of the
    three-way v0.2 split (its test side is never built here).
    """
    all_ids = sorted(discover_patients(data_root))
    if profile.split == "two_way":
        _, val_ids = patient_level_split(
            all_ids, val_fraction=profile.val_fraction, seed=profile.seed
        )
    elif profile.split == "stratified":
        split = stratified_patient_split(
            all_ids,
            val_fraction=profile.val_fraction,
            test_fraction=profile.test_fraction,
            seed=profile.seed,
        )
        val_ids = list(split.val)
    else:
        raise ValueError(f"unknown split type {profile.split!r} in profile {profile.name!r}")
    return LGGSegmentationDataset.from_root(data_root, val_ids), val_ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=tuple(PROFILES),
        default="v1",
        help="checkpoint-and-split profile to analyse. v1 (default) is the "
        "published two-way split and reproduces the v0.1 record; v2 is the "
        "site-stratified run, analysed on its val split. See PROFILES",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    # These three default to None and fall back to the selected profile, so
    # `--variant v2` needs no other flags; an explicit path still overrides.
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--records", type=Path, default=None)
    parser.add_argument("--figure-dir", type=Path, default=None)
    parser.add_argument(
        "--reuse-records",
        action="store_true",
        help="report from the cached per-slice CSV instead of re-running inference",
    )
    parser.add_argument("--base-width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    parser.add_argument(
        "--threshold",
        type=float,
        default=MASK_THRESHOLD,
        help="probability threshold; defaults to the shared MASK_THRESHOLD. "
        "Changing it invalidates the split gate, which is the point",
    )
    parser.add_argument("--figures", action="store_true", help="re-render docs figures")
    parser.add_argument(
        "--threshold-sweep",
        action="store_true",
        help="also recount at several thresholds in one pass, as a separate "
        "ungated table; does not affect any other number reported",
    )
    parser.add_argument(
        "--skip-gate",
        action="store_true",
        help="report even if the split gate fails (for deliberate threshold sweeps)",
    )
    args = parser.parse_args(argv)

    # The profile owns the split, the gate targets and the artefact paths; those
    # three cannot be set piecemeal, only the paths overridden. This is what keeps
    # a v2 run from ever writing over v1's records or being gated against v1.
    profile = PROFILES[args.variant]
    checkpoint = args.checkpoint or profile.checkpoint
    records_path = args.records or profile.records
    figure_dir = args.figure_dir or profile.figure_dir

    from unet_seg.train import resolve_device

    device = resolve_device(args.device)
    dataset, val_ids = build_val_dataset(profile, args.data_root)

    model = UNet(in_channels=1, out_channels=1, base_width=args.base_width, depth=args.depth)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    print(
        f"profile: {profile.name}   split: {profile.split}   "
        f"gate: Dice {profile.expected_dice:.4f} / IoU {profile.expected_iou:.4f}"
    )

    if args.reuse_records and records_path.is_file():
        records = read_records(records_path)
        print(f"records: {records_path} (cached, {len(records)} slices)")
    else:
        print(f"device: {device}   checkpoint: {checkpoint}")
        records = collect_records(
            model, dataset, device, threshold=args.threshold, batch_size=args.batch_size
        )
        write_records(records, records_path)
        print(f"records: {records_path} ({len(records)} slices)")

    passed = run_split_gate(records, val_ids, profile.expected_dice, profile.expected_iou)
    if not passed and not args.skip_gate:
        print(
            "\nGate FAILED -- refusing to report. Every statistic below would be a "
            f"claim about the {profile.name} checkpoint. Re-check --variant and "
            "--checkpoint, or pass --skip-gate if the divergence is intended.",
            file=sys.stderr,
        )
        return 1
    if not passed:
        print("\n!! Gate failed but --skip-gate given: these numbers are NOT the "
              "published model's.")

    report_stratification(records)
    report_empty_slices(records)
    report_tumour_slices(records)
    report_complete_misses(records)
    report_per_patient(records)

    if args.threshold_sweep:
        report_threshold_sweep(model, dataset, device, batch_size=args.batch_size)

    if args.figures:
        render_figures(
            model, dataset, records, device, figure_dir, threshold=args.threshold
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
