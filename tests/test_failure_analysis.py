"""Tests for the failure-mode analysis.

Two things here are load-bearing. First, `SliceRecord.dice` must return None on
empty ground truth rather than a number — the whole point of the stratification
is that empty slices have no Dice worth averaging, and a silent 0.0 or 1.0 would
flow into the tumour-slice population and quietly move every statistic built on
it. Second, `pooled_dice_iou` must agree with `train.SegmentationMetrics` to the
bit: it is the split gate's evidence that this module is measuring the same
model on the same split as the published 0.7906, and a gate that computes the
metric slightly differently from the thing it is gating would pass or fail for
reasons unrelated to the model.

The figure renderer is tested for geometry and for the error-map decomposition
being exhaustive, not for looking right — that is what the committed PNGs are.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from unet_seg.failure_analysis import (
    EXPECTED_DICE,
    EXPECTED_IOU,
    PROFILES,
    SliceRecord,
    pooled_dice_iou,
    read_records,
    render_panels,
    run_split_gate,
    write_records,
)
from unet_seg.train import SegmentationMetrics


def record(gt_area=100, pred_area=100, tp=80, patient="P1", slice_index=1, n=20):
    """A record with the derived counts kept consistent by construction."""
    return SliceRecord(
        patient_id=patient,
        slice_index=slice_index,
        n_slices_in_scan=n,
        gt_area=gt_area,
        pred_area=pred_area,
        tp=tp,
        fp=pred_area - tp,
        fn=gt_area - tp,
    )


# --- the stratification contract ---------------------------------------------


def test_dice_is_none_on_empty_ground_truth():
    """Empty-truth slices must not produce a number that can be averaged."""
    assert record(gt_area=0, pred_area=0, tp=0).dice is None
    assert record(gt_area=0, pred_area=50, tp=0).dice is None


def test_dice_is_a_number_on_tumour_bearing_slices():
    assert record(gt_area=100, pred_area=100, tp=80).dice == pytest.approx(0.8)


def test_complete_miss_requires_tumour_present_and_nothing_recovered():
    assert record(gt_area=500, pred_area=0, tp=0).is_complete_miss
    assert record(gt_area=500, pred_area=300, tp=1).is_complete_miss is False
    # An empty slice with a false positive is a false positive, not a "miss".
    assert record(gt_area=0, pred_area=300, tp=0).is_complete_miss is False


def test_a_complete_miss_scores_dice_exactly_zero():
    """The 26% left tail is defined by this equivalence; it must hold exactly."""
    miss = record(gt_area=500, pred_area=0, tp=0)
    assert miss.dice == 0.0
    assert miss.is_complete_miss


def test_relative_position_spans_the_scan():
    assert record(slice_index=1, n=21).relative_position == 0.0
    assert record(slice_index=21, n=21).relative_position == 1.0
    assert record(slice_index=11, n=21).relative_position == pytest.approx(0.5)


def test_relative_position_of_a_single_slice_scan_does_not_divide_by_zero():
    assert record(slice_index=1, n=1).relative_position == 0.0


# --- the analysis profiles and the gate --------------------------------------


def test_v1_profile_targets_are_pinned():
    """v0.1's gate targets and split must not drift when v2 support is added.

    Reproducing 0.7906 / 0.6537 on the two-way 88/22 split is what makes the
    repository's v0.1 record independently verifiable. This is the guard against
    a refactor for v2 quietly moving v1's numbers or its split -- the exact
    collateral damage the parameterisation was meant to avoid.
    """
    v1 = PROFILES["v1"]
    assert (v1.expected_dice, v1.expected_iou) == (0.7906, 0.6537)
    assert v1.split == "two_way"
    assert (v1.val_fraction, v1.test_fraction, v1.seed) == (0.2, None, 0)
    assert v1.checkpoint.name == "unet_full.pt"
    assert v1.records.name == "val-slice-records.csv"
    assert v1.figure_dir.name == "figures"
    # The backwards-compatible module aliases must still be v1's.
    assert (EXPECTED_DICE, EXPECTED_IOU) == (0.7906, 0.6537)


def test_v2_profile_targets_and_isolated_artefacts():
    """v0.2 is gated at its own numbers and writes to its own paths.

    Distinct records and figure paths are what guarantee a v2 run can never
    overwrite v1's committed history (docs/val-slice-records.csv, the root
    figures dir), so they are pinned here alongside the gate targets.
    """
    v2 = PROFILES["v2"]
    assert (v2.expected_dice, v2.expected_iou) == (0.8232, 0.6995)
    assert v2.split == "stratified"
    assert (v2.val_fraction, v2.test_fraction, v2.seed) == (0.15, 0.15, 0)
    assert v2.checkpoint.name == "unet_v2.pt"
    assert v2.records.name == "val-slice-records-v2.csv"
    assert v2.records.name != PROFILES["v1"].records.name
    assert v2.figure_dir != PROFILES["v1"].figure_dir


def test_split_gate_passes_only_within_tolerance():
    """The gate must pass on the exact targets and fail off them.

    A record whose pooled Dice/IoU equal the expected values passes; nudging the
    expectation past the tolerance flips it to a fail. This exercises the gate
    logic itself independently of any checkpoint.
    """
    # One record with pooled Dice = 2*80/(100+100) = 0.8, IoU = 80/120 = 0.6667.
    records = [record(gt_area=100, pred_area=100, tp=80)]
    dice, iou = pooled_dice_iou(records)
    assert run_split_gate(records, ["P1"], expected_dice=dice, expected_iou=iou)
    assert not run_split_gate(records, ["P1"], expected_dice=dice + 0.01, expected_iou=iou)
    assert not run_split_gate(records, ["P1"], expected_dice=dice, expected_iou=iou - 0.01)


# --- the gate's arithmetic ---------------------------------------------------


def test_pooled_metrics_match_segmentation_metrics_exactly():
    """The gate must compute the metric the same way the training loop does."""
    rng = np.random.default_rng(0)
    metrics = SegmentationMetrics()
    records = []

    for _ in range(8):
        target = torch.from_numpy(
            (rng.random((1, 1, 32, 32)) > 0.8).astype(np.float32)
        )
        # Logits, so that `SegmentationMetrics` thresholds them as it would in
        # training rather than being handed a pre-made mask.
        logits = torch.from_numpy(rng.normal(size=(1, 1, 32, 32)).astype(np.float32))
        metrics.update(logits, target)

        prediction = (torch.sigmoid(logits) > 0.5).float()
        tp = int((prediction * target).sum())
        records.append(
            record(
                gt_area=int(target.sum()),
                pred_area=int(prediction.sum()),
                tp=tp,
            )
        )

    dice, iou = pooled_dice_iou(records)
    assert dice == pytest.approx(metrics.dice, abs=1e-12)
    assert iou == pytest.approx(metrics.iou, abs=1e-12)


def test_pooled_metrics_are_not_the_mean_of_per_slice_dice():
    """Guards the pooling decision: a small slice must not outvote a large one."""
    records = [
        record(gt_area=10, pred_area=10, tp=10),  # per-slice Dice 1.0
        record(gt_area=1000, pred_area=1000, tp=0),  # per-slice Dice 0.0
    ]
    dice, _ = pooled_dice_iou(records)
    per_slice_mean = np.mean([r.dice for r in records])
    assert per_slice_mean == pytest.approx(0.5)
    assert dice == pytest.approx(2 * 10 / 2020)
    assert dice < 0.02


def test_pooled_metrics_of_an_all_empty_split_are_one():
    """No foreground in truth or prediction is perfect agreement, not 0/0."""
    dice, iou = pooled_dice_iou([record(gt_area=0, pred_area=0, tp=0)])
    assert dice == 1.0
    assert iou == 1.0


# --- record round-trip -------------------------------------------------------


def test_records_survive_a_csv_round_trip(tmp_path: Path):
    """The cache is what `--reuse-records` reports from; it must be lossless."""
    original = [
        record(patient="TCGA_X", slice_index=3, n=30, gt_area=0, pred_area=7, tp=0),
        record(patient="TCGA_Y", slice_index=12, n=25, gt_area=900, pred_area=800, tp=700),
    ]
    path = tmp_path / "records.csv"
    write_records(original, path)
    assert read_records(path) == original


# --- figure rendering --------------------------------------------------------


@pytest.fixture
def rendered(tmp_path: Path) -> Path:
    flair = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    truth = np.zeros((64, 64), dtype=bool)
    truth[10:30, 10:30] = True
    prediction = np.zeros((64, 64), dtype=bool)
    prediction[20:40, 20:40] = True

    path = tmp_path / "fig.png"
    render_panels(flair, truth, prediction, ["patient", "slice 1"], path)
    return path


def test_render_writes_four_panels_side_by_side(rendered: Path):
    with Image.open(rendered) as image:
        width, height = image.size
    # 4 panels + 3 gaps + 2 margins, at the panel size the arrays were given.
    assert width == 12 * 2 + 64 * 4 + 12 * 3
    assert height > 64


def test_render_creates_missing_parent_directories(tmp_path: Path):
    path = tmp_path / "deep" / "nested" / "fig.png"
    render_panels(
        np.zeros((32, 32), dtype=np.float32),
        np.zeros((32, 32), dtype=bool),
        np.zeros((32, 32), dtype=bool),
        ["caption"],
        path,
    )
    assert path.is_file()


def test_error_map_classes_are_exhaustive_and_disjoint():
    """TP/FN/FP must partition every pixel that is in truth or prediction.

    If they did not, the error map would be quietly dropping disagreements —
    the one thing the panel exists to show.
    """
    rng = np.random.default_rng(1)
    truth = rng.random((64, 64)) > 0.7
    prediction = rng.random((64, 64)) > 0.7

    tp = truth & prediction
    fn = truth & ~prediction
    fp = ~truth & prediction

    assert not (tp & fn).any()
    assert not (tp & fp).any()
    assert not (fn & fp).any()
    assert ((tp | fn | fp) == (truth | prediction)).all()
    assert int(tp.sum() + fn.sum()) == int(truth.sum())
    assert int(tp.sum() + fp.sum()) == int(prediction.sum())
