"""Tests for the dataset loader, centred on the split boundary.

The leakage assertions matter more than the plumbing ones: a loader that
returns the wrong tensor shape fails loudly on the first training step, but a
loader that leaks patients across the split fails silently and inflates every
number the project reports.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from unet_seg.data import (
    LGGSegmentationDataset,
    discover_patients,
    patient_level_split,
    source_site,
    stratified_patient_split,
)

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "kaggle_3m"
VAL_RECORDS = Path(__file__).resolve().parents[1] / "docs" / "val-slice-records.csv"
SUBSET_SIZE = 5

requires_data = pytest.mark.skipif(
    not DATA_ROOT.is_dir(), reason=f"dataset not extracted at {DATA_ROOT}"
)


@pytest.fixture(scope="module")
def subset_ids() -> list[str]:
    """First 5 patients by sorted id — a deterministic debug subset."""
    return sorted(discover_patients(DATA_ROOT))[:SUBSET_SIZE]


# --- split logic, no dataset needed ------------------------------------------


def test_split_has_no_patient_overlap():
    ids = [f"PATIENT_{i:03d}" for i in range(20)]
    train, val = patient_level_split(ids, val_fraction=0.2, seed=0)
    assert set(train).isdisjoint(set(val))
    assert set(train) | set(val) == set(ids)
    assert len(train) + len(val) == len(ids)


def test_split_is_deterministic_for_a_seed():
    ids = [f"PATIENT_{i:03d}" for i in range(20)]
    assert patient_level_split(ids, seed=7) == patient_level_split(ids, seed=7)
    assert patient_level_split(ids, seed=7) != patient_level_split(ids, seed=8)


def test_split_ignores_input_ordering():
    """Shuffled input must give the same split — order must not leak in."""
    ids = [f"PATIENT_{i:03d}" for i in range(20)]
    reversed_ids = list(reversed(ids))
    assert patient_level_split(ids, seed=3) == patient_level_split(reversed_ids, seed=3)


def test_split_always_populates_both_sides():
    ids = [f"PATIENT_{i:03d}" for i in range(5)]
    train, val = patient_level_split(ids, val_fraction=0.01, seed=0)
    assert len(val) >= 1 and len(train) >= 1


def test_split_rejects_degenerate_input():
    with pytest.raises(ValueError):
        patient_level_split(["ONLY_ONE"])
    with pytest.raises(ValueError):
        patient_level_split(["A", "B"], val_fraction=1.5)


def test_two_way_split_output_is_pinned():
    """`patient_level_split` is frozen — this locks the exact ids it emits.

    v0.1's reported numbers were measured on the boundary this function draws at
    seed 0, and `failure_analysis` refuses to report unless it reproduces them.
    Any change to the permutation — a different rng call, a reordering, a
    "harmless" refactor to share code with the stratified split — silently
    invalidates that gate and every number in the README. It must fail here
    first, without needing the dataset present.
    """
    ids = [f"PATIENT_{i:03d}" for i in range(20)]
    train, val = patient_level_split(ids, val_fraction=0.2, seed=0)
    assert val == ["PATIENT_002", "PATIENT_004", "PATIENT_006", "PATIENT_019"]
    assert train == [
        "PATIENT_000", "PATIENT_001", "PATIENT_003", "PATIENT_005", "PATIENT_007",
        "PATIENT_008", "PATIENT_009", "PATIENT_010", "PATIENT_011", "PATIENT_012",
        "PATIENT_013", "PATIENT_014", "PATIENT_015", "PATIENT_016", "PATIENT_017",
        "PATIENT_018",
    ]


# --- stratified three-way split ----------------------------------------------


def test_source_site_reads_the_institution_code():
    assert source_site("TCGA_DU_5872_19950223") == "DU"
    assert source_site("TCGA_CS_4941_19960909") == "CS"
    with pytest.raises(ValueError):
        source_site("PATIENT_001")


@pytest.fixture
def synthetic_sites() -> list[str]:
    """A 110-patient cohort with the real site distribution, ids only."""
    counts = {"DU": 45, "HT": 34, "CS": 16, "FG": 14, "EZ": 1}
    return [
        f"TCGA_{site}_{i:04d}_19990101"
        for site, n in counts.items()
        for i in range(n)
    ]


def test_three_way_split_is_disjoint_and_total(synthetic_sites):
    split = stratified_patient_split(synthetic_sites, seed=0)
    sets = [set(split.train), set(split.val), set(split.test)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert sets[a].isdisjoint(sets[b])
    assert set().union(*sets) == set(synthetic_sites)
    assert len(split.train) + len(split.val) + len(split.test) == len(synthetic_sites)


def test_three_way_split_holds_site_proportions(synthetic_sites):
    """The point of stratifying: no site may be over- or under-represented."""
    split = stratified_patient_split(synthetic_sites, seed=0)
    for site, counts in split.site_counts().items():
        total = sum(counts.values())
        if total < 4:  # EZ, n=1 — cannot be proportionally represented at all
            continue
        for name in ("val", "test"):
            expected = total * 0.15
            assert abs(counts[name] - expected) <= 1, f"{site} {name}: {counts}"


def test_tiny_sites_go_to_train(synthetic_sites):
    """EZ has one patient. It must not land in val or test alone."""
    split = stratified_patient_split(synthetic_sites, seed=0)
    assert split.site_counts()["EZ"] == {"train": 1, "val": 0, "test": 0}


def test_every_site_is_represented_in_train(synthetic_sites):
    """A site the model never trains on is a trap, not a held-out set."""
    split = stratified_patient_split(synthetic_sites, seed=0)
    assert {source_site(pid) for pid in split.train} == {"DU", "HT", "CS", "FG", "EZ"}


def test_three_way_split_is_deterministic_for_a_seed(synthetic_sites):
    assert stratified_patient_split(synthetic_sites, seed=7) == stratified_patient_split(
        synthetic_sites, seed=7
    )
    assert stratified_patient_split(synthetic_sites, seed=7) != stratified_patient_split(
        synthetic_sites, seed=8
    )


def test_three_way_split_ignores_input_ordering(synthetic_sites):
    shuffled = list(reversed(synthetic_sites))
    assert stratified_patient_split(synthetic_sites, seed=3) == stratified_patient_split(
        shuffled, seed=3
    )


def test_three_way_split_rejects_degenerate_input(synthetic_sites):
    with pytest.raises(ValueError):
        stratified_patient_split(synthetic_sites[:2])
    with pytest.raises(ValueError):
        stratified_patient_split(synthetic_sites, val_fraction=0.6, test_fraction=0.6)
    with pytest.raises(ValueError):
        stratified_patient_split(synthetic_sites, test_fraction=0.0)


# --- discovery and loading, against the real dataset -------------------------


@requires_data
def test_two_way_split_still_reproduces_the_v0_1_val_patients():
    """The real guarantee behind `test_two_way_split_output_is_pinned`.

    `docs/val-slice-records.csv` was produced by the v0.1 run and is committed,
    so the 22 patients it scored are a recorded fact independent of this code.
    Re-drawing the seed-0 split over all 110 patients must land on exactly those
    22, or the checkpoint, the figures and every number in the README are
    describing a split that no longer exists.
    """
    import csv as _csv

    with VAL_RECORDS.open() as fh:
        recorded = {row["patient_id"] for row in _csv.DictReader(fh)}

    _, val_ids = patient_level_split(sorted(discover_patients(DATA_ROOT)), 0.2, seed=0)
    assert set(val_ids) == recorded
    assert len(recorded) == 22


@requires_data
def test_three_way_split_covers_the_real_cohort():
    split = stratified_patient_split(sorted(discover_patients(DATA_ROOT)), seed=0)
    assert (len(split.train), len(split.val), len(split.test)) == (78, 16, 16)
    assert set(split.site_counts()) == {"CS", "DU", "EZ", "FG", "HT"}


@requires_data
def test_slices_are_ordered_numerically(subset_ids):
    """Lexical sort would put slice 10 before slice 2."""
    patients = discover_patients(DATA_ROOT)
    for pid in subset_ids:
        indices = [s.slice_index for s in patients[pid]]
        assert indices == sorted(indices)
        assert len(set(indices)) == len(indices), "duplicate slice indices"


@requires_data
def test_every_image_has_a_matching_mask(subset_ids):
    patients = discover_patients(DATA_ROOT)
    for pid in subset_ids:
        for s in patients[pid]:
            assert s.mask_path.is_file()
            assert s.mask_path.name == f"{s.image_path.stem}_mask.tif"


@requires_data
def test_patient_id_comes_from_the_directory(subset_ids):
    patients = discover_patients(DATA_ROOT)
    for pid in subset_ids:
        assert all(s.patient_id == pid for s in patients[pid])
        assert all(s.image_path.parent.name == pid for s in patients[pid])


@requires_data
def test_loaded_tensors_have_the_expected_shape_and_range(subset_ids):
    ds = LGGSegmentationDataset.from_root(DATA_ROOT, subset_ids)
    image, mask = ds[0]

    assert image.shape == (1, 256, 256)
    assert mask.shape == (1, 256, 256)
    assert image.dtype is torch.float32 and mask.dtype is torch.float32
    assert 0.0 <= float(image.min()) and float(image.max()) <= 1.0
    assert set(torch.unique(mask).tolist()) <= {0.0, 1.0}, "mask must be binary"


@requires_data
def test_flair_channel_is_the_one_selected(subset_ids):
    """Guards the channel index: FLAIR is 1, not 0 or 2."""
    ds = LGGSegmentationDataset.from_root(DATA_ROOT, subset_ids)
    pair = ds.slices[0]
    raw = np.asarray(Image.open(pair.image_path))
    image, _ = ds[0]
    expected = raw[:, :, 1].astype(np.float32) / 255.0
    assert np.allclose(image.squeeze(0).numpy(), expected)


# --- the assertion this loader exists to satisfy -----------------------------


@requires_data
def test_no_patient_overlap_between_train_and_val_datasets(subset_ids):
    """Zero patient overlap, asserted on the loaded slices themselves.

    Checking the id lists only proves the split function is sane. Checking the
    datasets proves nothing downstream reintroduced a patient.
    """
    train_ids, val_ids = patient_level_split(subset_ids, val_fraction=0.4, seed=0)

    train_ds = LGGSegmentationDataset.from_root(DATA_ROOT, train_ids)
    val_ds = LGGSegmentationDataset.from_root(DATA_ROOT, val_ids)

    assert train_ds.patient_ids.isdisjoint(val_ds.patient_ids)
    assert train_ds.patient_ids | val_ds.patient_ids == set(subset_ids)

    # No individual file appears on both sides either.
    train_files = {s.image_path for s in train_ds.slices}
    val_files = {s.image_path for s in val_ds.slices}
    assert train_files.isdisjoint(val_files)

    # Every slice is accounted for exactly once.
    total = sum(len(discover_patients(DATA_ROOT)[pid]) for pid in subset_ids)
    assert len(train_ds) + len(val_ds) == total


@requires_data
def test_requesting_an_unknown_patient_fails(subset_ids):
    with pytest.raises(KeyError):
        LGGSegmentationDataset.from_root(DATA_ROOT, subset_ids + ["NOT_A_PATIENT"])
