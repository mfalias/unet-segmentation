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
)

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "kaggle_3m"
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


# --- discovery and loading, against the real dataset -------------------------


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
