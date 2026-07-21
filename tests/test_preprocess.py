"""Tests for the shared preprocessing contract between training and serving.

Train/serve preprocessing skew is the failure mode where a served model quietly
produces nonsense because it is fed something subtly different from what it
learned on. It throws no exception and shows up as "the model is worse in
production than the paper said", which is indistinguishable from a hundred
other causes. The defence is structural — one function, two callers — and these
tests are what keep it structural.

Two kinds of assertion here, and they cover different failures:

* `test_serve_path_matches_train_path_*` prove the two paths **agree**. They
  enter through the service's own decode entry point rather than calling the
  shared function directly, because calling it directly would prove only that
  a function equals itself.
* `test_flair_channel_*` and `test_scaling_*` prove the agreed-on behaviour is
  **correct**. Agreement alone is not enough: flipping `FLAIR_CHANNEL` to 0
  changes both paths together and every bitwise test would still pass. These
  pin the actual contract to fixed numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from unet_seg.data import LGGSegmentationDataset, SlicePair, preprocess_flair
from unet_seg.service.inference import EXPECTED_HW, decode_and_preprocess

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "kaggle_3m"

requires_data = pytest.mark.skipif(
    not DATA_ROOT.is_dir(), reason=f"dataset not extracted at {DATA_ROOT}"
)


def _write_pair(directory: Path, image: np.ndarray, mask: np.ndarray) -> SlicePair:
    """Write an image/mask .tif pair to disk and return a SlicePair for it."""
    image_path = directory / "TCGA_TEST_00000000_1.tif"
    mask_path = directory / "TCGA_TEST_00000000_1_mask.tif"
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)
    return SlicePair(
        patient_id="TCGA_TEST_00000000",
        slice_index=1,
        image_path=image_path,
        mask_path=mask_path,
    )


@pytest.fixture
def synthetic_pair(tmp_path: Path) -> SlicePair:
    """A random but deterministic 256x256x3 uint8 slice and its mask."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(*EXPECTED_HW, 3), dtype=np.uint8)
    mask = (rng.random(EXPECTED_HW) > 0.9).astype(np.uint8) * 255
    return _write_pair(tmp_path, image, mask)


# --- the guarantee: both paths produce the same tensor ------------------------


def test_serve_path_matches_train_path_bitwise(synthetic_pair: SlicePair):
    """The whole point. Bit-identical, not approximately equal.

    `torch.equal` rather than `allclose` is deliberate: there is no arithmetic
    here that should introduce even one ulp of difference, so any tolerance at
    all would be tolerance for a bug.
    """
    train_tensor, _ = LGGSegmentationDataset([synthetic_pair])[0]
    serve_tensor = decode_and_preprocess(synthetic_pair.image_path.read_bytes())

    assert torch.equal(train_tensor, serve_tensor)
    assert serve_tensor.shape == (1, *EXPECTED_HW)
    assert serve_tensor.dtype is torch.float32


@requires_data
def test_serve_path_matches_train_path_on_real_slices():
    """The same assertion against real LGG TIFFs.

    The synthetic case proves the code paths agree; this proves they agree on
    the actual file encoding the checkpoint was trained on, where PIL's TIFF
    handling is doing real work rather than round-tripping something we just
    wrote ourselves.
    """
    dataset = LGGSegmentationDataset.from_root(DATA_ROOT)
    # Spread across the set rather than testing slice 0 five times over.
    for index in (0, len(dataset) // 3, len(dataset) // 2, -1):
        train_tensor, _ = dataset[index]
        serve_tensor = decode_and_preprocess(dataset.slices[index].image_path.read_bytes())
        assert torch.equal(train_tensor, serve_tensor), (
            f"skew at {dataset.slices[index].image_path}"
        )


# --- the agreed-on behaviour is also the correct behaviour --------------------


def test_flair_channel_is_channel_one_through_the_serve_path(tmp_path: Path):
    """Pins the channel index to a number, independent of the train path.

    Every bitwise test above would still pass if `FLAIR_CHANNEL` were changed
    to 0, because both paths would change together. This one would not.
    """
    image = np.zeros((*EXPECTED_HW, 3), dtype=np.uint8)
    image[:, :, 0] = 10  # pre-contrast
    image[:, :, 1] = 20  # FLAIR — the only one that should survive
    image[:, :, 2] = 30  # post-contrast
    pair = _write_pair(tmp_path, image, np.zeros(EXPECTED_HW, dtype=np.uint8))

    tensor = decode_and_preprocess(pair.image_path.read_bytes())
    assert torch.allclose(tensor, torch.full((1, *EXPECTED_HW), 20.0 / 255.0))


def test_scaling_is_divide_by_255_into_unit_range(tmp_path: Path):
    """Pins the normalisation. Extremes map to exactly 0.0 and 1.0."""
    image = np.zeros((*EXPECTED_HW, 3), dtype=np.uint8)
    image[0, 0, 1] = 0
    image[0, 1, 1] = 255
    pair = _write_pair(tmp_path, image, np.zeros(EXPECTED_HW, dtype=np.uint8))

    tensor = decode_and_preprocess(pair.image_path.read_bytes())
    assert float(tensor[0, 0, 0]) == 0.0
    assert float(tensor[0, 0, 1]) == 1.0
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0


# --- inputs that must be refused rather than guessed at -----------------------


def test_grayscale_is_rejected_not_guessed(tmp_path: Path):
    """A single-channel upload has no unambiguous channel meaning."""
    image = np.full(EXPECTED_HW, 128, dtype=np.uint8)
    path = tmp_path / "grayscale.tif"
    Image.fromarray(image).save(path)

    with pytest.raises(ValueError, match="ambiguous"):
        decode_and_preprocess(path.read_bytes())


def test_non_uint8_is_rejected():
    """16-bit input would sail through /255 and produce values around 257."""
    image = np.zeros((*EXPECTED_HW, 3), dtype=np.uint16)
    with pytest.raises(ValueError, match="uint8"):
        preprocess_flair(image)


def test_too_few_channels_is_rejected():
    image = np.zeros((*EXPECTED_HW, 1), dtype=np.uint8)
    with pytest.raises(ValueError, match="channels"):
        preprocess_flair(image)


def test_wrong_resolution_is_rejected_not_resized(tmp_path: Path):
    """Resizing would be a transform the training data never saw."""
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    path = tmp_path / "small.tif"
    Image.fromarray(image).save(path)

    with pytest.raises(ValueError, match="256x256"):
        decode_and_preprocess(path.read_bytes())


def test_undecodable_bytes_are_rejected_cleanly():
    """A corrupt upload must be a ValueError, not an OSError mid-request."""
    with pytest.raises(ValueError, match="could not decode"):
        decode_and_preprocess(b"this is not an image")


def test_error_messages_name_the_source_file():
    """Losing which file failed would be a real regression for training runs."""
    image = np.zeros((*EXPECTED_HW, 1), dtype=np.uint8)
    with pytest.raises(ValueError, match="some/patient/slice_7.tif"):
        preprocess_flair(image, source="some/patient/slice_7.tif")
