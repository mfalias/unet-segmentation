"""Dataset and patient-level splitting for the LGG brain-MRI segmentation set.

Layout on disk (see README for how to fetch):

    data/kaggle_3m/
        TCGA_CS_4941_19960909/
            TCGA_CS_4941_19960909_1.tif        image, 256x256x3 uint8
            TCGA_CS_4941_19960909_1_mask.tif   mask,  256x256   uint8
            ...

Channels in the source images are (pre-contrast, FLAIR, post-contrast). We use
FLAIR only — index 1. The masks are FLAIR abnormality masks, and for 15 of the
110 patients one of the other two sequences is missing and was replaced with a
duplicate of FLAIR by the dataset author. Taking FLAIR alone keeps every patient
on identical footing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

FLAIR_CHANNEL = 1

# TCGA_CS_4941_19960909_12.tif -> slice 12 ; the _mask variant is its label.
_SLICE_RE = re.compile(r"_(\d+)\.tif$")


@dataclass(frozen=True)
class SlicePair:
    """One MRI slice and its mask, tagged with the patient it came from."""

    patient_id: str
    slice_index: int
    image_path: Path
    mask_path: Path


def discover_patients(root: str | Path) -> dict[str, list[SlicePair]]:
    """Map patient_id -> slice pairs, each list ordered by slice index.

    Slices are sorted numerically, not lexically: a lexical sort puts slice 10
    before slice 2, which would silently scramble anatomical order.

    Raises if an image has no matching mask — a missing label must fail loudly
    rather than quietly shrinking the dataset.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root not found: {root}")

    patients: dict[str, list[SlicePair]] = {}
    for patient_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        pairs: list[SlicePair] = []
        for image_path in patient_dir.glob("*.tif"):
            if image_path.name.endswith("_mask.tif"):
                continue
            match = _SLICE_RE.search(image_path.name)
            if match is None:
                raise ValueError(f"cannot parse slice index from {image_path.name}")
            mask_path = image_path.with_name(f"{image_path.stem}_mask.tif")
            if not mask_path.is_file():
                raise FileNotFoundError(f"no mask for {image_path}")
            pairs.append(
                SlicePair(
                    patient_id=patient_dir.name,
                    slice_index=int(match.group(1)),
                    image_path=image_path,
                    mask_path=mask_path,
                )
            )
        if pairs:
            patients[patient_dir.name] = sorted(pairs, key=lambda s: s.slice_index)

    if not patients:
        raise FileNotFoundError(f"no patient directories under {root}")
    return patients


def patient_level_split(
    patient_ids: list[str], val_fraction: float = 0.2, seed: int = 0
) -> tuple[list[str], list[str]]:
    """Split *patients* — never slices — into train and val id lists.

    Slices from one scan are near-duplicates of their neighbours, so a
    slice-level split leaks: the model sees an all-but-identical image at
    training time and the validation Dice becomes a memorisation score.
    Splitting on patients is the only honest boundary.

    Sorted before shuffling so the result depends on the seed and not on
    filesystem iteration order.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    ids = sorted(patient_ids)
    if len(ids) < 2:
        raise ValueError(f"need >=2 patients to split, got {len(ids)}")

    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(ids))

    # At least one patient on each side, whatever the fraction rounds to.
    n_val = min(max(1, round(len(ids) * val_fraction)), len(ids) - 1)
    val_ids = sorted(shuffled[:n_val])
    train_ids = sorted(shuffled[n_val:])
    return train_ids, val_ids


class LGGSegmentationDataset(Dataset):
    """FLAIR slices and binary abnormality masks for a fixed set of patients.

    Construct via :meth:`from_root`, which takes the patient ids a split
    assigned to it — the dataset never chooses its own patients, so the split
    stays the single place the boundary is drawn.
    """

    def __init__(self, slices: list[SlicePair]) -> None:
        if not slices:
            raise ValueError("dataset is empty")
        self.slices = slices

    @classmethod
    def from_root(
        cls, root: str | Path, patient_ids: list[str] | None = None
    ) -> "LGGSegmentationDataset":
        patients = discover_patients(root)
        if patient_ids is None:
            patient_ids = list(patients)
        missing = set(patient_ids) - set(patients)
        if missing:
            raise KeyError(f"patients not found under {root}: {sorted(missing)}")
        selected = [s for pid in sorted(patient_ids) for s in patients[pid]]
        return cls(selected)

    @property
    def patient_ids(self) -> set[str]:
        """Patients actually represented in this dataset — what tests assert on."""
        return {s.patient_id for s in self.slices}

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self.slices[index]

        image = np.asarray(Image.open(pair.image_path))
        if image.ndim != 3 or image.shape[2] < FLAIR_CHANNEL + 1:
            raise ValueError(
                f"expected 3-channel image, got shape {image.shape} at {pair.image_path}"
            )
        flair = image[:, :, FLAIR_CHANNEL].astype(np.float32) / 255.0

        mask = np.asarray(Image.open(pair.mask_path))
        if mask.shape != flair.shape:
            raise ValueError(
                f"mask/image shape mismatch at {pair.image_path}: "
                f"{mask.shape} vs {flair.shape}"
            )
        # Source masks are 0/255; anything non-zero is foreground.
        binary_mask = (mask > 0).astype(np.float32)

        # (1, H, W) — single channel, as the model expects.
        return (
            torch.from_numpy(flair).unsqueeze(0),
            torch.from_numpy(binary_mask).unsqueeze(0),
        )
