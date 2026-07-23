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

# TCGA_CS_4941_19960909 -> CS, the source-site (institution) code.
_SITE_RE = re.compile(r"^TCGA_([A-Z0-9]{2})_")


def preprocess_flair(image: np.ndarray, source: str | None = None) -> torch.Tensor:
    """One decoded slice array -> the model's input tensor, ``(1, H, W)`` float32.

    **This is the single definition of the model's input contract.** The
    training dataset calls it and so does the inference service; neither
    reimplements it. Train/serve preprocessing skew is the failure mode where a
    model silently produces nonsense because it is fed something subtly
    different from what it learned on, and it does not announce itself — the
    only durable defence is that there is exactly one code path, not two that
    are meant to agree. Do not inline any part of this anywhere else.

    Deliberately **stateless**: the scaling is a fixed ``/255``, not a mean/std
    fitted on the training split, and there is no resizing. Nothing here depends
    on which data the function has seen, so there are no statistics that would
    have to be persisted alongside a checkpoint and kept in sync with it. If a
    fitted normalisation is ever introduced, that stops being true and the
    statistics become part of the checkpoint.

    ``source`` is used only to name the offending file in error messages; it has
    no effect on the returned tensor.

    Raises:
        ValueError: if the array is not an ``(H, W, C>=2)`` ``uint8`` image.
    """
    where = f" at {source}" if source else ""

    if image.ndim != 3:
        # Grayscale is rejected rather than guessed at. A single-channel upload
        # *might* be FLAIR, but it might equally be a rendered or pre-extracted
        # slice, and treating one as the other is precisely the silent skew this
        # function exists to prevent. Callers that genuinely have bare FLAIR
        # should say so explicitly rather than rely on an inference here.
        raise ValueError(
            f"expected a 3-dimensional (H, W, C) image, got shape "
            f"{image.shape}{where}; single-channel input is not accepted "
            f"because its channel meaning is ambiguous"
        )
    if image.shape[2] < FLAIR_CHANNEL + 1:
        raise ValueError(
            f"expected at least {FLAIR_CHANNEL + 1} channels to read FLAIR from "
            f"index {FLAIR_CHANNEL}, got shape {image.shape}{where}"
        )
    if image.dtype != np.uint8:
        # The /255 below only means "scale to [0, 1]" for 8-bit input. A 16-bit
        # TIFF would sail through it and produce values up to ~257, far outside
        # anything the model was trained on, with no error raised anywhere. The
        # LGG data is uniformly uint8, so this costs training nothing.
        raise ValueError(
            f"expected uint8 pixel data, got {image.dtype}{where}; the /255 "
            f"scaling below is only correct for 8-bit input"
        )

    flair = image[:, :, FLAIR_CHANNEL].astype(np.float32) / 255.0
    # (1, H, W) — single channel, as the model expects.
    return torch.from_numpy(flair).unsqueeze(0)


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


def source_site(patient_id: str) -> str:
    """``TCGA_DU_5872_19950223`` -> ``"DU"``, the TCGA source-site code.

    The site is the institution that contributed the study. Across the 110
    patients: DU 45, HT 34, CS 16, FG 14, EZ 1. Only ``DU = Duke`` has been
    confirmed against the TCGA source-site table; the rest are treated as
    opaque grouping keys, which is all the split needs them to be.
    """
    match = _SITE_RE.match(patient_id)
    if match is None:
        raise ValueError(
            f"cannot read a TCGA source site from patient id {patient_id!r}; "
            f"expected the form TCGA_<SITE>_<case>_<date>"
        )
    return match.group(1)


@dataclass(frozen=True)
class PatientSplit:
    """Three disjoint patient-id lists. Constructed only by the split functions."""

    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]

    def site_counts(self) -> dict[str, dict[str, int]]:
        """``{site: {"train": n, "val": n, "test": n}}`` — for the run manifest."""
        counts: dict[str, dict[str, int]] = {}
        for name, ids in (("train", self.train), ("val", self.val), ("test", self.test)):
            for pid in ids:
                counts.setdefault(source_site(pid), {"train": 0, "val": 0, "test": 0})
                counts[source_site(pid)][name] += 1
        return dict(sorted(counts.items()))


def stratified_patient_split(
    patient_ids: list[str],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 0,
) -> PatientSplit:
    """Patient-level train/val/test split, stratified by TCGA source site.

    Deliberately *not* a generalisation of :func:`patient_level_split`, which is
    frozen: `failure_analysis` gates on reproducing the v0.1 numbers, and that
    gate is only meaningful while seed 0 still yields the exact 88/22 boundary
    those numbers were measured on. The small duplication below buys that
    guarantee outright rather than defending it with a test.

    **Stratified because composition risk exceeds the precision it costs.** Miss
    rates differ markedly by site (DU 30.9% vs HT 14.0% on the v0.1 val split),
    and a site-skewed draw of ~16 test patients could move the headline by more
    than any modelling change under test — with no way to tell which happened.
    The cost is that the test set is not a simple random sample, so a CI over it
    is mildly conservative. That is the better trade.

    Allocation runs per site, so a site is represented in a split roughly in
    proportion to its size; sites too small to yield a whole patient at these
    fractions (EZ, n=1) land entirely in train, where they cannot inject
    single-patient noise into a reported number.
    """
    for name, fraction in (("val_fraction", val_fraction), ("test_fraction", test_fraction)):
        if not 0.0 < fraction < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {fraction}")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError(
            f"val_fraction + test_fraction must leave patients for training, got "
            f"{val_fraction} + {test_fraction}"
        )

    ids = sorted(patient_ids)
    if len(ids) < 3:
        raise ValueError(f"need >=3 patients for a three-way split, got {len(ids)}")

    by_site: dict[str, list[str]] = {}
    for pid in ids:
        by_site.setdefault(source_site(pid), []).append(pid)

    rng = np.random.default_rng(seed)
    train: list[str] = []
    val: list[str] = []
    test: list[str] = []

    # Sites in sorted order under one rng, so the result depends on the seed and
    # not on dict insertion order.
    for site in sorted(by_site):
        shuffled = list(rng.permutation(sorted(by_site[site])))
        n = len(shuffled)
        n_test = round(n * test_fraction)
        n_val = round(n * val_fraction)

        # Never let a site be consumed entirely by val+test. A site the model
        # never trains on is a silent generalisation trap dressed up as a
        # held-out set: it would be scored as if it were in-distribution.
        while n_test + n_val >= n and n_test + n_val > 0:
            if n_test >= n_val:
                n_test -= 1
            else:
                n_val -= 1

        test.extend(shuffled[:n_test])
        val.extend(shuffled[n_test : n_test + n_val])
        train.extend(shuffled[n_test + n_val :])

    if not val or not test:
        raise ValueError(
            f"split left val={len(val)} test={len(test)} patients; {len(ids)} patients "
            f"across {len(by_site)} sites is too few for {val_fraction}/{test_fraction}"
        )
    # str() because rng.permutation yields np.str_, which serialises to JSON only
    # by accident of subclassing and reads confusingly in a manifest.
    return PatientSplit(
        train=tuple(sorted(str(pid) for pid in train)),
        val=tuple(sorted(str(pid) for pid in val)),
        test=tuple(sorted(str(pid) for pid in test)),
    )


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

        # Delegates to the shared contract — see `preprocess_flair`. The
        # inference service enters the same function from the other side.
        flair = preprocess_flair(
            np.asarray(Image.open(pair.image_path)), source=str(pair.image_path)
        )

        mask = np.asarray(Image.open(pair.mask_path))
        if mask.shape != tuple(flair.shape[-2:]):
            raise ValueError(
                f"mask/image shape mismatch at {pair.image_path}: "
                f"{mask.shape} vs {tuple(flair.shape[-2:])}"
            )
        # Source masks are 0/255; anything non-zero is foreground.
        binary_mask = (mask > 0).astype(np.float32)

        # (1, H, W) — single channel, as the model expects.
        return flair, torch.from_numpy(binary_mask).unsqueeze(0)
