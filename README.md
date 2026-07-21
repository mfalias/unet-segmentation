# U-Net Brain MRI Segmentation

2D U-Net for FLAIR abnormality segmentation on the LGG brain-MRI dataset, with a
containerised FastAPI inference endpoint.

**Status: in progress.** The segmentation model trains and produces preliminary
numbers (see [Results](#results)); the inference service is not built. Figures
below are marked preliminary where they are, and the caveats are stated with
them rather than left implied.

## Problem

Segment FLAIR abnormality regions in lower-grade glioma brain MRI slices.

## Data

[`mateuszbuda/lgg-mri-segmentation`](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
— 110 patients from TCIA, FLAIR sequences with manual abnormality masks.

Not committed to this repo (~2 GB). To fetch:

```bash
pip install kaggle
# place kaggle.json at ~/.kaggle/kaggle.json, chmod 600
kaggle datasets download -d mateuszbuda/lgg-mri-segmentation -p data/ --unzip
```

**Split is patient-level.** Slices from one patient never appear on both sides of
the train/val boundary — adjacent slices from the same scan are near-duplicates,
so a slice-level split would leak and inflate the metric.

## Method

Own U-Net implementation and training loop (`src/unet_seg/`).

The dataset author publishes a pretrained model via `torch.hub` reporting ~84%
Dice. That model is used **only as a reference oracle** to sanity-check that our
own numbers land in a plausible range. None of its code or weights are vendored
or presented as this project's work.

## Results

**Preliminary.** Validation Dice of roughly **0.71** across the plateau — the
mean over epochs 17–30 is 0.7112 (sd 0.056), with a best single epoch of
**0.7906**. IoU over the same range averages 0.5546, best 0.6537.

The plateau figure is the one to quote. The curve is noisy enough that adjacent
epochs swing between 0.55 and 0.79, so the best single epoch is the maximum of
30 draws from a noisy process and overstates what the model reliably does.

| | Dice | IoU |
|---|---|---|
| Plateau, epochs 17–30 (mean ± sd) | 0.711 ± 0.056 | 0.555 ± 0.064 |
| Best single epoch (30) | 0.791 | 0.654 |

Measured on 22 held-out patients / 710 slices, from a single patient-level split
at one seed. Metrics are pooled across the split rather than averaged per image:
roughly two thirds of slices contain no abnormality, and a per-image average
would score an all-background predictor at 0.651 instead of 0.000.

**Caveats, in the order they matter:**

- **The validation set was used to select the checkpoint, so this is not yet a
  clean generalisation estimate.** A three-way train/validation/test split is
  planned, and the final number should come from data never used for selection.
- Single split, single seed, no error bars — a different split could move these
  numbers and nothing here says by how much.
- The run had not converged: the best epoch was the last one.
- Failure modes not yet characterised.

**Benchmark.** The dataset author's pretrained model reports ~0.84 Dice, which
is the target to reach. The U-Net and training loop here are written
independently of theirs; their model is used only as a reference oracle to check
these numbers land in a plausible range, and none of its code or weights are
vendored or presented as this project's work.

Method notes and the full per-epoch curve are in [`PLAN.md`](PLAN.md).

## Running the service

Not yet built.

## Not in scope

Stated up front rather than implied: no autoscaling, no authentication, no
monitoring stack, no CI/CD. One honest container, not a half-built platform.

## Layout

```
src/unet_seg/   importable package: data (loading, split, preprocessing),
                model (U-Net), train (loop, loss, metrics)
notebooks/      exploration, numbered and dated
configs/        training/inference config
data/           gitignored — see fetch instructions above
models/         gitignored — trained weights
tests/          pytest
docs/           EDA notes, figures
```

## License

TBD before this repo goes public.
