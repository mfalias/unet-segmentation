# U-Net Brain MRI Segmentation

2D U-Net for FLAIR abnormality segmentation on the LGG brain-MRI dataset, with a
containerised FastAPI inference endpoint.

**Status: in progress.** Nothing below is a result yet — this README will carry
real numbers or say plainly that it doesn't.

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

Not yet measured. Will report Dice and IoU on the held-out patient split,
including failure modes.

## Running the service

Not yet built.

## Not in scope

Stated up front rather than implied: no autoscaling, no authentication, no
monitoring stack, no CI/CD. One honest container, not a half-built platform.

## Layout

```
src/unet_seg/   importable package: data, model, train, eval, service
notebooks/      exploration, numbered and dated
configs/        training/inference config
data/           gitignored — see fetch instructions above
models/         gitignored — trained weights
tests/          pytest
docs/           EDA notes, figures
```

## License

TBD before this repo goes public.
