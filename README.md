# U-Net Brain MRI Segmentation

2D U-Net for FLAIR abnormality segmentation on the LGG brain-MRI dataset, with a
containerised FastAPI inference endpoint.

**Status: in progress.** The segmentation model trains and produces preliminary
numbers (see [Results](#results)). The inference service is built, containerised
and verified — the image has been run and serves predictions (see
[Running the service](#running-the-service)). Figures below are marked
preliminary where they are, and the caveats are stated with them rather than
left implied.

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

**Training and inference share one preprocessing function.** Train/serve skew —
where a served model quietly returns nonsense because it is fed something
subtly different from what it learned on — raises no error and looks exactly
like a model that simply underperforms. So `data.preprocess_flair` is the single
definition of the input contract, called by both the training dataset and the
service, and `test_preprocess.py` asserts the two paths produce **bit-identical**
tensors, entering through the service's own decode function rather than calling
the shared one directly. Separate tests pin the channel index and scaling to
fixed numbers, because agreement alone is not correctness: changing
`FLAIR_CHANNEL` moves both paths together and every equality test would still
pass.

The preprocessing is deliberately stateless — a fixed `/255`, no resize, nothing
fitted on the training split — so there are no statistics that must be persisted
alongside a checkpoint and kept in sync with it.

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

`POST /predict` takes one 256×256 slice and returns its FLAIR abnormality mask;
`GET /health` reports readiness. Interactive API docs at `/docs` once running.

### 1. Get the weights

Not committed — 31 MB — so they ship as a release asset under the tag
`weights-v0.1` rather than in the repo:

```bash
gh release download weights-v0.1 --pattern 'unet_full.pt' --dir models/
```

While this repo is private that download needs an authenticated `gh`.

Alternatively train your own and point `UNET_MODEL_PATH` at the result — see
[Reproducing](PLAN.md#reproducing). The service reports whichever checkpoint it
loaded as a content hash at `/health`, so there is never ambiguity about which
weights answered a request.

### 2. Build and run

```bash
docker build -t unet-seg .
docker run --rm -p 8000:8000 -v "$(pwd)/models:/app/models:ro" unet-seg
```

The weights are mounted rather than baked in, so a new checkpoint does not need
a new image.

**Verified**, not just written: built and run on Apple Silicon under colima
(docker 29.5.2, native arm64, no `--platform` flag). Image is **1.38 GB on disk
/ 286 MB compressed**, of which 933 MB is the pip layer — torch dominates even
CPU-only. The container reports `healthy`, runs as non-root uid 10001, reads the
bind mount read-only, and served a held-out validation slice at ~155 ms
inference. Its prediction is pixel-identical to the same slice run on the host.

The whole path above was exercised end to end from an empty directory: fetch the
release asset, `docker run` against it, get a prediction. The checkpoint hash at
`/health` matches the release asset's SHA-256.

> **On colima:** bind-mount sources must live somewhere the VM shares — `$HOME`
> is, `/tmp` is **not**. Mounting a path outside the shared set does not error;
> Docker creates an empty directory inside the VM and mounts that, so the
> service starts against no weights. It fails loudly when it does (`no
> checkpoint at /app/models/unet_full.pt`), but the *cause* is the mount, not a
> missing download.

The x86_64 build is *not* verified — wheel availability was confirmed by
dependency resolution, but only arm64 was actually built.

To run without Docker:

```bash
pip install -r requirements-service.txt
PYTHONPATH=src uvicorn unet_seg.service.app:app --port 8000
```

### 3. Call it

```bash
curl -s localhost:8000/health
# {"status":"ok","model_version":"sha256:aeefc7126250","device":"cpu",
#  "base_width":32,"depth":4}

# JSON: mask as a base64 PNG, plus metadata
curl -s -X POST -F "file=@data/kaggle_3m/TCGA_CS_4944_20010208/TCGA_CS_4944_20010208_10.tif" \
     localhost:8000/predict

# The mask as a raw PNG you can open
curl -s -X POST -F "file=@<slice>.tif" \
     "localhost:8000/predict?format=png" -o mask.png
```

`?threshold=` overrides the 0.5 default. 255 in the returned mask is
abnormality, 0 is background.

### Input requirements

The service refuses anything it cannot serve honestly rather than resizing or
guessing, because a segmentation model fed slightly-wrong input returns a
confident wrong answer rather than an error:

| Requirement | Why |
|---|---|
| Exactly 256×256 | The model saw only native-resolution slices. Resizing would apply a transform the training data never did. |
| 3-channel, `uint8` | FLAIR is read from **channel 1** of the source `(pre-contrast, FLAIR, post-contrast)` TIFF. |
| Not grayscale | A single-channel image has no unambiguous channel meaning — better to reject than to assume it is FLAIR. |

All three return `422` with the reason. Uploaded images go through the *same*
`preprocess_flair` the training loader uses, and a bitwise test asserts the two
paths produce identical tensors — see [Method](#method).

### Configuration

| Variable | Default | |
|---|---|---|
| `UNET_MODEL_PATH` | `models/unet_full.pt` | checkpoint to load |
| `UNET_BASE_WIDTH` | `32` | must match how the checkpoint was trained |
| `UNET_DEPTH` | `4` | as above |
| `UNET_DEVICE` | `auto` | `auto` picks CUDA or CPU, never MPS |
| `UNET_LOG_LEVEL` | `INFO` | |

`base_width` and `depth` are configuration because a `state_dict` stores only
tensors — no architecture. A mismatch fails loudly at startup rather than
loading a differently-shaped model.

`auto` does not select MPS even where it is available, so that local and
containerised runs behave identically; `UNET_DEVICE=mps` forces it.

### Logging

One JSON object per request on stdout:

```json
{"ts":"2026-07-21T09:12:16.819+00:00","level":"INFO","message":"request",
 "request_id":"824b309a-…","method":"POST","path":"/predict","status":200,
 "latency_ms":238.49,"bytes":203102,"input":{"h":256,"w":256},
 "model_version":"sha256:aeefc7126250","device":"cpu","threshold":0.5,
 "inference_ms":194.31,"foreground_fraction":0.099457}
```

`latency_ms` and `inference_ms` are separate, so it is visible whether decode or
the model is the cost. `request_id` is also returned as an `x-request-id`
header, so a caller reporting a bad prediction can be traced to a log line.

**The uploaded filename and the pixel data are deliberately never logged.**
Filenames in medical imaging routinely carry patient identifiers, and this is a
service that could be pointed at something other than a public de-identified
dataset. Shape, byte count and timings answer the operational questions without
that risk.

## Not in scope

Stated up front rather than implied: no autoscaling, no authentication, no
monitoring stack, no CI/CD. One honest container, not a half-built platform.

## Layout

```
src/unet_seg/   importable package: data (loading, split, preprocessing),
                model (U-Net), train (loop, loss, metrics)
  service/      FastAPI app, config, schemas, JSON logging, inference
notebooks/      exploration, numbered and dated
configs/        training/inference config
data/           gitignored — see fetch instructions above
models/         gitignored — weights, fetched from a release asset
tests/          pytest
docs/           EDA notes, figures
Dockerfile      inference service image (CPU-only torch)
```

`service/inference.py` imports no web framework: everything that has to be
correct — decode, preprocess, checkpoint load, forward pass — is testable
without standing up a server, and `app.py` is a thin HTTP adapter over it.

## License

TBD before this repo goes public.
