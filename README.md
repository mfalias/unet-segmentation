# U-Net Brain MRI Segmentation

2D U-Net for FLAIR abnormality segmentation on the LGG brain-MRI dataset, with a
containerised FastAPI inference endpoint.

**There are two things here, and they are meant to be read separately.** The
engineering is a trained model behind a container whose predictions are verified
pixel-identical to the host's. The statistics are a set of **sampling-unit
decisions** — how patients were split, how the metric was pooled, how the
interval was resampled — each made deliberately, each stated with its reason,
and together deciding which one of the five Dice figures on this page may be
quoted. If you read one section, read
[How this was measured, and why](#how-this-was-measured-and-why): it is the part
that would still matter if the model were worse.

**Status: built end to end, and now measured on a held-out test split.**
The model is trained and evaluated, its failure modes are characterised
(see [Results](#results) and [`docs/failure-modes-v0.2.md`](docs/failure-modes-v0.2.md)),
the service is built, containerised and verified by actually running the image
(see [Running the service](#running-the-service)), and the licensing and
attribution are settled. Nothing below is a stub or a plan.

The shipped model is **v0.2** (`unet_v2.pt`), trained on a site-stratified
three-way split. Its one clean generalisation number is the held-out **test**
Dice of **0.7732** (95% patient-bootstrap CI [0.677, 0.833]) — the first figure
in this repo measured on patients used for neither training nor checkpoint
selection.

**This does not establish that v0.2 beats v0.1.** v0.1 never received a test
number, so the two cannot be compared on generalisation: v0.1's 0.7906 and
v0.2's 0.8232 are both *selection* statistics, each the best epoch of a run on
its own validation split. The test 0.7732 sitting slightly below both is
expected, not a regression — a best-of-N validation figure is optimistic by
construction, and a held-out number is what it was always going to regress
toward. v0.2 ships for a split-independent reason: it removed v0.1's training
instability (no epoch-14-style collapse), and it is the only checkpoint with a
held-out estimate at all.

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

## Data provenance and attribution

### Source

Slices and masks come from the
[Brain MRI segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
dataset published on Kaggle by **Mateusz Buda**, released under
**CC BY-NC-SA 4.0**. The manual FLAIR abnormality masks — the labels this model
learned from — are his work, not the imaging archive's and not mine.

The underlying imaging is the **TCGA-LGG** collection from
**[The Cancer Imaging Archive (TCIA)](https://www.cancerimagingarchive.net/collection/tcga-lgg/)**.
As of January 2022, TCIA holds brain collections under the NIH Controlled Data
Access Policy rather than a Creative Commons licence, because head imaging can
be used to reconstruct a face. **The current files hold no imaging data** —
`data/` is gitignored and must be fetched from Kaggle by each user under that
dataset's terms.

The repository does include results derived from the dataset: per-slice results
in `docs/val-slice-records.csv` and `docs/val-slice-records-v2.csv`, and the
patient split in `models/split_v2.json`. They use the dataset's de-identified
patient codes, which also appear in the docs, code and tests. Earlier commits
still contain example figures that show MRI slices.

### Required citations

Dataset and segmentation masks:

> Buda, M., Saha, A., & Mazurowski, M. A. (2019). Association of genomic
> subtypes of lower-grade gliomas with shape features automatically extracted by
> a deep learning algorithm. *Computers in Biology and Medicine*, 109, 218–225.

Imaging collection:

> Pedano, N., Flanders, A. E., Scarpace, L., Mikkelsen, T., Eschbacher, J. M.,
> Hermes, B., Sisneros, V., Barnholtz-Sloan, J., & Ostrom, Q. (2016). The Cancer
> Genome Atlas Low Grade Glioma Collection (TCGA-LGG) (Version 3). The Cancer
> Imaging Archive. https://doi.org/10.7937/K9/TCIA.2016.L4LTD3TK

Archive:

> Clark, K., Vendt, B., Smith, K., et al. (2013). The Cancer Imaging Archive
> (TCIA): Maintaining and Operating a Public Information Repository. *Journal of
> Digital Imaging*, 26(6), 1045–1057.

TCIA additionally requires this statement verbatim:

> The results published or shown here are in whole or part based upon data
> generated by the TCGA Research Network: http://cancergenome.nih.gov/

### What is mine and what is not

| | |
|---|---|
| **Mine** | The U-Net implementation, training loop, loss, metrics, inference service, container and tests — all of `src/`, `tests/`, `Dockerfile`. Written from the published architecture, not adapted from an existing implementation. |
| **Buda's** | The dataset, and the manual segmentation masks the model learned from. Also the pretrained reference model below. |
| **TCIA / TCGA** | The underlying MRI studies. |

The dataset author also publishes a pretrained model via `torch.hub` reporting
~0.84 Dice. It is used here **only as a reference oracle**, to check that this
project's numbers land in a plausible range. None of its code or weights are
vendored, adapted, or presented as this project's work, and the ~0.84 figure is
his result, not one reproduced here.

### Licensing

| | |
|---|---|
| **Code** (`src/`, `tests/`, `Dockerfile`) | Apache-2.0 — see [`LICENSE`](LICENSE) |
| **Trained weights** (`weights-v0.1`, `weights-v0.2`) | **CC BY-NC-SA 4.0**, inherited from the training data. **Not available for commercial use.** |
| **Per-slice results and patient split** (`docs/val-slice-records.csv`, `docs/val-slice-records-v2.csv`, `models/split_v2.json`) | **CC BY-NC-SA 4.0**, not Apache-2.0. Derived from the dataset, with its de-identified patient codes. Credit: Mateusz Buda and TCGA-LGG/TCIA. |
| **Dataset** | Not included. The current files hold no images from it; earlier commits still contain example figures. Fetch from Kaggle under CC BY-NC-SA 4.0. |

The code licence does not and cannot extend to the weights: they are a
derivative of a ShareAlike-licensed dataset owned by someone else. Whether
trained model parameters constitute a derivative work of their training data is
legally unsettled; this repository takes the conservative reading and treats
them as such. See [`NOTICE`](NOTICE) for the full third-party statement.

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

The dataset author's pretrained model is used only as a reference oracle, never
vendored or adapted — see
[Data provenance and attribution](#data-provenance-and-attribution).

## How this was measured, and why

Three decisions determine every number below. They are collected here because
each is stated in its own section as a passing remark, and read that way none of
them looks like a choice — the point is that **all three are choices, and they
deliberately do not use the same unit.**

| | Unit | Why that unit |
|---|---|---|
| **The split** | **patient** | Adjacent slices in one scan are near-duplicates. A slice-level split puts copies of the same anatomy on both sides of the boundary, and the metric measures memorisation while looking like generalisation. |
| **The metric** | **slice**, pooled | About two thirds of slices contain no abnormality. Averaging Dice per image scores an all-background predictor at **0.651**; pooling scores it at **0.000**. Per-image averaging rewards predicting nothing. |
| **The interval** | **patient**, resampled | The bootstrap resamples the 16 test patients, not the 644 slices. Resampling near-duplicate slices treats them as independent observations and fabricates precision — it would narrow the interval without adding information. |

**The metric pools over slices while the interval resamples patients, and that
mismatch is intentional.** Pooling asks *how much abnormality was correctly
segmented across this data*, where every slice is evidence. The interval asks
*how far this estimate would move on a different sample of patients*, where the
independent draw is a person, not a slice. Using patients for both would discard
the tumour-free slices that make the pooled metric honest; using slices for both
would report a confidence it has not earned.

**And one decision about which number is quotable.** Three model-level pooled
Dice figures appear on this page — the held-out test 0.7732, and the two
validation figures 0.7906 (v0.1) and 0.8232 (v0.2). **Exactly one of the three
estimates generalisation: the test 0.7732.**
The two validation figures are *best-epoch* numbers — the maximum of a sequence
chosen on the split it was maximised over — so they are selection statistics and
optimistic by construction. The held-out set was scored once, after selection was
finished, and is never a tuning surface (structurally: `build_loaders` never
constructs a test loader, so training cannot score a split it has no loader for).

**What this buys, stated plainly:** the interval is wide enough — [0.6771,
0.8328] on 16 patients — that this test set **cannot rank v0.1 against v0.2**,
and the README says so rather than reaching for the two validation numbers that
appear to. That is the whole return on the discipline: it produces one
number that can be defended and two that may not be quoted, instead of three
that could all be quoted and none defended.

## Results

The shipped model is **v0.2**. The number to quote is the **held-out test**
result — 16 patients used for neither training nor checkpoint selection:

| Held-out test (v0.2) | Dice | IoU |
|---|---|---|
| Pooled over 16 patients / 644 slices | **0.7732** | 0.6302 |
| 95% patient-bootstrap CI (Dice) | [0.6771, 0.8328] | — |
| Per-patient pooled Dice — min / median / max | 0.322 / 0.788 / 0.872 | — |

The confidence interval resamples **patients**, not slices: adjacent slices in
one scan are near-duplicates, so resampling them would fabricate precision. At
n=16 the interval is ±0.078, wider than the gap between any two numbers on this
page — which is the point. This test set can estimate the model but cannot rank
v0.1 against v0.2. The per-patient spread (0.32 to 0.87) is the real finding; a
single pooled scalar hides it.

**The validation numbers below are selection statistics, not generalisation
estimates, and are not comparable across versions.** Each is the best epoch
chosen over a run, on that run's own validation split (v0.1: 22 random patients;
v0.2: 16 site-stratified). They describe the ceiling a run reached on data it
was tuned against, not what it does on unseen data.

| Selection statistic (best-epoch val Dice) | Dice | IoU |
|---|---|---|
| v0.1 (`unet_full.pt`, epoch 30, 22 val patients) | 0.7906 | 0.6537 |
| v0.2 (`unet_v2.pt`, epoch 18, 16 val patients) | 0.8232 | 0.6995 |

Metrics are pooled across the split rather than averaged per image: roughly two
thirds of slices contain no abnormality, and a per-image average would score an
all-background predictor at 0.651 instead of 0.000.

### The failure mode changed between versions

The two models fail in opposite directions, and for a reader the direction
matters more than the pooled number:

- **v0.1 tended to miss lesions.** On tumour-bearing slices its errors were
  false negatives by 2.71:1, and 26% of those slices scored exactly zero — the
  lesion was found or it was not, with little in between. A missed lesion is the
  costly error: nothing on screen to prompt a second look.
- **v0.2 tends to over-call.** Its errors invert to false-positive-dominated
  (FN:FP 0.76:1), and it fires on 4.9% of tumour-free slices against v0.1's
  0.9%. It misses far less (8% of tumour slices score zero, down from 26%) but
  paints abnormality where there is none more often. An over-call is easier to
  dismiss at a glance, but it adds review load and erodes trust.

Neither is strictly better; they trade one failure for the other. Full
breakdowns: [`docs/failure-modes-v0.2.md`](docs/failure-modes-v0.2.md) (current)
and [`docs/failure-modes-v0.1.md`](docs/failure-modes-v0.1.md) (history). The
comparison is **suggestive only** — the two are measured on different validation
patients, so the shift is confounded with the change of split and is not by
itself proof the model changed.

### What a typical prediction looks like

The figure for this slice is not published, because it shows a patient scan;
`--figures` makes it locally from the dataset and the weights.

`TCGA_DU_6400_19830518` slice 31, from a **held-out validation patient** — Dice
0.8559 at threshold 0.5, against 1,428 true-positive, 62 missed and 419
false-positive pixels.

**This slice was not chosen for looking good.** Of the 192 tumour-bearing v0.2
validation slices, its per-slice Dice (0.8559) and lesion area (1,490 px) both
sit almost exactly on that population's medians — 0.8429 and 1,518 px. The model
recovers the lesion almost whole and errs by over-calling along the medial
margin — the characteristic shape of v0.2's errors rather than an unlucky case.

One slice is an illustration, not evidence, and a *median* slice hides the
spread: 8.3% of tumour-bearing slices still score exactly 0.000 and 62.5% score
above 0.8. Read this slice as "what a mid-range success looks like", not as
typical performance. The figure is generated, not hand-made — `python -m
unet_seg.failure_analysis --variant v2 --figures` renders it and picks the slice
by that median rule rather than by eye.

**Caveats, in the order they matter:**

- **The held-out test number is one split at one seed.** 16 patients, ±0.078 at
  95%; it estimates the model but cannot rank v0.1 against v0.2, and a different
  split could move it.
- **The validation numbers selected their checkpoints**, so they are not
  generalisation estimates and are not comparable across versions — see above.
- **The failure mode is over-call, not miss** (v0.2): empty-slice false
  positives rose sharply from v0.1 while the detection weakness eased. Full
  breakdown in [`docs/failure-modes-v0.2.md`](docs/failure-modes-v0.2.md).

**Benchmark.** The dataset author's pretrained model reports ~0.84 Dice, which
is the target to reach. That figure is his result, not one reproduced here; see
[Data provenance and attribution](#data-provenance-and-attribution) for how his
model is and is not used.

Method notes and the full per-epoch curve are in [`PLAN.md`](PLAN.md).

## Running the service

`POST /predict` takes one 256×256 slice and returns its FLAIR abnormality mask;
`GET /health` reports readiness. Interactive API docs at `/docs` once running.

### 1. Get the weights

Not committed — 31 MB — so they ship as a release asset under the tag
`weights-v0.2` rather than in the repo:

```bash
gh release download weights-v0.2 --pattern 'unet_v2.pt' --dir models/
```

No authentication needed. If you would rather not install `gh`:

```bash
curl -L -o models/unet_v2.pt \
  https://github.com/mfalias/unet-segmentation/releases/download/weights-v0.2/unet_v2.pt
```

The previous checkpoint stays available as `weights-v0.1` (`unet_full.pt`) for
reproducing the v0.1 record.

Alternatively train your own and point `UNET_MODEL_PATH` at the result — see
[Reproducing](PLAN.md#reproducing). The service reports whichever checkpoint it
loaded as a content hash at `/health`, so there is never ambiguity about which
weights answered a request.

### 2. Build and run

```bash
docker build -t unet-seg .
docker run --rm -p 127.0.0.1:8000:8000 -v "$(pwd)/models:/app/models:ro" unet-seg
```

The service has no login, so this publishes the port on your own machine only.

The weights are mounted rather than baked in, so a new checkpoint does not need
a new image.

**Verified**, not just written: built and run on Apple Silicon under colima
(docker 29.5.2, native arm64, no `--platform` flag). Image is **1.38 GB on disk
/ 286 MB compressed**, of which 933 MB is the pip layer — torch dominates even
CPU-only. The container reports `healthy`, runs as non-root uid 10001, reads the
bind mount read-only, and served a held-out validation slice at ~155 ms
inference. Its prediction is pixel-identical to the same slice run on the host.

Rechecked on 2026-12-25 with Pillow 13.0.0: the image is 1.38 GB on disk /
287 MB compressed, the container reports `healthy`, and `/health` answers.
Everything else above is from the earlier image.

The whole path above was exercised end to end from an empty directory: fetch the
release asset, `docker run` against it, get a prediction. The checkpoint hash at
`/health` matches the release asset's SHA-256.

> **On colima:** bind-mount sources must live somewhere the VM shares — `$HOME`
> is, `/tmp` is **not**. Mounting a path outside the shared set does not error;
> Docker creates an empty directory inside the VM and mounts that, so the
> service starts against no weights. It fails loudly when it does (`no
> checkpoint at /app/models/unet_v2.pt`), but the *cause* is the mount, not a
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
# {"status":"ok","model_version":"sha256:9f393f0585d5","device":"cpu",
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
| `UNET_MODEL_PATH` | `models/unet_v2.pt` | checkpoint to load |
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
 "model_version":"sha256:9f393f0585d5","device":"cpu","threshold":0.5,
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
                model (U-Net), train (loop, loss, metrics),
                failure_analysis (val breakdown + the figure renderer)
  service/      FastAPI app, config, schemas, JSON logging, inference
notebooks/      exploration, numbered and dated
configs/        training/inference config
data/           gitignored — see fetch instructions above
models/         gitignored — weights, fetched from a release asset
tests/          pytest
docs/           failure-modes-v0.1.md and -v0.2.md, per-slice val records
                (v0.1 + v2); figures/ is gitignored, made by --figures
Dockerfile      inference service image (CPU-only torch)
```

`service/inference.py` imports no web framework: everything that has to be
correct — decode, preprocess, checkpoint load, forward pass — is testable
without standing up a server, and `app.py` is a thin HTTP adapter over it.

## License

**Code: [Apache-2.0](LICENSE).** Covers `src/`, `tests/`, `Dockerfile` and the
committed configuration and documentation, except the three data files below.

**Per-slice results and patient split: CC BY-NC-SA 4.0**, not Apache-2.0 —
`docs/val-slice-records.csv`, `docs/val-slice-records-v2.csv` and
`models/split_v2.json`. They are derived from the dataset and use its
de-identified patient codes. Credit: Mateusz Buda for the dataset and masks, and
TCGA-LGG/TCIA for the imaging.

**Trained weights (`weights-v0.1` and `weights-v0.2`): CC BY-NC-SA 4.0** —
inherited from the training data, **not available for commercial use**. The
Apache licence does not extend to them.

**Dataset: not included.** The current files hold no images from it; earlier
commits still contain example figures. Fetch from Kaggle under CC BY-NC-SA 4.0.

Full statement and required citations in
[Data provenance and attribution](#data-provenance-and-attribution) and
[`NOTICE`](NOTICE).
