# Failure modes on the validation split — v0.1 (historical)

> **This is the v0.1 analysis, kept deliberately as history and not updated.** It
> describes `weights-v0.1` (`unet_full.pt`) on the original two-way 88/22 patient
> split. Every number below is pinned to *that* checkpoint on *that* split — the
> gate reproduces **0.7906 / 0.6537** exactly, which is what keeps the v0.1
> record independently verifiable — and none of it has been touched to reflect
> v0.2. The shipped model is now v0.2; its failure analysis, on the
> site-stratified validation split, is in
> [`failure-modes-v0.2.md`](failure-modes-v0.2.md). Read the two side by side
> with care: they are measured on **different validation patients** (22 drawn at
> random here, 16 stratified there), so a difference between them is not by
> itself a change in the model.
>
> Reproduce this document from the default (v1) profile:
> ```bash
> PYTHONPATH=src python -m unet_seg.failure_analysis --reuse-records    # from cache
> PYTHONPATH=src python -m unet_seg.failure_analysis --figures          # full run
> PYTHONPATH=src python -m unet_seg.failure_analysis --threshold-sweep  # + the sweep
> ```

Written 2026-07-22. Produced by `src/unet_seg/failure_analysis.py`; every number
below can be re-derived from `docs/val-slice-records.csv`, which holds the
per-slice pixel counts and is committed precisely so this can be checked without
the dataset or the checkpoint on disk.

The run is gated: it recomputes pooled Dice/IoU from the per-slice counts and
refuses to report unless they reproduce the published **0.7906 / 0.6537** on 22
patients / 710 slices. They did, exactly, on a fresh inference pass. Everything
here is at `MASK_THRESHOLD = 0.5`, the same constant the reported metric and the
inference service use.

## The headline

**The model's problem is detection, not delineation.** When it finds a lesion at
all it segments it about as well as the reference oracle does; the entire deficit
between 0.79 and 0.84 sits in the slices where it outputs nothing.

| | Pooled Dice |
|---|---|
| Whole val split (the published number) | 0.7906 |
| Tumour-bearing slices only | 0.7913 |
| **Tumour-bearing slices it did not miss outright** | **0.8544** |

Median per-slice Dice on those recovered slices is 0.8584. The dataset author's
pretrained model reports ~0.84 overall. So the segmentation head is not the
weak component — 65 all-or-nothing failures are.

## Stratifying by ground truth first

Empty and tumour-bearing slices do not share a meaningful metric, so they are
separated before anything is computed. On an empty slice Dice is 1.0 for a
correct silence and 0.0 for a single stray pixel, with nothing in between;
averaging that against real Dice scores produces a number that means nothing.

| Stratum | Slices | Share |
|---|---|---|
| Tumour-bearing | 248 | 34.9% |
| Empty | 462 | 65.1% |

### Empty slices are not the problem

| | |
|---|---|
| Left correctly empty | 458 / 462 — **99.1%** |
| Fired at all | 4 — 0.9% |
| Total false-positive pixels | 727 across the whole stratum |

Four slices, and the largest spurious region is 555 px. This settles a question
PLAN.md left open: the `pos_weight = 4.0` choice — kept deliberately low so the
sampler and the loss would not over-correct together — did not buy false
positives. It arguably bought too few.

## The left tail: 65 complete misses

Per-slice Dice on the 248 tumour-bearing slices is **bimodal**, not spread:

```
exactly 0.000            65   26.2%  ######..................
0.0 < Dice <= 0.2         2    0.8%  ........................
0.2 < Dice <= 0.4         2    0.8%  ........................
0.4 < Dice <= 0.6        10    4.0%  #.......................
0.6 < Dice <= 0.8        42   16.9%  ####....................
0.8 < Dice <= 1.0       127   51.2%  ############............
```

Only 14 slices (5.6%) land strictly between 0 and 0.6. The model either finds
the lesion and segments it well, or it returns nothing at all. There is almost
no middle ground, which is why a pooled 0.79 is such a poor description of the
behaviour — it is the average of a population that essentially never scores 0.79.

Errors are missed lesion, not over-call, by a wide margin:

| | Pixels |
|---|---|
| True positive | 323,729 |
| False negative (lesion missed) | 124,668 |
| False positive (over-called) | 46,082 |

Recall 0.7220, precision 0.8754 — **FN:FP = 2.71:1**. And the complete misses
hold **60,383 of those 124,668 missed pixels (48.4%)**. Half of everything the
model fails to find is in slices where it found nothing.

## Are the misses small lesions? Half the story

Miss rate falls sharply with lesion size, so the small-lesion hypothesis is
real — but it is not where the pixels go.

| GT area | Slices | Missed | Miss rate | Pooled Dice |
|---|---|---|---|---|
| 1–50 px | 5 | 5 | **100%** | 0.0000 |
| 51–150 px | 9 | 9 | **100%** | 0.0000 |
| 151–400 px | 24 | 13 | 54.2% | 0.4884 |
| 401–1000 px | 65 | 19 | 29.2% | 0.6586 |
| 1001–2500 px | 76 | 9 | 11.8% | 0.7723 |
| 2501+ px | 69 | 10 | 14.5% | 0.8291 |

Every one of the 14 slices with a lesion under 150 px is missed — a clean,
deterministic failure. But those 14 slices are **0.21% of the total lesion mass**
in the split. Fixing them entirely would be nearly invisible in pooled Dice.

The pixels are lost elsewhere. **19 of the 65 complete misses have lesions
larger than 1000 px, and they account for 34.7% of all missed pixels in the
split.** Those are not subtle targets, and they are heavily concentrated:

| Patient | Large misses (>1000 px) |
|---|---|
| `TCGA_DU_5872_19950223` | 12 |
| `TCGA_DU_7013_19860523` | 5 |
| `TCGA_CS_6186_20000601` | 1 |
| `TCGA_HT_7860_19960513` | 1 |

Seventeen of nineteen come from two patients. So there are **two distinct
failure populations**: small lesions missed reliably and cheaply, and large
lesions missed occasionally and expensively, in a couple of scans.

## Concentration by patient

17 of 22 validation patients have at least one complete miss, so this is not one
bad scan — but the worst three hold 34 of the 65 (52%).

| Patient | Tumour slices | Missed | Miss rate | Pooled Dice |
|---|---|---|---|---|
| `TCGA_HT_7860_19960513` | 6 | 5 | 83.3% | 0.1007 |
| `TCGA_DU_5872_19950223` | 21 | 13 | 61.9% | 0.2649 |
| `TCGA_FG_A60K_20040224` | 24 | 14 | 58.3% | 0.6513 |
| `TCGA_DU_7013_19860523` | 12 | 7 | 58.3% | 0.4262 |
| `TCGA_CS_6188_20010812` | 4 | 2 | 50.0% | 0.3597 |
| … | | | | |
| `TCGA_HT_8114_19981030` | 11 | 0 | 0.0% | 0.9504 |

Per-patient pooled Dice spans **0.1007 to 0.9504** around a median of 0.7898.
The spread across patients is larger than any gain the remaining PLAN.md items
are likely to produce, which is worth remembering before optimising the mean.

Read the rates with the counts. `TCGA_CS_6188_20010812` has four tumour-bearing
slices; its 50% is two slices and should not be read as a patient-level finding.
`TCGA_DU_5872_19950223` at 21 slices and `TCGA_FG_A60K_20040224` at 24 are the
two that carry real weight.

Note that `TCGA_DU_7013_19860523` — the patient in the v0.1 README's example —
is on this list. That example is a genuine mid-range success; the same scan also
contains five complete misses of lesions over 1000 px.

## Position within the scan: a confound, not a finding

| Relative position | Slices | Missed | Miss rate | Median GT px |
|---|---|---|---|---|
| 0.2–0.4 | 21 | 10 | 47.6% | 1152 |
| 0.4–0.6 | 96 | 27 | 28.1% | 1466 |
| 0.6–0.8 | 107 | 20 | 18.7% | 1476 |
| 0.8–1.0 | 24 | 8 | 33.3% | 733 |

Miss rate is higher at both ends of a scan, but so is lesion smallness: the
0.8–1.0 band has a median lesion of 733 px against ~1470 px mid-scan. Tumour
extent tapers at the edges of the lesion's span by construction, so position and
size are confounded and this table does not separate them. **There is no
evidence here for an independent slice-position effect**, and the size table
above is the one to act on. Testing position properly would need size-matched
comparison, which 248 slices will not support.

## What the misses look like

Selected by rule — the complete misses nearest the 25th, 50th and 75th
percentile of missed-lesion size — rather than by eye.

The figure for this 228 px miss is not published, because it shows a patient
scan; `--figures` makes it locally from the dataset and the weights.

A 228 px lesion in the cortical ribbon (p25 of missed size). Thin, peripheral,
and low-contrast against adjacent grey matter.

The figure for this 573 px miss is not published, because it shows a patient
scan; `--figures` makes it locally from the dataset and the weights.

573 px, the median missed lesion.

The figure for this 1151 px miss is not published, because it shows a patient
scan; `--figures` makes it locally from the dataset and the weights.

1151 px (p75) — large, and the FLAIR hyperintensity is visibly faint. This is
the expensive category: nothing about the size makes it hard, but the contrast
is weak enough that the model stays silent rather than producing a partial mask.

## The misses are not near-misses: a threshold sweep says so

The unspent false-positive budget above — 727 spurious pixels across 462 empty
slices, against 124,668 missed — makes the model look merely under-confident,
and suggests an almost free fix: threshold lower than 0.5. **That is wrong, and
it is worth recording why**, because it was the first conclusion drawn here
before it was measured.

`--threshold-sweep` recounts at eight thresholds in a single forward pass
(ungated, and it does not change `MASK_THRESHOLD`):

| Threshold | Pooled Dice | Complete misses | Empty slices fired | FP px on empty |
|---|---|---|---|---|
| 0.05 | 0.7834 | 64 | 5 | 1,092 |
| 0.10 | 0.7891 | 64 | 4 | 967 |
| 0.20 | 0.7917 | 64 | 4 | 868 |
| 0.30 | **0.7921** | 64 | 4 | 816 |
| 0.40 | 0.7914 | 64 | 4 | 766 |
| **0.50 (deployed)** | 0.7906 | 65 | 4 | 727 |
| 0.60 | 0.7892 | 65 | 3 | 689 |
| 0.70 | 0.7872 | 65 | 3 | 651 |

Dropping the threshold by a factor of ten recovers **one** of the 65 complete
misses. Pooled Dice peaks at 0.7921 at threshold 0.30 — a gain of 0.0015, far
inside the noise of a curve whose adjacent epochs swing 0.55 to 0.79 — and gets
*worse* below 0.2.

This is the strongest evidence in this document for the detection framing. On a
missed slice the model is not outputting 0.4 where 0.5 was needed; it is
outputting nothing at all, and no threshold reachable from here will find it.
The failure is total rather than marginal, so it cannot be fixed at the decision
boundary and has to be fixed in what the model learns.

## What this implies

1. **Post-hoc threshold tuning is a dead end here** — measured above, not
   assumed. The conservative operating point is a symptom, not the cause.
   The remaining lever on the same observation is training-time: the
   **`pos_weight` sweep** (PLAN.md item 4) should go *upward*, toward 8 and 16,
   since more foreground pressure changes what the model learns rather than
   just where the boundary is drawn. Stated as the better hypothesis, not a
   confident prediction — the threshold result is a warning that "the model
   looks under-confident, so push it harder" reasoning can be wrong.
2. **Do not chase the tiny lesions for Dice.** Sub-150 px lesions are missed
   100% of the time and are 0.21% of lesion mass. Worth knowing clinically;
   nearly worthless as a metric target.
3. **The large-lesion misses in two patients are the actual Dice cost** — 34.7%
   of all missed pixels. Both patients (`TCGA_DU_5872`, `TCGA_DU_7013`) are from
   the same source site, and LGG is a five-institution collection whose site
   code is carried in the patient id — so site-level acquisition variability is
   a live and very cheap hypothesis to test. A first cut by site is in PLAN.md
   item 6; it is suggestive (DU 30.9% miss rate vs HT 14.0%) but confounded with
   patient at this sample size, and is not a finding yet.
4. **Per-patient variance dwarfs the remaining tuning gains.** 0.10 to 0.95
   across 22 patients, from one split at one seed. The three-way split (item 3)
   matters more than it looked, because a single split at this variance is not
   measuring what it appears to measure.

## Limits of this analysis

- One split, one seed, one checkpoint. The patient-level findings rest on 22
  patients and several rates rest on fewer than 10 slices.
- The validation split selected the checkpoint, so this describes the model on
  data it was tuned against — miss rates on genuinely unseen data are likely
  worse, not better.
- Threshold fixed at 0.5 throughout except in the sweep section, which is
  reported separately for that reason. Every other count is conditional on it.
- "Complete miss" is per-slice, not per-lesion. A lesion spanning several slices
  and missed on all of them counts once per slice; no 3D connected-component
  analysis was done, so these are not lesion-level detection rates.
