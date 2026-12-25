# Failure modes on the validation split — v0.2

Written 2026-07-24. Produced by `src/unet_seg/failure_analysis.py` under the
`v2` profile; every number below can be re-derived from
`docs/val-slice-records-v2.csv`, which holds the per-slice pixel counts and is
committed so this can be checked without the dataset or the checkpoint on disk.

```bash
PYTHONPATH=src python -m unet_seg.failure_analysis --variant v2 --figures        # full run
PYTHONPATH=src python -m unet_seg.failure_analysis --variant v2 --reuse-records  # from cache
```

The run is gated: it recomputes pooled Dice/IoU from the per-slice counts and
refuses to report unless they reproduce **0.8232 / 0.6995** on 16 patients / 557
slices — the val figure `unet_v2.pt` (epoch 18) was selected at. They did,
exactly, on a fresh inference pass. Everything here is at `MASK_THRESHOLD = 0.5`.

> **This is the *validation* split, and this document is descriptive, not a
> headline.** v0.2's headline is the held-out **test** number — pooled Dice
> **0.7732**, 95% patient-bootstrap CI [0.677, 0.833] — measured once and kept
> off this surface so it never becomes a tuning target. The 0.8232 gated here is
> a *selection* statistic: epoch 18 was chosen because it maximised it. Use it to
> read the model's error structure, not as a performance claim.
>
> **Do not diff this against v0.1 slice by slice.** The
> [v0.1 analysis](failure-modes-v0.1.md) is on 22 randomly-drawn validation
> patients; this is on 16 site-stratified ones. They
> share no guarantee of comparability, so where the two differ below it is called
> out as *suggestive*, confounded with the change of patients, and not attributed
> to the model.

## The headline

**The error balance has flipped relative to v0.1: v0.2 over-calls more than it
misses.** On tumour-bearing slices its false positives now outweigh its false
negatives — the reverse of v0.1, where missed lesion dominated by 2.71:1.

| | v0.2 (this split) | v0.1 (its own split) |
|---|---|---|
| Recall | 0.8547 | 0.7220 |
| Precision | 0.8165 | 0.8754 |
| FN : FP | **0.76 : 1** (FP-dominated) | 2.71 : 1 (FN-dominated) |
| Complete misses, share of tumour slices | **8.3%** (16 / 192) | 26.2% (65 / 248) |

The direction — more found, less missed, more over-called — is consistent and
plausible, but it spans a change of both training schedule *and* validation
patients and cannot be split between them here. Treat it as the shape of v0.2's
behaviour on these 16 patients, not as a measured improvement over v0.1.

## Stratifying by ground truth first

Empty and tumour-bearing slices do not share a meaningful metric, so they are
separated before anything is computed. On an empty slice Dice is 1.0 for a
correct silence and 0.0 for a single stray pixel, with nothing in between.

| Stratum | Slices | Share |
|---|---|---|
| Tumour-bearing | 192 | 34.5% |
| Empty | 365 | 65.5% |

### Empty slices: the false-positive budget is now being spent

| | |
|---|---|
| Left correctly empty | 347 / 365 — **95.1%** |
| Fired at all | 18 — 4.9% |
| Total false-positive pixels | 10,480 across the stratum |
| FP area when it fires (median / p90 / max) | 279 / 1,651 / 2,384 px |

This is the sharpest contrast with v0.1, which left 99.1% of empty slices
correctly blank and produced 727 spurious pixels in total. v0.2 fires on five
times as many empty slices and paints fourteen times the false-positive area,
and when it fires the region is often substantial (median 279 px, not a speck).
v0.1's analysis noted an *unspent* false-positive budget and hypothesised pushing
foreground pressure higher; v0.2 — same `pos_weight = 4.0`, different schedule
and split — is visibly spending that budget. Whether the cause is the schedule or
the patients is not separable here, but the operating point has clearly moved
toward over-call.

## The left tail is shorter, and the middle is fuller

Per-slice Dice on the 192 tumour-bearing slices:

```
exactly 0.000            16    8.3%  ##......................
0.0 < Dice <= 0.2         4    2.1%  ........................
0.2 < Dice <= 0.4         2    1.0%  ........................
0.4 < Dice <= 0.6        14    7.3%  ##......................
0.6 < Dice <= 0.8        36   18.8%  ####....................
0.8 < Dice <= 1.0       120   62.5%  ###############.........
```

Mean 0.7327, sd 0.2755; median 0.8429. Still weighted to the ends — 62.5% above
0.8 and a hard 8.3% at exactly zero — but **less starkly bimodal than v0.1**,
which put only 5.6% of slices strictly between 0 and 0.6 against v0.2's 10.4%
(20 slices across the 0.0–0.6 bands, excluding the complete misses). The
all-or-nothing character is softer here, though a pooled 0.82 still describes a
population that mostly does not score 0.82.

Pixel decomposition over tumour-bearing slices:

| | Pixels |
|---|---|
| True positive | 301,855 |
| False negative (lesion missed) | 51,318 |
| False positive (over-called) | 67,850 |

The complete misses hold **10,144 of the 51,318 missed pixels (19.8%)** across 16
slices — a much smaller share of the FN mass than v0.1's 48.4%, because there are
fewer complete misses and the remaining false negatives are spread across
partially-recovered lesions rather than concentrated in outright misses.

## Miss rate still falls with lesion size

| GT area | Slices | Missed | Miss rate | Pooled Dice |
|---|---|---|---|---|
| 51–150 px | 5 | 4 | **80.0%** | 0.2397 |
| 151–400 px | 14 | 5 | 35.7% | 0.4679 |
| 401–1000 px | 47 | 4 | 8.5% | 0.6918 |
| 1001–2500 px | 67 | 3 | 4.5% | 0.8123 |
| 2501+ px | 59 | 0 | **0.0%** | 0.8825 |

The gradient is the same as v0.1's — small lesions are missed, large ones are
not — but shallower at the bottom: v0.1 missed 100% of everything under 150 px,
v0.2 misses 80% of the 51–150 px band and recovers every lesion over 2500 px.
The smallest lesion in this split is 60 px (there is no 1–50 px bin), so the
"missed 100% of sub-150 px" statement from v0.1 has no direct counterpart here.
Median missed lesion is 348 px against a median recovered lesion of 1,756 px.

## Concentration by patient

9 of 16 validation patients have at least one complete miss; the worst three hold
10 of the 16.

| Patient | Tumour slices | Missed | Miss rate | Pooled Dice |
|---|---|---|---|---|
| `TCGA_DU_7306_19930512` | 13 | 6 | 46.2% | 0.3650 |
| `TCGA_DU_5852_19950709` | 8 | 2 | 25.0% | 0.4792 |
| `TCGA_DU_5854_19951104` | 10 | 2 | 20.0% | 0.8444 |
| `TCGA_HT_7877_19980917` | 9 | 1 | 11.1% | 0.8344 |
| `TCGA_DU_7298_19910324` | 13 | 1 | 7.7% | 0.9127 |
| … | | | | |
| (7 patients) | | 0 | 0.0% | 0.81–0.88 |

Per-patient pooled Dice over **all** slices spans **0.3650 to 0.9211** around a
median of 0.8284 (min `TCGA_DU_7306`, max `TCGA_DU_6400`). The spread is
narrower than v0.1's 0.10–0.95, but this is 16 patients against 22 and a
different draw, so read it as "still wide" rather than "tightened".

Read the rates with the counts. `TCGA_DU_5852` has 8 tumour-bearing slices, so
its 25% is two slices. `TCGA_DU_7306` — 6 misses over 13 slices, pooled Dice
0.3650 — is the one patient carrying real weight in the left tail, and it is a DU
(Duke) scan, which keeps the site hypothesis from PLAN.md item 6 alive without
confirming it: a single patient cannot.

## Position within the scan: still a confound

| Relative position | Slices | Missed | Miss rate | Median GT px |
|---|---|---|---|---|
| 0.2–0.4 | 34 | 3 | 8.8% | 1,376 |
| 0.4–0.6 | 77 | 6 | 7.8% | 2,304 |
| 0.6–0.8 | 50 | 2 | 4.0% | 1,518 |
| 0.8–1.0 | 31 | 5 | 16.1% | 843 |

Miss rate rises at the tail end of the scan (16.1% in the last fifth), but so
does lesion smallness — median 843 px there against 1,518–2,304 px mid-scan.
Position and size are confounded by construction, exactly as in v0.1, and 192
slices will not separate them. **No independent slice-position effect is
demonstrable here.**

## What the misses and a typical prediction look like

Selected by rule, not by eye — the representative slice is the one nearest the
joint median of per-slice Dice and lesion area; the miss examples are the
complete misses nearest the 25th/50th/75th percentile of missed-lesion size.

The figure for this slice is not published, because it shows a patient scan;
`--figures` makes it locally from the dataset and the weights.

`TCGA_DU_6400_19830518` slice 31 — Dice 0.8559 at threshold 0.5, against 1,428
true-positive, 62 missed and 419 false-positive pixels. Its per-slice Dice and
lesion area (1,490 px) sit almost exactly on this split's medians (0.8429 /
1,518 px). The lesion is recovered almost whole, and the error is over-call
along the medial margin — the FP-heavy signature this split shows in aggregate,
not the missed-lesion failure that characterised v0.1.

The figure for this 196 px miss is not published, because it shows a patient
scan; `--figures` makes it locally from the dataset and the weights.

`TCGA_DU_5854` slice 31 — 196 px (p25 of missed size), thin and peripheral.

The figure for this 382 px miss is not published, because it shows a patient
scan; `--figures` makes it locally from the dataset and the weights.

`TCGA_DU_5854` slice 30 — 382 px, the median missed lesion.

The figure for this 760 px miss is not published, because it shows a patient
scan; `--figures` makes it locally from the dataset and the weights.

`TCGA_DU_5852` slice 18 — 760 px (p75). Larger, but faint on FLAIR; the model
stays silent rather than producing a partial mask, the same expensive category
v0.1 flagged.

## What this implies

1. **The lever has changed direction from v0.1.** v0.1 was under-confident with
   an unspent FP budget, and the standing hypothesis was to push `pos_weight`
   *up*. v0.2 is already FP-dominated on this split, so more foreground pressure
   is now the wrong direction — if anything the `pos_weight` sweep (PLAN.md item
   4) should reconsider its lower end. Held loosely: this is one val split and
   the shift is confounded with the change of patients.
2. **Small lesions are still missed, and still cheap.** The 51–150 px band is
   missed 80% of the time; those lesions are a negligible share of pixel mass.
   Clinically worth knowing, nearly worthless as a Dice target — unchanged from
   v0.1.
3. **The site hypothesis is neither confirmed nor dead.** The worst patient by a
   distance is a DU scan, consistent with PLAN.md item 6, but it is a single
   patient and this split has too few per site to test it. Testing it properly
   still needs the whole cohort, as item 6 says.
4. **This is a description of the selection split, not a generalisation
   estimate.** The one clean number for v0.2 is the held-out test result; this
   document exists to explain *how* the model fails, and the honest summary is
   that it now fails by over-calling as often as by missing.

## Limits of this analysis

- One split, one seed, one checkpoint. The patient-level findings rest on 16
  patients and several rates rest on fewer than 10 slices.
- The validation split selected the checkpoint, so this describes the model on
  data it was tuned against — error rates on genuinely unseen data are the
  test-split story, not this one.
- Comparisons to v0.1 throughout are across **different validation patients** and
  are flagged as suggestive, never as measured differences in the model.
- Threshold fixed at 0.5. "Complete miss" is per-slice, not per-lesion; no 3D
  connected-component analysis was done, so these are not lesion-level detection
  rates.
