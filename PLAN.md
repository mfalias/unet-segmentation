# Working notes — what actually worked

Written 2026-07-21, after the first full-dataset training run. This records what
was tried and what the evidence was, so the next session does not re-derive it.
It is a lab notebook, not a design document: where something is unverified or
uncertain it says so.

## Where the project stands

A 2D U-Net trains end to end on all 110 LGG patients and segments FLAIR
abnormality at **val Dice 0.7906 / IoU 0.6537** (best epoch, verified by
reloading the checkpoint). Reference oracle for this dataset is ~0.84 Dice, so
this is in a plausible range — close enough to be believable, not so close as to
suggest leakage.

Artifacts (gitignored):

- `models/unet_full.pt` — best-val-Dice weights, epoch 30
- `models/history_pw4.csv` — per-epoch curve
- `models/train_pw4.log` — full run log

## The service is built and verified, not just written

Added 2026-07-21. A containerised FastAPI endpoint serves the checkpoint, and
the image has actually been built and run — this is a measured result, not a
Dockerfile someone believes would work.

Built on Apple Silicon under colima (`docker` 29.5.2, native arm64):

| | |
|---|---|
| Image | 1.38 GB on disk, 286 MB compressed |
| Largest layer | 933 MB — the pip install, dominated by torch even CPU-only |
| Healthcheck | `healthy`, failing streak 0 |
| Runs as | uid 10001 `appuser`, non-root |
| Weights | bind-mounted read-only at `/app/models`, `rw=false` confirmed |
| Round-trip | `/health` 200; `/predict` 200 in ~189 ms inference |

**The container's prediction is pixel-identical to the host's.** The same
held-out val slice returns 2150 foreground pixels from both, and the decoded
masks compare equal under `np.array_equal`. The PNG *files* differ in size
(481 vs 520 bytes) because the manylinux Pillow wheel's zlib compresses
differently from the macOS one — encoding, not prediction. Worth knowing before
anyone diffs served PNGs byte-wise and concludes the model changed.

The four failure modes predicted before the build — non-root uid against the
bind mount, `COPY`/`PYTHONPATH` mismatch, healthcheck start-period too short,
and wheel-resolution differences — **none materialised**. The Dockerfile needed
no edits.

Not verified: the x86_64 build. Wheel availability for `manylinux_2_28_x86_64`
was confirmed by dependency resolution, but only arm64 was actually built.

## The problem that had to be solved

Two *separate* imbalances, which is why one fix was not enough:

| | Measurement |
|---|---|
| Slice-level | 65.1% of slices contain no tumour (2094 of 3219 train slices) |
| Pixel-level | foreground is 1.04% of all train pixels; ~3% within tumour slices |

On a 5-patient subset the model collapsed to predicting all-background and
scored **Dice 0.000** for three straight epochs. Loss was falling the whole
time — the pipeline was correct, the objective was just better satisfied by
predicting nothing.

## What was tried, and what happened

**Chosen: balanced sampling + `pos_weight`, both on train only.**

- `WeightedRandomSampler` lifts tumour-bearing slices from 34.9% to 50% of
  draws. Addresses the *slice* imbalance.
- `BCEWithLogitsLoss(pos_weight=4.0)` upweights foreground pixels. Addresses the
  *pixel* imbalance.
- Val loader is never sampled — it stays at the true 34.9% tumour rate, so the
  reported metric describes the real problem.

Result: Dice 0.000 → 0.2370 after one epoch, → ~0.70-0.79 in the plateau.

**`pos_weight` was deliberately kept low (4.0), not derived from raw pixel
statistics.** The sampler already balances slices, so the loss sees a much
milder imbalance than the raw 1% foreground rate suggests. A value tuned on raw
stats (~25-100) would over-correct on top of the sampler and buy false
positives. 4.0 worked first try; **this was never swept**, so it is an
untested-but-working value, not an optimum.

**Explicitly rejected: dropping empty slices.** They are real inference inputs —
two thirds of any scan — and the model must learn to predict nothing on them.
Filtering them would be faster (2.2 min/epoch vs 5) and would raise Dice on
tumour slices while producing a model that lights up on every empty slice it
meets. `test_sampler_keeps_empty_slices_reachable` exists to catch anyone
re-introducing this as an optimisation.

## Metric decision, with the number that justifies it

Dice and IoU are **pooled across the whole split**, not averaged per image.
On this val split an all-background predictor scores:

- **0.000** pooled
- **0.651** per-image-averaged

Per-image averaging would have reported the collapsed model as two-thirds
correct. Pooling is the only version of this metric that tells the truth here.

## Failure modes are characterised: it is a detection problem

Added 2026-07-22, closing "next steps" item 7. Full write-up with figures in
[`docs/failure-modes.md`](docs/failure-modes.md); the per-slice counts every
number rests on are committed at `docs/val-slice-records.csv`, so the findings
can be re-derived without the dataset or the checkpoint. Produced by
`src/unet_seg/failure_analysis.py`, which gates on reproducing 0.7906/0.6537
before it will report anything — it did, exactly, on a fresh inference pass.

**The model's weakness is detection, not delineation.** Conditional on finding a
lesion at all it segments it at roughly the reference oracle's level:

| | Pooled Dice |
|---|---|
| Whole val split | 0.7906 |
| Tumour-bearing slices only | 0.7913 |
| Tumour-bearing slices not missed outright | **0.8544** |

Per-slice Dice on the 248 tumour-bearing slices is **bimodal**: 65 slices (26.2%)
score exactly 0.000 and 127 (51.2%) score above 0.8, with only 14 (5.6%) strictly
between 0 and 0.6. The pooled 0.79 is the average of a population that almost
never scores 0.79.

**Empty slices are a non-problem.** 458 of 462 (99.1%) are left correctly empty;
4 fire, for 727 false-positive pixels in total. The low `pos_weight = 4.0`
did not buy false positives — it plausibly bought too few. Against 124,668
missed pixels (FN:FP = 2.71:1), there is a large unspent false-positive budget.

**The small-lesion hypothesis is real but not where the pixels are.** Every one
of the 14 slices with a lesion under 150 px is missed — 100%, deterministically —
but they are 0.21% of total lesion mass. Meanwhile 19 complete misses involve
lesions over 1000 px and hold 34.7% of all missed pixels, and 17 of those 19 are
in just two patients (`TCGA_DU_5872_19950223`, `TCGA_DU_7013_19860523`). Two
distinct failure populations, and the expensive one is not the small one.

**The misses are total, not marginal.** A threshold sweep (item 8 below) recovers
just one of the 65 at threshold 0.05. The model is not emitting a weak signal on
those lesions that a lower cutoff would catch — it is emitting nothing, so this
cannot be tuned away at the decision boundary.

**Slice position is confounded with lesion size** — miss rate rises at both ends
of a scan, but so does smallness (median 733 px in the last fifth vs ~1470
mid-scan). No independent position effect is demonstrable at n=248.

**Per-patient pooled Dice runs 0.1007 to 0.9504**, median 0.7898, across 22
patients. That spread is wider than any gain the items below are likely to
deliver, which is the strongest argument yet for item 3.

## Known problems

**The run had not converged.** Best Dice was the *final* epoch (30). The curve
was still climbing. More epochs will likely help; how much is unknown.

**The curve is unstable.** Epoch 14 collapsed to Dice 0.0102 with val loss
spiking to 0.4775, then recovered. Adjacent epochs routinely swing 0.55 → 0.79.
Cause is almost certainly constant 1e-3 Adam with no schedule and no gradient
clipping. Consequences:

- Best-checkpoint saving is load-bearing, not a nicety. A run stopped at epoch
  14 would have reported nothing.
- **0.7906 is the best of 30 draws from a noisy process**, which biases it high
  as an estimate of true performance. A fairer summary of the plateau is
  ~0.72 ± 0.06. Quote the plateau, not the peak, in anything user-facing.

**Single split, single seed.** Everything above is one 88/22 patient split at
seed 0. No error bars. A different split could move these numbers materially and
nothing here says by how much.

**No held-out test set.** The 22-patient val split has been used to select the
checkpoint, so it is no longer a clean estimate of generalisation. Reporting it
as a final result would overstate.

## Next, roughly in order of expected value

1. **Cosine LR schedule or ReduceLROnPlateau + grad clipping.** Targets the
   instability directly; also the most likely single source of remaining Dice.
2. **Train longer** — the curve had not flattened.
3. **Three-way split** (train/val/test) so a final number can be quoted from
   data never used for selection.
4. **Sweep `pos_weight` over {4, 8, 16}** — note the range moved *up* from
   {2, 4, 8} on 2026-07-22. The failure analysis shows the model far to the
   conservative side of a Dice-optimal operating point (FN:FP = 2.71:1, 727 FP
   px in total across 462 empty slices), so more foreground pressure is the
   better guess. Held loosely: the same reasoning predicted a lower threshold
   would help and item 8 measured that it does not. `pos_weight` at least
   changes what is *learned* rather than where the boundary sits, which is why
   it survives that result. ~2.5h per point serially; still only worth it
   once the schedule is fixed and the curve is stable enough for a comparison to
   mean anything.
5. **Augmentation** (flips, small rotations) — 88 training patients is not many.
6. **Do the complete misses concentrate by institution? New 2026-07-22.** The
   two patients holding 17 of the 19 large complete misses — `TCGA_DU_5872` and
   `TCGA_DU_7013` — are both Duke. LGG is a five-institution collection and the
   patient id carries the source site, so this costs nothing to test: the site
   code is characters 6-7 of the directory name and the per-slice records are
   already committed. Site-level acquisition variability (scanner, field
   strength, FLAIR sequence parameters) is a plausible mechanism for a model
   that emits *nothing* rather than something-imperfect, which is the shape of
   failure item 8's threshold sweep ruled out fixing at the decision boundary.

   Counts across all 110 patients: DU 45, HT 34, CS 16, FG 14, EZ 1. A first
   cut on the val split alone, by site, over tumour-bearing slices:

   | Site | Val patients | Tumour slices | Misses | Miss rate | Pooled Dice |
   |---|---|---|---|---|---|
   | FG | 2 | 31 | 15 | 48.4% | 0.7058 |
   | DU | 6 | 94 | 29 | 30.9% | 0.7203 |
   | CS | 6 | 37 | 9 | 24.3% | 0.7837 |
   | HT | 8 | 86 | 12 | 14.0% | 0.8567 |

   **Suggestive, not yet a finding, and not sufficient to act on.** DU is more
   than twice HT's miss rate over a decent 94 slices, but it is confounded with
   patient — `DU_5872` alone contributes 13 of DU's 29 — and FG's 48.4% is
   essentially one patient (`FG_A60K`, 24 slices). With 22 val patients across
   4 sites, site and patient are not separable. Testing it properly means
   scoring the *training* patients too (all 110, so ~5 patients per site
   minimum) and comparing between-site against within-site variance, and even
   then EZ has a single patient and can only ever be anecdote. Confirm the site
   code → institution mapping against the TCGA source-site table rather than
   inferring it; only DU = Duke is asserted here.
7. ~~Failure-mode review~~ — **done 2026-07-22**, see above and
   [`docs/failure-modes.md`](docs/failure-modes.md). It is a detection problem,
   not a segmentation one, and empty slices are not the issue.
8. ~~Threshold sweep~~ — **done 2026-07-22, and the answer is no.** Split out of
   item 7 so the main report stayed at the deployed threshold, then run as its
   own ungated table (`--threshold-sweep`). Lowering the threshold from 0.5 to
   0.05 recovers **one** of the 65 complete misses; pooled Dice peaks at 0.7921
   at threshold 0.30, a gain of 0.0015 that is far inside the run's noise. Keep
   `MASK_THRESHOLD = 0.5`. The prediction that a lower threshold would cash in
   the unspent FP budget was wrong, which is itself the finding: on a missed
   slice the model outputs nothing, not something-below-0.5, so the failure is
   not at the decision boundary and cannot be fixed there.
9. **Cosmetic, deferred 2026-07-21:** Starlette warns that `httpx` with
   `TestClient` is deprecated in favour of `httpx2`. The suite passes; this is a
   warning, not a failure. Noted so it is not rediscovered as a surprise when it
   eventually becomes an error.

## Reproducing

```bash
PYTHONPATH=src python -m unet_seg.train \
  --epochs 30 --batch-size 16 --lr 1e-3 --base-width 32 \
  --pos-weight 4.0 --tumour-fraction 0.5 --val-fraction 0.2 --seed 0 \
  --save-to models/unet_full.pt --history models/history_pw4.csv
```

~5 min/epoch on M-series MPS (7.76M params, base_width=32); ~2.5h for 30 epochs.
`--no-balance` disables the sampler for an A/B against the natural distribution.

## Full curve

| Epoch | Train | Val loss | Val Dice | Val IoU |
|---|---|---|---|---|
| 1 | 0.6224 | 0.5502 | 0.2370 | 0.1344 |
| 2 | 0.4594 | 0.5500 | 0.1842 | 0.1015 |
| 3 | 0.4076 | 0.4449 | 0.5775 | 0.4060 |
| 4 | 0.3811 | 0.4502 | 0.4300 | 0.2739 |
| 5 | 0.3531 | 0.4233 | 0.5660 | 0.3947 |
| 6 | 0.3080 | 0.3663 | 0.2988 | 0.1756 |
| 7 | 0.2220 | 0.2694 | 0.5468 | 0.3763 |
| 8 | 0.1927 | 0.2191 | 0.6566 | 0.4887 |
| 9 | 0.1771 | 0.2120 | 0.5914 | 0.4198 |
| 10 | 0.1679 | 0.2428 | 0.4126 | 0.2599 |
| 11 | 0.1717 | 0.2070 | 0.6432 | 0.4740 |
| 12 | 0.1668 | 0.1678 | 0.6680 | 0.5015 |
| 13 | 0.1421 | 0.2470 | 0.4487 | 0.2893 |
| 14 | 0.1383 | 0.4775 | **0.0102** | 0.0051 |
| 15 | 0.1514 | 0.2144 | 0.4789 | 0.3148 |
| 16 | 0.1226 | 0.1840 | 0.5855 | 0.4139 |
| 17 | 0.1349 | 0.1587 | 0.7303 | 0.5751 |
| 18 | 0.1223 | 0.1704 | 0.6830 | 0.5186 |
| 19 | 0.1080 | 0.1413 | 0.7299 | 0.5746 |
| 20 | 0.1112 | 0.1819 | 0.6793 | 0.5144 |
| 21 | 0.1124 | 0.1566 | 0.7141 | 0.5554 |
| 22 | 0.1263 | 0.1612 | 0.7033 | 0.5423 |
| 23 | 0.1147 | 0.1471 | 0.7562 | 0.6079 |
| 24 | 0.0996 | 0.1387 | 0.6963 | 0.5341 |
| 25 | 0.0944 | 0.1420 | 0.6778 | 0.5126 |
| 26 | 0.1073 | 0.1379 | 0.7147 | 0.5561 |
| 27 | 0.1037 | 0.1765 | 0.5520 | 0.3812 |
| 28 | 0.1253 | 0.1326 | 0.7747 | 0.6322 |
| 29 | 0.0969 | 0.1625 | 0.7544 | 0.6057 |
| 30 | 0.0970 | 0.1397 | **0.7906** | **0.6537** |
