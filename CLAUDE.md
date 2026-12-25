# CLAUDE.md

2D U-Net for FLAIR abnormality segmentation on the LGG brain-MRI dataset, plus a
containerised FastAPI endpoint. Solo portfolio repo — the numbers are the product,
so *how a number was obtained* matters more than the number.

## Workflow

- **The maintainer and the agent commit directly to `main`** — no branches, no PRs.
- **Commit messages:** `type: summary` subject (`feat:`, `docs:`, `test:`, `build:`,
  `refactor:`, `chore:`), lowercase, stating the finding rather than the diff
  ("the weakness is detection, not delineation" over "update docs"). The body is prose
  explaining *why*, including what was measured and what stays unverified. **No trailers
  by standing rule** — neither a co-author nor a session link is added automatically.
  Both are per-commit decisions.
- Run things through the venv with the src path: `PYTHONPATH=src .venv/bin/python -m …`,
  tests with `.venv/bin/python -m pytest -q`.
- For code, docs, and plans: state success criteria before drafting; self-critique against them before delivering.
  
## Versioning and the v1 gate

- **v1's committed metrics must stay reproducible from seed 0, forever, and adding a
  model version must never break that gate** — reproducibility is what makes this repo's
  history verifiable. The target numbers live in `failure_analysis.PROFILES["v1"]` and
  are pinned by `test_v1_profile_targets_are_pinned`; that test is the enforcement, not
  this file. Check a v1 claim with
  `PYTHONPATH=src .venv/bin/python -m unet_seg.failure_analysis --reuse-records`.
- `patient_level_split` is **frozen byte-for-byte**. It was deliberately not generalised
  into `stratified_patient_split` — sharing code would put the gate at the mercy of every
  future refactor. Two tests defend it (`test_two_way_split_output_is_pinned`,
  `test_two_way_split_still_reproduces_the_v0_1_val_patients`).
- **New versions get their own `AnalysisProfile`** in `failure_analysis.PROFILES` —
  checkpoint, gate targets, split, records and figure paths bundled per version, so a new
  run cannot shift v1's targets or overwrite its committed artefacts. v1 stays the
  default `--variant`, and every new training option defaults off so the bare command
  still reproduces v1.
- **Checkpoints are `unet_vN.pt`, published as release `weights-vN`.** The README, the
  service default (`service/config.py` `DEFAULT_MODEL_PATH` *and* `Dockerfile`'s
  `UNET_MODEL_PATH`), and the release must all name the same checkpoint — a bump that
  updates only some of them is a bug.
- **Old weights stay available and are never deprecated**, so past records still
  reproduce. Creating or publishing a release is outward-facing: don't, unless asked.

## Split provenance

The discipline that cost the real debugging.

- **The held-out test set is scored exactly once and is never a tuning surface.** Scoring
  lives in its own entry point (`heldout_eval.py`), not a flag on `train`, and
  `build_loaders` never constructs a test loader — it carries the ids and nothing else.
  Training cannot score a split it has no loader for, so the discipline is structural
  rather than remembered. A second scoring is irreversible: raise it before running it.
- **Every reported figure states which split it came from and which kind of number it
  is** — a selection statistic or a clean generalisation estimate. Validation Dice is
  best-of-N over epochs and optimistic by construction; only the held-out test figure
  estimates generalisation. It follows that **no claim may be made that one version beats
  another unless both have comparable test numbers** — they usually don't, and v0.1 has
  none at all. Where versions can't be ranked, say so plainly in the README rather than
  in a footnote, and give the split-independent reason the shipped version ships.
- **A patient's slices never cross a split boundary.** Adjacent slices in a scan are
  near-duplicates; a slice-level split leaks and inflates the metric. For the same reason
  confidence intervals bootstrap over **patients**, not slices — resampling slices
  fabricates precision.

## Public-repo hygiene

- `data/` and `models/` are gitignored and **never committed** — patient scans and
  checkpoints stay off GitHub and are fetched from a release. Run-record CSVs and logs
  may be force-added past the ignore; weights never are.
- Never commit `kaggle.json` or any credential.

## How to work here

- **Think before coding.** State assumptions, surface tradeoffs, ask when the task is
  genuinely underspecified — don't paper over ambiguity with a guess. Irreversible
  measurement decisions get raised, not made.
- **Simplicity first.** Minimum code for the task; no speculative abstraction. If a
  senior engineer would call it overcomplicated, it is.
- **Surgical changes.** Touch only what the task requires. Don't refactor or "improve"
  adjacent code, don't rename in passing, match the surrounding style — and leave the v1
  path alone unless the task is explicitly about it.
- **Goal-driven.** Turn the task into verifiable success criteria up front, then prove
  you met them — a run, a test, a gate that passed, not an assertion that it should.
- **Model choice.** Opus for anything touching splits, metrics, version gates, or README
  claims — the judgement here is whether a number may be *stated*, not whether code runs.
  Sonnet is fine for service code, packaging, and tests that don't assert on a gate
  target. If work surfaces a decision mid-task, stop and raise it rather than deciding it
  on whichever model is loaded.

## Reference

- **README figures come from a patient in the shipped model's validation split**, never
  from its training data. Re-check the example patient's split membership on every
  version bump: the v0.1 example patient landed in v0.2's training set and the figure had
  to be regenerated.
  *2026-12-25: the README no longer publishes a figure. This rule now covers the
  example slice whose numbers it quotes. Figures made by `--figures` are never
  committed.*
