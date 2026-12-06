---
name: ensemble-weighting
description: Combine multiple model predictions (ours + teammates') into a weighted ensemble for the RUET Bangla VQA datathon. Use when asked for a "weighted model", "ensemble", "blend", "stack", or when a new member's probs.npz arrives.
---

# Ensemble weighting

## Member contract (every model, ours or a teammate's, must follow it)
- The output file is `probs.npz` with:
  - `holdout`: float array `(N_ho, V, 5)` of **log-probs in ORIGINAL option order**, where V is the number of TTA views (at least 1)
  - `test`: `(N_te, V, 5)`, same convention
  - `holdout_ids`, `test_ids`: string arrays
- The holdout **must be the shared split**: `split.csv` (stratified 15 %, seed 42, the rows marked `holdout`), as produced by `onneshon_bangla_vqa`. A member built on any other split cannot be weighted, because it would leak.
- Also save a `member.json`: model id, licence, adapter or zero-shot, `max_side`, views, holdout accuracy, s/sample, notebook ref.
- This matches what `onneshon_bangla_vqa.py` already writes (`np.savez_compressed(out + "/probs.npz", ...)`).

## Blend procedure (implemented in `notebooks/onneshon_ensemble/`)
1. Load the members and assert that `holdout_ids` match exactly (after reordering by id) and that `test_ids` match the sample submission set.
2. For each member: average the log-probs over views, re-normalise with log-softmax, and fit a temperature `T_m` on the holdout by log-loss.
3. Weights: minimise the holdout log-loss of `Σ w_m · lp_m/T_m + α · lp_text`, with w ≥ 0 and Σw = 1 (scipy SLSQP, several random starts).
4. **Report repeated 5-fold CV accuracy (5×5)**: fit on 4/5, score on 1/5. The holdout is only about 446 rows, so the in-sample number is optimistic.
5. Alternative: a logistic-regression stacker on per-option features (member log-probs, text prior, option length rank) with conditional softmax over the 5 options. Keep it only if its CV log-loss beats the weighted blend by more than one standard error.
6. Prune: greedy backward elimination. Drop a member if CV log-loss does not get worse without it. Fewer members means a faster hidden-test run.
7. Final weights are refit on the full holdout and saved to `ensemble_weights.json` (members, T, w, α, CV metrics) for the frozen inference notebook.

## Sanity checks
- The blend's CV accuracy must be at least the best single member's CV accuracy. If not, ship the best single member.
- `submission.csv` must follow the sample's order and contain all ids, with letters in A–E only.
- Record the ablation table (each member alone, with and without TTA, blend, stacker) for the paper.
