---
name: teammate-notebook-intake
description: Review and register a notebook or output shared by a teammate so it can join the ensemble. Use when a teammate shares a Kaggle notebook/link/output, or asks "can we use my model".
---

# Teammate notebook intake

## 1. Get it
- `kaggle kernels pull <teammate>/<slug> -p members/<slug>/src -m`: code plus metadata. This works only if the notebook is shared with our account (Kaggle collaborators within the team. Never share outside the team).
- `kaggle kernels output <teammate>/<slug> -p members/<slug>/out`: `probs.npz`, `member.json`, logs.
- Read all the code before using any output.

## 2. Compliance checklist (all must pass)
- [ ] Every model and dataset has a licence that allows commercial use (Apache-2.0, MIT, etc.). See the `datathon-research` gates.
- [ ] Internet is used only to install packages and download public weights. Inference can run with the internet off.
- [ ] No external AI APIs, no hand-labelled or pseudo-labelled test data from APIs, no hardcoding by ID.
- [ ] Fixed seeds. The run log was kept, and the status is COMPLETE.

## 3. Ensemble-compatibility checklist
- [ ] Uses the shared `split.csv` holdout (seed 42, 15 %). Compare `holdout_ids` with our `split.csv`.
- [ ] `probs.npz` follows the contract in `ensemble-weighting` (log-probs in original option order, shape `(N, V, 5)`).
- [ ] Trained only on the `fit` rows, not on holdout rows. Otherwise its holdout score is leaked and it **cannot be weighted**. In that case it can join only through a fixed, pre-declared weight, which is documented.
- [ ] `member.json` present: model, licence, s/sample (needed for the 12 h hidden-test budget).

## 4. Register it
Append a row to `members/registry.csv`: `member,owner,kernel_ref,model,licence,type(zs|qlora|text),views,holdout_acc,holdout_logloss,s_per_sample,status`. Then re-run the ensemble notebook with the member's output attached as a `kernel_sources` input.
