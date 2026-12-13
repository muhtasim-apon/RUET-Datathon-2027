# Submission checklist: rule → evidence

Sources: the Rulebook (PDF, §3–§8), the Kaggle competition rules, and host answers on the competition forum. The exact hand-in formats arrive in the technical brief after 15 Dec; this list is updated then.

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Training only on Kaggle notebooks | ✅ | `01_notebooks/training/*` (all Kaggle); GPU hours per account in `03_evidence/gpu_ledger.csv` |
| 2 | No external APIs / internet at inference | ✅ | `inference/*/kernel-metadata.json`: `enable_internet: false`; pinned wheels installed from package-2 with `--no-index` |
| 3 | Allowed pretrained models, licences cited | ✅ | Gemma-4-31B-it and Qwen3.5-9B, both Apache-2.0: `02_model/MODEL_CARD.md` §2, `CITATIONS.md` |
| 4 | No hand-labelling of test data, no leakage | ✅ | P300 holdout built from training ids only (`MODEL_CARD.md` §2); test questions are never read except to predict them; text prior fitted on training rows |
| 5 | Final submission chosen (Kaggle allows **1**; only the team leader can tick it) | ✅ | ref **59635463** (public 0.880445), selected 12 Dec ~20:00 BDT by the team leader (Apon). Its file is byte-identical (MD5 49f76060…) to the `submission.csv` written by `onneshon-offline-v6` v2 in one 10.15 h session (that output was also submitted from the notebook as ref 59756261). The earlier entry is kept because Kaggle breaks exact ties by the submission entered first (Foundational Rules 7b) |
| 6 | Submission code given to organizers on request | ✅ | `01_notebooks/validation/onneshon-blend` (writes the submitted CSV) + the score-producing notebooks in `01_notebooks/scoring/` |
| 7 | Qualifier answers produced by one notebook in one 12 h session on 2×T4 (host on the forum, 11 Dec: *"The inference notebook should be able to produce results by max one kaggle 12 hour session."*) | ✅ | `inference/onneshon-offline-v6` version 2 on Apon's account, 12 Dec: COMPLETE BLEND in **10.15 h**, internet off, 3,947/3,947 answers equal to ref 59635463 → submitted from the notebook as ref 59756261 (`03_evidence/onneshon-offline-v6.log`); second account (Partho, `onneshon-offline-v4` copy): 11.20 h, 43 questions with one Gemma pass, 1 answer different |
| 8 | Hidden test ≤ 10,000 samples, single notebook, single 12 h session, offline | ⏳ | `inference/onneshon-offline-v6` (v5 + hardening, same answers on clean data) with `02_model/hidden_route.json` (planned 10.8 h); timing proof `onneshon-offline-v6-10k-timing` after the 12 Dec runs |
| 8b | Hidden test must always produce an answer file | ✅ | v6: any input name/format (`INPUT_FILE`, `IMAGE_ROOT`, `OUTPUT_COLUMNS`), unreadable images → grey picture, fewer than 5 options masked, a failed model pass skipped, `submission.csv` always written; tested locally on 6 cases (clean data identical to v5; hostile file; forced crashes; 10k timing mode) |
| 9 | Frozen checkpoint + adapters + config + processor + label mapping | ✅ | weights in Kaggle outputs `onneshon-package-1/2/3`; SHA-256 in `02_model/manifest_part*.json`; label mapping + prompt in `MODEL_CARD.md` §3 |
| 10 | Unified offline inference notebook with setup, dependencies, run order, resource use | ✅ | `01_notebooks/inference/onneshon-offline-v6`; `README.md` "Reproduce the answers" |
| 11 | Kaggle notebooks for preprocessing / training / validation / inference | ✅ | `01_notebooks/NOTEBOOKS.md` (27 notebooks) |
| 12 | README | ✅ | `README.md` |
| 13 | Approach paper (template from the technical brief; now IEEE conference style) | ✅ | `05_paper/paper.pdf` + LaTeX source; names the selected submission |
| 14 | Slides ≤ 24, with citations | ✅ | `06_slides/onneshon_slides.pptx` (24 slides, the last one lists references and credits) + PDF |
| 15 | Citations in the paper, the notebooks and the slides (rulebook §7C) | ✅ | `CITATIONS.md`; paper references; "References" line in every notebook header; slide 24 |
| 16 | Final solution is a documented evolution of the qualifier | ✅ | v5/v6 = v4 unchanged for ≤ 5,000 questions (tested identical); the hidden route is chosen by nested CV in `onneshon-hidden-route`; any new member (e.g. the distilled Qwen student, `onneshon-qwen-student`) is adopted only by the fixed nested-CV rule |
| 18 | Self-trained weights only from Kaggle (host, 11 Dec: training outside Kaggle and pushing to HF is not allowed) | ✅ | every adapter was trained in a Kaggle notebook listed in `01_notebooks/training/`; base weights are the official Gemma-4-31B-it (Kaggle Models) and Qwen3.5-9B checkpoints |
| 17 | No personal documents or competition data in public material | ✅ | scripted check in `tools/make_final_package.py`; all notebooks private, shared only inside the team |

✅ done · ⏳ in progress on 12 Dec (this file is updated when the runs finish)
