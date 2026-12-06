---
name: datathon-problem-analysis
description: Analyse the RUET Bangla VQA problem and model errors — question taxonomy, per-type accuracy, text-only answerability, position bias, leaderboard gap. Use when asked to "analyse the problem", "why is the score low", "what to try next", or after any run that saved holdout probabilities.
---

# Problem and error analysis

Run locally on CPU (EDA is allowed locally; training is not). Data is in `data/` (`train.jsonl`, `test.jsonl`, `sample_submission.csv`, `images/`).

## 1. Problem facts (re-verify if the data changes)
- 2,976 train rows and 3,947 test rows. Fields: `id`, `image`, `question_bn`, `options_bn` (5 options), `answer` (A–E, train only).
- Answer letters are roughly balanced (A 642, B 618, C 600, D 604, E 512), so E is slightly rare. Shuffling the options removes this bias.
- The hidden final test has up to 10k samples and must run on 2×T4 offline in under 12 h.

## 2. Standard checks (from `probs.npz` holdout + `split.csv`)
1. **Taxonomy**: classify by Bangla interrogative (`কী/কোন/কত/কোথায়/কে/কখন/কেন/কীভাবে`). Reuse `QTYPES` and `qtype()` from `notebooks/onneshon_bangla_vqa/onneshon_bangla_vqa.py`.
2. **Accuracy by question type, by image format (jpg/webp/bmp) and by image size**, for every member and for the blend.
3. **Text-only answerability**: the accuracy of the TF-IDF+LR prior (`text_prior`). Questions it gets right need little vision; questions it gets wrong need vision or knowledge.
4. **Position bias**: the predicted-letter histogram compared with the true one; accuracy of view 0 against the TTA mean.
5. **Calibration**: log-loss and a reliability plot. Fit a temperature before blending.
6. **Member agreement**: the pairwise disagreement rate and oracle accuracy (any member right). High oracle with low blend accuracy means the weighting can still improve.
7. **Leaderboard gap**: our public score compared with the top. Check `kaggle competitions leaderboard -c ruet-cse-fest-2-k-27-datathon --show`.

## 3. Turn findings into actions
| Finding | Next action |
|---|---|
| Errors on cultural or knowledge questions | Larger knowledge VLM (Qwen3.5-27B, Gemma-4-26B-A4B / 31B) |
| Errors on text-in-image (OCR) | Higher `max_side` (672–896) for that member |
| Strong position bias | More permutation augmentation and 5-view TTA |
| Members disagree a lot, oracle ≫ blend | Fit blend weights / stacker (`ensemble-weighting` skill) |
| Holdout accuracy ≫ public score | Overfitting the holdout: simplify the blend, use CV weights |

Report: a short table plus 3 prioritised next steps. Never inspect or label test answers by hand.
