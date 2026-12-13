# Model card: অন্বেষণ (Onneshon) Bangla VQA ensemble

**Team:** Extra Polation · **Competition:** RUET CSE Fest 2K27 AI Datathon (Bangla visual question answering, 5 options)
**Selected qualifier submission:** Kaggle ref 59635463, public 0.8804 (notebook `onneshon-blend` v6, reproduced offline by `onneshon-offline-v4`)

## 1. What the system does
- **Input:** one image and one Bangla question with five Bangla options.
- **Output:** the letter (A–E) of the chosen option.
- **No generation.** Each model is shown the prompt below, and we read the log-probabilities of the five letter tokens at the answer position. The letter with the highest blended score wins.
- **No external data, APIs or hand labels.** All training data is the competition `train.jsonl`.

## 2. Components (all frozen; SHA-256 values in `manifest_part1-3.json` and `blend_v4.json`)

| Component | Base model (licence) | Adaptation | Precision | Image tokens | SHA-256 (adapter, first 8) |
|---|---|---|---|---|---|
| Gemma "first" adapter | Gemma-4-31B-it (Apache-2.0) | LoRA r 16, α 32, dropout 0.05, all attention + MLP projections of the language model (vision tower frozen), 1 epoch, LR 1e-4, AdamW, linear warm-up/decay, 8 questions per step, seed 42 | 4-bit NF4 (double quant), fp16 compute | 280 in training, 560 at inference | 566a5ace |
| Gemma "E2" adapter | same | second epoch warm-started from "first", LR 5e-5, seed 2, 560 image tokens | same | 560 | 04169e02 |
| Qwen "merged3" adapter | Qwen3.5-9B (Apache-2.0) | exact merge of three LoRA runs: Partho run 1 (r 16, seed 42, LR 1e-4), Partho run 2 (LR 2e-4), Apon s11 (r 32, seed 11, LR 1e-4); 1 epoch each | fp16 | native (images up to 1280 px) | ed9f2541 |
| Text prior | none | char TF-IDF of options and of question+option → logistic regression, fitted on training rows only | CPU | – | in `text_prior.joblib` |

- **Holdout (P300).** Training rows sorted by id, shuffled with `random.Random(42)`; the first 300 are held out. No adapter was trained on them, and every weight and choice was made on them.
- **Option-order views.** "id" means options in the given order. "rev" means options reversed, with the letters mapped back. Two orders of one model reduce letter-position bias.

## 3. Prompt and label mapping (identical in training and inference; `tools/v4/worker.py`)
```
You are an expert on Bangladesh: its culture, history, places, food, festivals, people, politics and the
Bangla language. Look at the image carefully. If the question is about written text, read the Bangla text
in the image exactly.

প্রশ্ন: {question_bn}

বিকল্পসমূহ:
A. {option 1}
B. {option 2}
C. {option 3}
D. {option 4}
E. {option 5}

Answer with only the letter (A, B, C, D or E) of the correct option.
```
- **Label mapping:** option index 0–4 ↔ letters `A B C D E` ↔ the `answer` column. For the "rev" view the options are shown as 5,4,3,2,1 and the letter scores are put back in the original order before blending.
- **Letter scoring:** for each letter we take the log-probability of the single-token ids of "A" and " A" (the larger), then apply a log-softmax over the five letters.

## 4. Blend (variant V1, chosen by rule C5 in `onneshon-blend`)

  G = log-softmax( mean of the Gemma views' log-probs ),  Q = Qwen merged3 log-probs,  PR = text prior log-probs
  score = log-softmax( 0.530·G + 0.358·Q + 0.196·PR )

- **Gemma views:** "first" reversed + "E2" in order, both at 560 tokens.
- **Weights:** fitted by minimising log-loss on P300, checked with repeated 5×5 CV.
- **Fall-backs:** if a pass did not finish for a question, the missing family is replaced by the other one (for example G for Q), so every question always gets an answer.

| Measure (P300) | Accuracy | Log-loss |
|---|---|---|
| In-sample CV of the chosen blend | 0.8973 | 0.3547 |
| **Selection-aware** (nested CV, the whole choice redone inside each outer fold) | **0.8883 ± 0.0069** | 0.3645 |
| Public leaderboard (~50% of test) | 0.8804 | – |

## 5. Hidden-test route (`hidden_route.json`, used by `onneshon-offline-v5`/`v6` when n > 5,000)
- **The constraint:** at 10,000 questions the qualifier blend does not fit 12 h (one Gemma pass at 560 tokens alone takes about 11.4 h).
- **Route chosen by a rule fixed before the run:** the fastest route within 1 SE of the best log-loss.
  1. **Qwen merged3** answers all questions.
  2. **Gemma "first" at 280 tokens, options reversed,** answers the least-sure questions, least sure first, until 62% are covered or its deadline is reached.
  3. Blend with V1 weights (0.627 / 0.504 / 0.286), refitted for this route.
- **Planned time:** 10.8 h for 10,000 questions, using cautious speeds (Gemma at 280 tokens 3.0 s, Qwen 1.95 s per question). Hard stop at 11.6 h.
- **Cross-validation:** accuracy 0.8633, selection-aware 0.8592 ± 0.018. This does not differ significantly from simply running the v4 notebook at 10k (0.8625). The gain is a safe time margin and full coverage.

## 6. Limits
- **P300 is small:** 1 SE ≈ 0.7 pt of accuracy. Differences under about 1.5 pt between settings are not reliable.
- **Weakest question types** (out-of-fold, P300): places 80% (10 questions), "other" 85%, text in image 88%.
- **Cultural knowledge** comes from the base models. Questions about local places and people remain the main source of errors.
- **Intended use:** the competition only. The models can be confidently wrong, so do not use them for decisions about people.
