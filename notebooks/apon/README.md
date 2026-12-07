# Apon: notebooks and next steps

Apon's runs use the Kaggle account `muhtasimsyed001`. Only about 6–8 GPU h are left this week, so run **one notebook at a time**.

## My notebooks (code stays in its own folder because the kaggle CLI pushes from there)
| Notebook | Folder | Purpose | Status |
|---|---|---|---|
| Onneshon 9B LoRA s11 | `onneshon_9b_lora_s11/` (this folder) | Qwen3.5-9B fp16 LoRA, seed 11, r32 (Partho's recipe) | Done: val 76.33%; blended with Partho's run → public **0.7730** |
| Onneshon Model Selection | `onneshon_selection/` (this folder) | Bake-off (v6 done) / Gemma-31B zero-shot member (v8) | v6: Gemma-31B 78.7% zero-shot; v8 queued 7 Dec, 16:22 |
| Onneshon Big LoRA | `../onneshon_big_lora/` | 30-min smoke test of Siam's Gemma-31B LoRA notebook | Passed |
| Onneshon Weighted Ensemble | `../onneshon_ensemble/` | CPU blend of all runs → `submission.csv` (no GPU quota) | Run after each new run finishes |

## Order of runs
1. Gemma-31B LoRA smoke test (`onneshon-big-lora` v1). Cancel it if Siam's real run starts first.
2. Gemma-31B zero-shot member (`onneshon-model-selection`, `MODE="member"`), only if ≥3 GPU h remain. Otherwise Siam runs it after his LoRA.
3. Ensemble when new outputs arrive: Partho seed 7, Siam's Gemma-31B LoRA, Gemma-31B zero-shot.

## Team outputs the ensemble reads (must be shared with `muhtasimsyed001`)
- `parthokumarmondal/02-lora-fine-tuning` (attached)
- Partho seed 7 (link pending)
- Siam's `03 Gemma31B LoRA` (link pending)

## Submission rule
Submit a blend only if its cross-validated accuracy on the 300 held-out questions beats the best so far: **0.7773** (public 0.7730). The final pick on Kaggle is **1 submission**, chosen by 12 Dec.
