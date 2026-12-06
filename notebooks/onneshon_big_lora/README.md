# Gemma-4-31B LoRA: run steps for Siam's account

Why: the bake-off (P300 holdout) measured Gemma-4-31B-it at 78.7% zero-shot, against 70.0% for Qwen3.5-27B and 68.3% for Qwen3.5-9B. The 9B gained +9 points from LoRA.

## Setup (once)
1. Kaggle → Create → Notebook → File → **Import Notebook** → upload `onneshon_big_lora.ipynb`.
2. Right panel:
   - **Accelerator:** GPU T4 x2
   - **Internet:** On (pip only)
   - **Persistence:** Files only
3. **Add Input:**
   - Competitions → `ruet-cse-fest-2-k-27-datathon`
   - Models → **Gemma 4 → Transformers → gemma-4-31b-it → version 1**
4. **Share** the notebook with `muhtasimsyed001` (Share → add collaborator, Viewer) so the ensemble can read its output. This is team-internal only; never share outside the team.

## Session A (main run)
- In the CONFIG cell set `SMOKE_TEST = False`. Leave everything else as-is unless Apon says otherwise after the smoke test.
- Click **Save Version → Save & Run All (Commit)**.
- It trains for up to 10.8 h, then either:
  - finishes training, scores val and test, and writes `probs_gemma4_31b_lora.npz` + `submission.csv`; or
  - prints `TIME GUARD: stopped ...` → go to session B.

## Session B (only if session A printed TIME GUARD or "No time for a full test pass")
1. Open the notebook in edit mode → **Add Input** → *Your Work / Notebook output* → this notebook's **previous version**.
2. Save Version → Save & Run All.
   - It copies the checkpoints, resumes exactly where it stopped, then scores val and test.

## Don't
- Don't change `TAG`, `SEED`, `LR`, `LORA_R`, `ACCUM` or `EPOCHS` between sessions. The checkpoint check refuses mismatched settings.
- Don't open other GPU sessions on the account while it runs (2-session limit; weekly quota).
