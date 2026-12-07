# Siam: Gemma-4-31B LoRA run (`03-gemma31b-lora.ipynb`)

> **DONE** (8 Dec, 06:17 BDT). Nothing more to do here. Your next task is in `OFFLINE_GUIDE.md`.

## Why this run matters
- Our best public score is **0.7730** (two Qwen3.5-9B LoRA runs blended). The top-20 cutoff is 0.820 (7 Dec) and #1 is 0.874.
- Our bake-off on the team's 300 held-out questions measured **Gemma-4-31B at 78.7% with no training**. That is already better than our fine-tuned 9B.
- The same LoRA recipe added +9 points to the 9B. This run fine-tunes Gemma-31B, and it is the team's main chance at 0.84+.
- It needs about 9.5 GPU hours (measured in a test run on 7 Dec: 8.1 s per training question, no memory errors). Check that you have at least 10 h left before starting.

## Step 1: create the notebook (about 5 minutes)
1. Go to kaggle.com → **Create → Notebook**.
2. Menu **File → Import Notebook** → upload `03-gemma31b-lora.ipynb` (this folder).
3. Right-hand panel → **Session options**:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On` (only installs pip packages)
   - **Persistence:** `Files only`
4. Right-hand panel → **Add Input**:
   - **Competitions** → `অন্বেষণ | RUET CSE Fest 2k27 Datathon`
   - **Models** → search `gemma 4` → **Gemma 4 (Google)** → framework **Transformers** → variation **gemma-4-31b-it** → version **1** → Add
5. Title it `03 Gemma31B LoRA` (any name is fine).

`SMOKE_TEST` is already `False` in this file. Change nothing else.

## Step 2: start the run
- Click **Save Version** → **Save & Run All (Commit)** → Save.
- Close the editor. The run continues on Kaggle's servers, and your PC can be off.

## Step 3: share it with Apon (needed for the team ensemble)
- On the notebook page → **Share** → add collaborator **`muhtasimsyed001`** (Viewer).
- Send Apon the notebook link.
- Share with our team only. Rules forbid sharing with other teams.

## What happens next (about 9.5 h)
| Time from start | What happens |
|---|---|
| 0–10 min | Installs packages and loads Gemma-31B in 4-bit |
| ~10 min – ~6.2 h | Trains on 2,676 questions; prints `step N/335 … s/question … h left` every 5 steps |
| then ~25 min | Scores the 300 held-out questions; prints `fine-tuned XX.XX%` |
| then ~2.7 h per pass | Test predictions (1 or 2 option orders, whatever fits before 11.5 h) |
| end | Writes `probs_gemma4_31b_lora.npz`, `submission.csv` and the LoRA adapter |

The notebook stops itself safely before Kaggle's 12 h limit.

## Step 4 (only if needed): second session
Do this only if the log ends with **`TIME GUARD: stopped …`** or **`No time for a full test pass …`**:
1. Open the notebook → **Edit**.
2. **Add Input** → **Your Work** → **Notebooks** → select **this same notebook** (its latest version's output).
3. **Save Version → Save & Run All**.

It copies the saved checkpoint, continues exactly where it stopped, then scores the test set. Training does not restart.

## Please don't
- Change `TAG`, `SEED`, `LR`, `LORA_R`, `ACCUM`, `EPOCHS` or `MAX_SIDE`. The resume step refuses mismatched settings.
- Start other GPU notebooks on your account while this runs (2-session limit, weekly quota).
- Submit its `submission.csv` yourself. Apon blends it with the other runs first, because we only have a few submissions each day.

## If something goes wrong
- **The run shows "Error" or "Failed":** send Apon the link. Apon will check the log and send a fixed notebook.
- **Many `OOM` or `non-finite loss` lines appear in the log:** send Apon the link. A few are harmless; many mean we change a setting.
- **Queued for a long time:** normal at busy hours, and queued time uses no quota. Just wait.
