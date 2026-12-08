> **Old guide (run A is no longer needed).** Your current task is in `TRAINING_GUIDE.md`.

# Taeen: Gemma-4-31B run (`04-gemma31b-zeroshot.ipynb`)

## Why we need this
- Our best public score is **0.7730**. The top-20 cutoff is 0.820 (7 Dec).
- Adding Gemma-31B's answers to our three 9B runs scored about **85%** on our 300 held-out questions (the submitted blend: 77.7%).
- Apon's account is waiting in Kaggle's GPU queue with this same run. Yours is a **second place in the queue**: we keep whichever starts first and cancel the other.

## Before you start (2 minutes)
1. Open the competition's **Team** page. Your name must be in our team. If it isn't, stop and tell Apon.
2. Kaggle **Settings**: your phone number must be verified (needed for GPU and internet).
3. Kaggle **Settings → Quotas**: you need at least **4 GPU hours** left. Send Apon the number.

**Ask Apon which run to do:**
- **Run A (normal):** this notebook, about 3 h.
- **Run B (only if Siam can't start today):** Siam's training notebook, `notebooks/siam/03-gemma31b-lora.ipynb`, about 9.5 h. Follow `notebooks/siam/GUIDE.md` and have at least 10 GPU hours left.

## Run A, step 1: create the notebook (about 5 minutes)
1. kaggle.com → **Create → Notebook**.
2. **File → Import Notebook** → upload `04-gemma31b-zeroshot.ipynb` (this folder).
3. Right-hand panel → **Session options**:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On` (only installs pip packages)
4. Right-hand panel → **Add Input**:
   - **Competitions** → `অন্বেষণ | RUET CSE Fest 2k27 Datathon`
   - **Models** → search `gemma 4` → **Gemma 4 (Google)** → framework **Transformers** → variation **gemma-4-31b-it** → version **1** → Add
5. Title it `04 Gemma31B zero-shot`.

Change nothing in the code.

## Step 2: start it
- **Save Version** → **Save & Run All (Commit)** → Save.
- If the editor started its own GPU session, stop it (power button), so it doesn't use your quota.
- Close the editor. The run continues on Kaggle's servers, and your PC can be off.

## Step 3: share it with Apon
- Notebook page → **Share** → add **`muhtasimsyed001`** as Viewer → send Apon the link.
- Share with our team only. The rules forbid sharing with other teams.

## What happens next
| Time from start | What happens |
|---|---|
| 0–10 min | Installs packages and loads Gemma-31B |
| ~10–20 min | Answers the 300 held-out questions |
| then ~2.5 h | Answers the 3,947 test questions (progress line every 10 min) |
| end | Writes `member_gemma4_31b/probs.npz` and `submission.csv` |

Near the top, the log should show `gemma4_31b kaggle mount: /kaggle/input/...`. If it says `NOT ATTACHED`, the model input is missing: stop the run, add the model (step 1.4) and start again.

## Tell Apon when your run starts
When the status changes from **Queued** to **Running**, message Apon straight away. If Apon's run started first, cancel yours: left sidebar → **View Active Events** → **⋯** → **Stop Session**.

## Please don't
- Submit its `submission.csv`. Apon blends it first, and we only have a few submissions each day.
- Start other GPU notebooks while this one is queued or running.
- Use any account that isn't registered in our team.

## If something goes wrong
- **Error or Failed:** send Apon the link.
- **Queued for hours:** normal. Queued time uses no quota. Don't restart it, because you could lose your place.
