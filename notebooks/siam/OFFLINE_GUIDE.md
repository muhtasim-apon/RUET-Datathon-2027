# Siam: full offline run (`06-offline-inference.ipynb`)

> **Wait: don't run this now (8 Dec).** We are building a better and faster blend. This run would use about 10 of your GPU hours on the old one. Run `07-gemma-560-test` first, when Apon says so. This guide will be updated for the final version.

**What it does:** answers all 3,947 test questions with our four trained models in **one session with the internet off**. This is our proof for the organizers that the whole solution follows the rules (offline, under 12 hours on 2x T4). It trains nothing.

**Cost:** about 10 GPU hours. Check first that you have **at least 11 hours** left (Kaggle → your profile picture → Settings → Quotas).

## Before you start
Apon shares these three notebooks with `siam180` (they stay Private):

| Notebook | Use |
|---|---|
| https://www.kaggle.com/code/muhtasimsyed001/onneshon-offline-inference | the one you run |
| https://www.kaggle.com/code/muhtasimsyed001/onneshon-package-1 | input only: Qwen model, first half |
| https://www.kaggle.com/code/muhtasimsyed001/onneshon-package-2 | input only: Qwen model second half, our adapters, Python packages, blend weights |

Open the two package links once. If a page doesn't load, you don't have access yet: ask Apon.

## Step 1: open the notebook
**Way A (easiest):** open `onneshon-offline-inference` → **Copy & Edit**. The inputs and settings come with it.

**Way B:** Create → Notebook → **File → Import Notebook** → upload `06-offline-inference.ipynb` from this folder. Then **Add Input**:
1. **Competitions** → `অন্বেষণ | RUET CSE Fest 2k27 Datathon`
2. **Models** → `Gemma 4` (Google) → Transformers → `gemma-4-31b-it` → version 1
3. **Notebooks** → `onneshon-package-1`
4. **Notebooks** → `onneshon-package-2`

## Step 2: check three things
- **Accelerator:** `GPU T4 x2`
- **Internet:** `Off` (important: this is what the run proves)
- First code cell: **`SMOKE_TEST = False`**. If it says `True`, change it to `False`. Change nothing else.

## Step 3: start it
**Save Version** → **Save & Run All (Commit)** → Save. Then stop the editor session (power icon) so it doesn't use quota. Your PC can be off.

## What you will see in the log
| Time from start | Log |
|---|---|
| ~1 min | `setup done at ...` |
| ~8 min | `loaded gemma + ['gemma4_31b_lora']` |
| until ~3.2 h | `gemma4_31b_lora N/3947 ... min left` |
| ~3.2 h to ~9.8 h | the three Qwen runs, about 2.2 h each |
| end | `wrote submission.csv`, `FULL BLEND: all four model runs used`, `complete pipeline: ... h in one session` |

## Step 4: when it finishes
1. **Share** the notebook with `muhtasimsyed001` and send Apon the link.
2. **Don't submit yet.** The answers should be almost the same as our 0.8607 submission, so Apon compares them first.

## If something goes wrong
- `Missing input: ...`: the message names what to add under **Add Input**. If it's a package, ask Apon for access.
- `NOT THE FULL BLEND`: the run was slower than expected and skipped a model. Send Apon the link.
- Error or Failed: send Apon the link. Don't restart it, because each full run costs about 10 hours.
- Queued for a long time: normal, and it uses no quota.

Don't run other GPU notebooks at the same time, and don't share any of these links outside the team.
