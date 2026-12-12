# Guideline for Partho (updated 12 Dec, 07:30 BDT)

*This replaces the 10k timing job. Today's job matters more: it proves that our selected submission runs in **one** 12 h offline session, as the rules require. It uses about 11.3 of your 30 GPU hours. Please start it **as soon as you read this**. It must start by **11:30 BDT** to finish before the 23:59 deadline.*

## Job: full run of `onneshon-offline-v4` (the complete frozen pipeline on all 3,947 test questions)
**Link:** https://www.kaggle.com/code/muhtasimsyed001/onneshon-offline-v4

**What it does:**
- Runs the whole model in one session with the internet off, the same way the organizers will check it:
  - Gemma-4-31B pass 1 (first adapter, reversed options)
  - Gemma pass 2 (E2 adapter)
  - Qwen3.5-9B (merged adapter)
  - text prior, then the frozen blend
- Writes `submission.csv`. Apon compares it with our selected submission (public 0.880445). If they match, the team submits it.

## Start it
1. Open the link. The title must be **Onneshon Offline v4**, not "...Test" and not "v5". The first code cell must show `SMOKE_TEST = False`.
2. Check Kaggle → Settings → Quotas: you need **at least 12 h** of GPU left.
3. **Copy & Edit**. On the right, check **GPU T4 x2** and **Internet Off**. These inputs must already be attached:
   - `onneshon-package-1`, `onneshon-package-2`, `onneshon-package-3`
   - the Gemma 4 model
   - the competition data

   **Change nothing in the code.**
4. **Save Version → Save & Run All (Commit)**.
5. **Straight away**, share your copy with `muhtasimsyed001` ("Can view"), so Apon can watch the log while it runs. You can close the tab: it runs on Kaggle's side for about 11.3 h.
6. **Do not submit anything.** Apon compares the result and submits it with the team's OK.

**If you already started the 10k timing notebook this morning:** leave it running. Kaggle allows two GPU sessions at once, and both fit in your 30 h. Start this one as well.

## What a good run looks like (the log)
- Near the start: `loaded gemma ...`, then `gemma_1 100/3947 ...` lines every few minutes
- Later: `gemma_2 ...`, then `qwen_id ...`
- At the end:
  - `COMPLETE BLEND`
  - `complete pipeline: 11.xx h in one session (limit 12 h)`
  - `wrote submission.csv`

If the log shows an error, or the run stops before the end, send Apon a screenshot of the last lines at once.
