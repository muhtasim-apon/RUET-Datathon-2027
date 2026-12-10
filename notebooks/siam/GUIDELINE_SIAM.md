# Guideline for Siam (updated 10 Dec, morning)

*This replaces the earlier version. One job, about 3.5 of your 4 GPU hours. Your old job (`onneshon-gemma-average-test-rev`) is cancelled: don't run it.*

## Job: `onneshon-e2-test-b`, start now
**Link:** https://www.kaggle.com/code/muhtasimsyed001/onneshon-e2-test-b

**Heading of the first cell must be:** "E2 adapter: test answers, **part B**"

**What it does:** our E2 Gemma adapter (the second epoch you trained) answers test questions **1,151–3,947**. Taeen does questions 1–1,150 at the same time. On our 300 held-out questions, the blend with E2 reached 89.7% against 88.5% for our current submission.

## Start it
1. Open the link → check the heading of the first cell (see above). If it says anything else, stop.
2. **Copy & Edit**. Check on the right: **GPU T4 x2**, **Internet Off**; the inputs are already attached (`onneshon-gemma-average`, `onneshon-package-2`, Gemma 4 model, competition data).
3. First code cell: set `HOURS_LEFT` to your **exact** GPU hours left (Kaggle → Settings → Quotas). Change nothing else.
4. **Save Version → Save & Run All (Commit) → Save**, then stop the editor session (power icon).
5. Open your copy → **Share** → add `muhtasimsyed001` → **Can view** → **Save**. Send Apon the link.

**In the log after about 20 minutes:** `gemma4_31b_lora_e2_t560_test_id 100/2797 ... min left`. The number after the slash must be **2797**.

## When it ends
| Last line | What to do |
|---|---|
| `FINISHED at ... h` | Tell Apon. **Don't save a new version**, or the result gets hidden |
| `STOPPED IN TIME ... questions of part B left` | Tell Apon. Nothing is lost; someone else finishes the rest |
| An error, or the run shows as failed | Send Apon the last 30 lines of the log. Don't restart it yet |

## Please don't
- Run any other GPU notebook at the same time.
- Save a new version of any notebook that already finished (your training runs, `03-gemma31b-lora`, `notebookf774b47342`). We need their results.
- Submit anything, or share links outside our team.
