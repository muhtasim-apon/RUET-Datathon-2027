# Guideline for Taeen (updated 10 Dec, morning)

*This replaces the earlier version. One job, about 1.6 of your 2 GPU hours.*

## Job: `onneshon-e2-test-a`, start now
**Link:** https://www.kaggle.com/code/muhtasimsyed001/onneshon-e2-test-a

**Heading of the first cell must be:** "E2 adapter: test answers, **part A**"

**What it does:** our E2 Gemma adapter answers test questions **1–1,150**. Siam does questions 1,151–3,947 at the same time. On our 300 held-out questions, the blend with E2 reached 89.7% against 88.5% for our current submission.

## Start it
1. Open the link → check the heading of the first cell (see above). If it says anything else, stop.
2. **Copy & Edit**. Check on the right: **GPU T4 x2**, **Internet Off**; the inputs are already attached (`onneshon-gemma-average`, `onneshon-package-2`, Gemma 4 model, competition data).
3. First code cell: set `HOURS_LEFT` to your **exact** GPU hours left (Kaggle → Settings → Quotas). Change nothing else.
4. **Save Version → Save & Run All (Commit) → Save**, then stop the editor session (power icon).
5. Open your copy → **Share** → add `muhtasimsyed001` → **Can view** → **Save**. Send Apon the link.

**In the log after about 20 minutes:** `gemma4_31b_lora_e2_t560_test_id 100/1150 ... min left`. The number after the slash must be **1150**.

## When it ends
| Last line | What to do |
|---|---|
| `FINISHED at ... h` | Tell Apon. **Don't save a new version**, or the result gets hidden |
| `STOPPED IN TIME ... questions of part A left` | Tell Apon. Nothing is lost; someone else finishes the rest |
| An error, or the run shows as failed | Send Apon the last 30 lines of the log. Don't restart it yet |

## Please don't
- Run any other GPU notebook at the same time.
- Save a new version of any notebook that already finished (training runs, `onneshon-gemma-average-test`, `onneshon-gemma-560-test-rev`). We need their results.
- Submit anything, or share links outside our team.
