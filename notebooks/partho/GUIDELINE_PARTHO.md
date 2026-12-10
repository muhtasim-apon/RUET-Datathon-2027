# Guideline for Partho (updated 10 Dec, evening)

*This replaces the earlier version. One short job, about 0.5–0.7 GPU hours.*

## Job: `onneshon-offline-v4-test`, start as soon as Apon says it is shared
**Link:** https://www.kaggle.com/code/muhtasimsyed001/onneshon-offline-v4-test

**Heading of the first cell must be:** "Offline inference v4"; the first code cell must say `SMOKE_TEST = True`.

**What it does:** a 40-question rehearsal of our complete final pipeline with the internet **off**:
- Gemma-4-31B, first adapter, options reversed
- Gemma-4-31B, E2 adapter
- merged Qwen3.5-9B
- text prior and the frozen blend weights

It writes no submission. If it works, the full run (all 3,947 questions in one session) starts on 12 Dec at 06:00, when everyone's GPU hours reset.

## Start it
1. Open the link → check the heading and `SMOKE_TEST = True`. If anything differs, stop.
2. **Copy & Edit**. Check on the right: **GPU T4 x2**, **Internet Off**; the inputs are already attached (`onneshon-package-1`, `-2`, `-3`, Gemma 4 model, competition data).
3. Change nothing in the code.
4. **Save Version → Save & Run All (Commit) → Save**, then stop the editor session (power icon).
5. Open your copy → **Share** → add `muhtasimsyed001` → **Can view** → **Save**. Send Apon the link.

**In the log, near the end:**
- `Gemma: 40 questions in pass 1, 40 also in pass 2 | Qwen answered 40 of 40 planned questions`
- `SMOKE TEST finished at ... h`

## When it ends
| Last line | What to do |
|---|---|
| `SMOKE TEST finished at ... h: 40 questions` | Tell Apon. **Don't save a new version** |
| An error, or the run shows as failed | Send Apon the last 30 lines of the log. Don't restart it |

## Please don't
- Run any other GPU notebook at the same time.
- Save a new version of any notebook that already finished (`02-lora-fine-tuning`, `02-v2-...`, `onneshon-qwen-merged-test`, `notebook3648dde833`). We need their results.
- Submit anything, or share links outside our team.
