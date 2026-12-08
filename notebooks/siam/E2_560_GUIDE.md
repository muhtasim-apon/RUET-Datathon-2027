# Siam: `09-gemma31b-lora-e2-560`

**What it does:** gives your own Gemma adapter a second epoch. It's your `07-gemma31b-lora-e2` idea, but with larger photos and its own seed. It only trains, for about **9–11 GPU hours**. The result is averaged with Taeen's run tomorrow.

## 1. Open it
1. Open https://www.kaggle.com/code/muhtasimsyed001/onneshon-gemma-lora-e2 → **Copy & Edit**. The inputs come with it.
2. If Kaggle says an input is missing, open https://www.kaggle.com/code/muhtasimsyed001/onneshon-package-2 once. If you can't see it, ask Apon for access.

## 2. Check three things
- **Accelerator:** `GPU T4 x2`
- **Internet:** `Off`
- First code cell: `HOURS_LEFT = 15.0`. Put in your exact GPU hours left (Kaggle → Settings → Quotas). Change nothing else.

## 3. Start it
1. **Save Version** → **Save & Run All (Commit)** → Save.
2. Stop the editor session (power icon), or it uses up your quota too. Your PC can be off.
3. **Share** your copy with `muhtasimsyed001` straight away and send Apon the link.

## 4. Check the log after about 30 minutes
| You should see | Meaning |
|---|---|
| `loaded at ... h \| image tokens 560` | model and large photos are ready |
| `warm start: ... all equal to ...` | it continues from your adapter |
| `working ahead: on` | the faster mode works. `off` is fine too, only slower |
| `step 5/335  loss ...  s/question` | should be below about 1.2. Higher means the warm start failed: tell Apon |

**Send Apon the log** if you see `OOM ... skipped` more than twice, more than 15 s/question, or any error.

## 5. At the end
- `TRAINING FINISHED`: tell Apon. **Don't save a new version** of this notebook afterwards, or the result gets hidden.
- `CONTINUE IN A NEW VERSION`: **Edit** → **Add Input** → **Your Work** → this same notebook → **Save & Run All** again. It goes on from where it stopped.

## Please don't
- Run another GPU notebook at the same time, especially not `07-gemma31b-lora-e2`, `08-ensemble-submit-v2` or `06-offline-inference`.
- Submit anything: there is no `submission.csv` here.
- Share the links outside our team.

**Keep your remaining hours:** tomorrow there is a second, shorter run for you (about 4 h).
