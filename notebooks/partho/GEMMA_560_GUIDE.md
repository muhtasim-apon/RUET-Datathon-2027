# Partho: `07-gemma-560-test` (no training, about 3.7 GPU hours)

**What it does:** our fine-tuned Gemma-4-31B answers the 3,947 test questions again, but sees the photos at full size. This is the fastest step to our next submission.

1. Open https://www.kaggle.com/code/muhtasimsyed001/onneshon-gemma-560-test → **Copy & Edit**. If an input is missing, ask Apon for access to https://www.kaggle.com/code/muhtasimsyed001/onneshon-package-2
2. Check: **Accelerator** `GPU T4 x2`, **Internet** `Off`.
3. First code cell: set `HOURS_LEFT` to your exact GPU hours left (Kaggle → Settings → Quotas). The run stops 15 minutes earlier and saves.
4. **Save Version** → **Save & Run All (Commit)** → Save. Then stop the editor session (power icon), or it uses up your quota too.
5. **Share** your copy with `muhtasimsyed001` and send Apon the link.

| When | Log |
|---|---|
| ~10 min | `loaded gemma + ['gemma4_31b_lora'] ...` |
| then | `gemma4_31b_lora_t560_test_id N/3947 ... (~N min left)` |
| end | `FINISHED`, or `STOPPED IN TIME` (also fine: the scores are saved) |

There is nothing to submit: Apon blends the result. Don't save a new version afterwards, and share only inside our team.
