# Siam: run the final blend on Kaggle and submit it

> **Already submitted** on 8 Dec, 06:54 BDT, from Apon's run of the same notebook: public 0.8607. Do not submit it again (same answers, same score).

Notebook: `05-ensemble-submit.ipynb`. CPU only, about 2 minutes, no GPU hours. It blends your trained Gemma-31B with the three 9B runs.
Run it on **Kaggle**, not on a PC (rulebook section 4).

## 0. Access (once, before Siam starts)
Each owner opens their notebook on Kaggle → **Share** → adds `siam180` as a viewer. Keep the notebooks **Private**.

| Owner | Notebook |
|---|---|
| Apon | https://www.kaggle.com/code/muhtasimsyed001/onneshon-weighted-ensemble (the blend itself) |
| Apon | https://www.kaggle.com/code/muhtasimsyed001/onneshon-9b-lora-s11 |
| Partho | https://www.kaggle.com/code/parthokumarmondal/02-lora-fine-tuning |
| Partho | https://www.kaggle.com/code/parthokumarmondal/02-v2-lora-fine-tuning-of-qwen3-5-9b |

The fourth run is Siam's own `03-gemma31b-lora`.

## 1. Open it
**Easiest:** open the blend link above → **Copy & Edit**. The inputs should come with it.

**Or:** Create → New Notebook → File → Import Notebook → upload `05-ensemble-submit.ipynb`. Then **Add Input** and add the competition data, the two Partho notebooks, Apon's `onneshon-9b-lora-s11` and your own `03-gemma31b-lora`.

Settings: Accelerator **None**, Internet **Off**. Don't change any code.

## 2. Run it
**Save Version** → **Save & Run All (Commit)** → Save. Wait for it to finish.

## 3. Check the log before submitting
These lines must match:
- `CV acc 0.8727`
- `12 h rule: {'test_questions': 3947, 'test_hours': 10.28, ...}`
- `wrote submission.csv | {'A': 0.205, 'B': 0.204, 'C': 0.205, 'D': 0.209, 'E': 0.177}`

If it stops with `Missing inputs`, the message names the notebook to add. If the numbers differ, don't submit: send Apon the log.

## 4. Submit (once, only Siam)
Finished version → **Output** → `submission.csv` → **Submit**. Description:
`Kaggle blend: Gemma-4-31B LoRA + 3x Qwen3.5-9B LoRA + text prior, CV 0.873`

Do **not** submit the `submission.csv` from `03-gemma31b-lora`: that is Gemma alone.
