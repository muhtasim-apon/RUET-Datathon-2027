# Notebooks of the solution

Every notebook below ran on Kaggle; each folder holds its source pulled with `kaggle kernels pull -m` (code and `kernel-metadata.json`, which lists the exact inputs). GPU hours come from `03_evidence/gpu_ledger.csv`. Accounts: muhtasimsyed001 (Apon), siam180 (Siam, team leader), parthokumarmondal (Partho), mashfikuzzamantaeen (Taeen).

**Run order to reproduce from scratch:** training → scoring → validation → packaging → inference. **To reproduce only the answers:** run `inference/onneshon-offline-v4` (qualifier test, about 11.2 h) or `inference/onneshon-offline-v6` (any test, up to 10,000 questions; same answers as v4 on the qualifier test).

## Training and model decisions

| Notebook | Account | GPU h | Role |
|---|---|---|---|
| [`03-gemma31b-lora`](https://www.kaggle.com/code/siam180/03-gemma31b-lora) (`training/03-gemma31b-lora/03-gemma31b-lora.ipynb`) | siam180 | 10.20 | Gemma-4-31B LoRA, first adapter (epoch 1, 280 image tokens during training); also scores the held-out 300 at 280 tokens |
| [`notebookf774b47342`](https://www.kaggle.com/code/siam180/notebookf774b47342) (`training/notebookf774b47342/notebookf774b47342.ipynb`) | siam180 | 9.17 | Gemma-4-31B LoRA, E2 adapter: second epoch from the first adapter, 560 image tokens |
| [`onneshon-gemma-lora-s7`](https://www.kaggle.com/code/mashfikuzzamantaeen/onneshon-gemma-lora-s7) (`training/onneshon-gemma-lora-s7/onneshon-gemma-lora-s7.ipynb`) | mashfikuzzamantaeen | 8.60 | Gemma-4-31B LoRA from zero, seed 7 (used only in the averaged adapter, not in the final blend) |
| [`02-lora-fine-tuning`](https://www.kaggle.com/code/parthokumarmondal/02-lora-fine-tuning) (`training/02-lora-fine-tuning/02-lora-fine-tuning.ipynb`) | parthokumarmondal | 9.30 | Qwen3.5-9B fp16 LoRA, run 1 (one of the three adapters merged into merged3) |
| [`02-v2-lora-fine-tuning-of-qwen3-5-9b`](https://www.kaggle.com/code/parthokumarmondal/02-v2-lora-fine-tuning-of-qwen3-5-9b) (`training/02-v2-lora-fine-tuning-of-qwen3-5-9b/02-v2-lora-fine-tuning-of-qwen3-5-9b.ipynb`) | parthokumarmondal | not recorded | Qwen3.5-9B fp16 LoRA, run 2 (merged into merged3) |
| [`onneshon-9b-lora-s11`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-9b-lora-s11) (`training/onneshon-9b-lora-s11/onneshon-9b-lora-s11.ipynb`) | muhtasimsyed001 | 9.10 | Qwen3.5-9B fp16 LoRA, seed 11, rank 32 (merged into merged3) |
| [`onneshon-model-selection`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-model-selection) (`training/onneshon-model-selection/onneshon-model-selection.ipynb`) | muhtasimsyed001 | 4.91 | zero-shot bake-off of candidate VLMs on the held-out 300 (Gemma-4-31B chosen) |
| [`onneshon-probe`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-probe) (`training/onneshon-probe/onneshon-probe.ipynb`) | muhtasimsyed001 | not recorded | decisions: 560 image tokens; exact merge of the three Qwen adapters into merged3 |
| [`onneshon-gemma-average`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-gemma-average) (`training/onneshon-gemma-average/onneshon-gemma-average.ipynb`) | muhtasimsyed001 | CPU | exact average of the E2 and S7 adapters (merged2; used by the K5 reference) |

## Scoring the test set (GPU passes used by the qualifier blend)

| Notebook | Account | GPU h | Role |
|---|---|---|---|
| [`onneshon-gemma-560-test`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-gemma-560-test) (`scoring/onneshon-gemma-560-test/onneshon-gemma-560-test.ipynb`) | muhtasimsyed001 | 3.77 | first adapter, 560 tokens, test, options in order (part 1) |
| [`notebook3648dde833`](https://www.kaggle.com/code/parthokumarmondal/notebook3648dde833) (`scoring/notebook3648dde833/notebook3648dde833.ipynb`) | parthokumarmondal | 0.73 | first adapter, 560 tokens, test, options in order (remaining 715 questions) |
| [`onneshon-gemma-560-test-rev`](https://www.kaggle.com/code/mashfikuzzamantaeen/onneshon-gemma-560-test-rev) (`scoring/onneshon-gemma-560-test-rev/onneshon-gemma-560-test-rev.ipynb`) | mashfikuzzamantaeen | 3.90 | first adapter, 560 tokens, test, options reversed (used by the final blend) |
| [`onneshon-gemma-average-test`](https://www.kaggle.com/code/mashfikuzzamantaeen/onneshon-gemma-average-test) (`scoring/onneshon-gemma-average-test/onneshon-gemma-average-test.ipynb`) | mashfikuzzamantaeen | 5.95 | averaged adapter: held-out 300 in two orders, test in order |
| [`onneshon-e2-test-a`](https://www.kaggle.com/code/mashfikuzzamantaeen/onneshon-e2-test-a) (`scoring/onneshon-e2-test-a/onneshon-e2-test-a.ipynb`) | mashfikuzzamantaeen | 1.38 | E2 adapter, test questions 1-1,150 (used by the final blend) |
| [`onneshon-e2-test-b`](https://www.kaggle.com/code/siam180/onneshon-e2-test-b) (`scoring/onneshon-e2-test-b/onneshon-e2-test-b.ipynb`) | siam180 | 3.27 | E2 adapter, test questions 1,151-3,947 (used by the final blend) |
| [`onneshon-qwen-merged-test`](https://www.kaggle.com/code/parthokumarmondal/onneshon-qwen-merged-test) (`scoring/onneshon-qwen-merged-test/onneshon-qwen-merged-test.ipynb`) | parthokumarmondal | 1.98 | merged Qwen3.5-9B, test (used by the final blend) + 40 held-out check |
| [`onneshon-probe-results`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-probe-results) (`scoring/onneshon-probe-results/onneshon-probe-results.ipynb`) | muhtasimsyed001 | CPU | packages the probe outputs (merged3 adapter, held-out scores) |

## Validation, model choice and blend (CPU)

| Notebook | Account | GPU h | Role |
|---|---|---|---|
| [`onneshon-blend`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-blend) (`validation/onneshon-blend/onneshon-blend.ipynb`) | muhtasimsyed001 | CPU | text prior + rule C5 model choice and blend weights on the held-out 300; writes the submitted CSV (v6, ref 59635463) |
| [`onneshon-audit`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-audit) (`validation/onneshon-audit/onneshon-audit.ipynb`) | muhtasimsyed001 | CPU | nested cross-validation of the whole C5 choice; calibration; per-type accuracy |
| [`onneshon-hidden-route`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-hidden-route) (`validation/onneshon-hidden-route/onneshon-hidden-route.ipynb`) | muhtasimsyed001 | CPU | choice of the hidden-test route (<= 10,000 questions in 12 h) by nested cross-validation |

## Frozen offline package (CPU)

| Notebook | Account | GPU h | Role |
|---|---|---|---|
| [`onneshon-package-1`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-package-1) (`packaging/onneshon-package-1/onneshon-package-1.ipynb`) | muhtasimsyed001 | CPU | frozen package part 1: Qwen3.5-9B weights (half), manifest with SHA-256 |
| [`onneshon-package-2`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-package-2) (`packaging/onneshon-package-2/onneshon-package-2.ipynb`) | muhtasimsyed001 | CPU | frozen package part 2: Qwen3.5-9B weights (half), pinned wheels, Qwen run adapters, first Gemma adapter |
| [`onneshon-package-3`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-package-3) (`packaging/onneshon-package-3/onneshon-package-3.ipynb`) | muhtasimsyed001 | CPU | frozen package part 3: final adapters (first, E2, merged Qwen), text prior, blend file |

## Offline inference (GPU, internet off, one 12 h session)

| Notebook | Account | GPU h | Role |
|---|---|---|---|
| [`onneshon-offline-v4`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-offline-v4) (`inference/onneshon-offline-v4/onneshon-offline-v4.ipynb`) | muhtasimsyed001 | 11.20 (Partho's copy, 12 Dec) | offline inference v4: the qualifier pipeline in ONE 12 h session (reproduces the selected submission) |
| [`onneshon-offline-v4-test`](https://www.kaggle.com/code/parthokumarmondal/onneshon-offline-v4-test) (`inference/onneshon-offline-v4-test/onneshon-offline-v4-test.ipynb`) | parthokumarmondal | 0.28 | 40-question run of v4 on a second account: 40/40 answers equal the submission |
| [`onneshon-offline-v6`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-offline-v6) (`inference/onneshon-offline-v6/onneshon-offline-v6.ipynb`) | muhtasimsyed001 | 10.15 | offline inference v6 (FINAL-ROUND NOTEBOOK): v4 route up to 5,000 questions, hidden-test route above; never stops without submission.csv |
| [`onneshon-offline-v6-10k-timing`](https://www.kaggle.com/code/muhtasimsyed001/onneshon-offline-v6-10k-timing) (`inference/onneshon-offline-v6-10k-timing/onneshon-offline-v6-10k-timing.ipynb`) | muhtasimsyed001 | after 12 Dec | timing proof of v6 on 10,000 questions in one session |
