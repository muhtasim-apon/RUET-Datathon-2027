# Citations

## Models (weights used at inference)
- **Gemma 4 (Gemma-4-31B-it).** Google DeepMind, 2026. Apache-2.0. Kaggle model `google/gemma-4/transformers/gemma-4-31b-it/1`.
- **Qwen3.5-9B.** Qwen Team, Alibaba, 2026. Apache-2.0. Hugging Face `Qwen/Qwen3.5-9B`, stored in our package-1/2.

## Models compared but not used
- Qwen3.5-27B (Apache-2.0) and Gemma-4-12B (Apache-2.0): zero-shot bake-off in `onneshon-model-selection`.
- Gemma-3-12B (Gemma licence): one teammate run, not blended.

## Data
- RUET CSE Fest 2K27 AI Datathon, Bangla VQA dataset (organizers; Kaggle competition `ruet-cse-fest-2-k-27-datathon`). This is the only data used.

## Methods
- E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," ICLR 2022.
- T. Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs," NeurIPS 2023 (4-bit NF4 base with LoRA).
- M. Wortsman et al., "Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time," ICML 2022 (the averaged adapter).
- C. Guo et al., "On Calibration of Modern Neural Networks," ICML 2017 (reliability diagram).
- G. C. Cawley and N. L. C. Talbot, "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation," JMLR 2010 (nested CV).
- S. Varma and R. Simon, "Bias in error estimation when using cross-validation for model selection," BMC Bioinformatics 2006.
- D. H. Wolpert, "Stacked generalization," Neural Networks 1992 (weighted blend of members).
- C. Zheng et al., "Large Language Models Are Not Robust Multiple Choice Selectors," ICLR 2024 (letter-position bias; motivates option-order views).
- B. Efron and R. Tibshirani, *An Introduction to the Bootstrap*, 1993 (paired bootstrap SE).

## Software
PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, Accelerate, scikit-learn, NumPy, pandas, matplotlib, Kaggle API. Pinned versions are listed in package-2 (`wheels/`) and in each notebook's install cell.
