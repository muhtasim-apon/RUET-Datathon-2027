---
name: datathon-research
description: Scout models, checkpoints and techniques for the RUET Bangla VQA datathon (or any Kaggle datathon). Use before adding any new model or technique, when asked "which model is best", "check other models", "research", or when comparing candidates. Gates every candidate on licence, T4 fit, fp16 safety and offline availability.
---

# Datathon research: model and technique scouting

Goal: produce a **candidate table with sources** that a human can trust. Do not recommend anything you did not verify.

## 1. Gather (parallel searches)
- For a broad, multi-source question, use the `anthropic-skills:deep-research` skill. Otherwise run several `WebSearch` calls in one turn:
  - the HF model card (licence field, sizes, `pipeline_tag`, transformers class)
  - the Kaggle Models page (offline attachment)
  - arXiv or ACL papers on Bangla / multilingual VQA (BanglaVerse 2603.21165, ChitroJera 2410.14991, Bangla-Bayanno 2508.19887)
  - Kaggle competition discussion and public notebooks (ideas only: never copy private code)
- Read the model card itself for licence and size. Launch coverage is not enough.

## 2. Mandatory gates (reject a candidate if any one fails)
| Gate | Rule |
|---|---|
| Licence | Apache-2.0, MIT, BSD or another licence that allows commercial use (Kaggle foundational rule 6c). **Reject** CC BY-NC*, research-only and custom non-commercial licences. Known rejects: BanglaBERT (CC BY-NC-SA 4.0). TigerLLM has conflicting licences and uses Gemma-2/3 terms |
| T4 fit | VRAM ≈ params × bits/8 + ~1.5 GB (vision + KV + activations). One T4 = 15 GB usable. Above 14 GB at 4 bits → split across 2 GPUs (`device_map="auto"`), roughly 2× slower per sample |
| Precision | T4 has no bf16 and no FlashAttention-2. Must run in fp16 + SDPA. Gemma families can overflow in fp16, so plan an fp32 fallback (`ONNESHON_FP32=1`) |
| Library | Loads with `transformers.AutoModelForImageTextToText` + `AutoProcessor` (what `onneshon.py` `VLM` uses). Otherwise list the extra kernels it needs (e.g. flash-linear-attention for Qwen3.5) |
| Offline | Weights must be on HF Hub or Kaggle Models, so they can be attached as notebook inputs for the internet-off inference run |
| Time | 10k samples × views × s/sample must fit in 12 h together with the other ensemble members |

## 3. Output format
A markdown table: model | licence (with link) | params / active | VRAM at 4-bit | T4 plan | why it suits this task | risk. Then:
- a **shortlist** (max 4 to benchmark), ordered by expected gain
- an **excluded** list, with the reason for each (this goes in the paper)
- a `Sources:` list of URLs

## 4. Task-specific priors (RUET Bangla VQA)
- The questions are culture-heavy (districts, monuments, national symbols, local varieties), so the size of the LLM's world knowledge matters most. BanglaVerse finds that cultural knowledge, not vision, is the bottleneck.
- Zero-shot baselines measured so far (300 rows): Qwen3.5-9B 0.520, Qwen3-VL-8B 0.513, at about 0.63 s per sample on one T4.
- Text-only encoders (XLM-R-large, MIT) are useful only as cheap stacker features, never as the main model.
