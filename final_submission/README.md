# অন্বেষণ (Onneshon): Bangla visual question answering, final submission package

**Team Extra Polation** · RUET CSE Fest 2K27 AI Datathon · selected qualifier submission: ref 59635463, public **0.8804** (rank 11 on 11 Dec 2026)

An ensemble of two fine-tuned vision-language models (Gemma-4-31B-it with LoRA in 4-bit, Qwen3.5-9B with LoRA in fp16) and a character-level text prior. The members are blended in log-probability space with weights fitted on a fixed 300-question holdout, and the whole method is checked by nested cross-validation. Everything was trained and run on Kaggle (2×T4), offline at inference, with no external data or APIs.

```mermaid
flowchart LR
  A[image + question + 5 options] --> P[prompt: letters A-E]
  P --> G1["Gemma-4-31B + LoRA first<br/>560 tokens, options reversed"]
  P --> G2["Gemma-4-31B + LoRA E2<br/>560 tokens, options in order"]
  P --> Q["Qwen3.5-9B + merged LoRA<br/>fp16"]
  A --> T["text prior<br/>char TF-IDF + logistic regression"]
  G1 --> GM[mean of Gemma views]
  G2 --> GM
  GM --> B["blend V1<br/>0.530 G + 0.358 Q + 0.196 PR"]
  Q --> B
  T --> B
  B --> S[submission.csv]
```

## Package contents
| Folder | What is inside |
|---|---|
| `01_notebooks/` | Source of all 27 Kaggle notebooks (training, scoring, validation, packaging, inference), pulled with `kaggle kernels pull -m`. Index with roles and GPU hours: `NOTEBOOKS.md` |
| `02_model/` | `MODEL_CARD.md` (prompt, label mapping, hyperparameters, licences), `blend_v4.json` (blend choice, weights, adapter SHA-256), `hidden_route.json` (≤10,000-question route), `manifest_part1-3.json` (SHA-256 of every frozen file) |
| `03_evidence/` | GPU ledger per account, member registry, all Kaggle submissions, leaderboard snapshot, nested-CV audit, hidden-route results, logs of the offline runs |
| `04_architecture/` | Architecture diagrams (Excalidraw source + SVG + PNG) |
| `05_paper/` | Technical paper (IEEE conference format), LaTeX source, figures |
| `06_slides/` | Presentation (PPTX + PDF), with speaker notes |
| `SUBMISSION_CHECKLIST.md` | Each rule of the rulebook and the Kaggle rules → the file or notebook that satisfies it |
| `CITATIONS.md` | Models, libraries, methods |

The model weights are too large for this folder. They are frozen as outputs of the Kaggle notebooks `onneshon-package-1/2/3`, and the manifests here tie every file to its SHA-256.

## Reproduce the answers (offline, one session)
1. **Open the notebook.** On Kaggle, open `muhtasimsyed001/onneshon-offline-v6` (or `onneshon-offline-v4` for exactly the qualifier pipeline; on the qualifier test both give the same answers).
2. **Check the inputs.** They are already attached: `onneshon-package-1/2/3`, `onneshon-hidden-route`, the Kaggle model `google/gemma-4/transformers/gemma-4-31b-it/1`, and the competition data. For a new test set, attach it as an input and set, in the first cell of v6, `INPUT_FILE` (path of the `.jsonl`, `.json` or `.csv` file; fields `question_bn`/`question`, `options_bn`/`options` or columns A–E, and `image`/`image_path`), `IMAGE_ROOT` (folder the image paths are relative to) and, if a different header is wanted, `OUTPUT_COLUMNS` (default `id,answer`). Left at `None`, the notebook finds the largest `*test*` file under `/kaggle/input` outside our packages.
3. **Settings:** accelerator **GPU T4 ×2**, internet **off**, environment **Pin to original environment** (the packaged wheels match its Python version).
4. **Run:** Save Version → Save & Run All. The notebook installs pinned wheels from package-2 (no internet), checks every packaged file against the manifests and logs the SHA-256 of each adapter it loads, and writes `/kaggle/working/submission.csv`.

| Test size | Route taken by v6 | Expected time on 2×T4 |
|---|---|---|
| ≤ 5,000 questions (qualifier: 3,947) | Gemma first (reversed) + Gemma E2 (in order), both at 560 tokens, + Qwen + prior | 11.2 h for 3,947 (measured 3.4–4.1 s per question per Gemma pass, 1.7 s for Qwen) |
| > 5,000 (hidden test, up to 10,000) | Qwen on all, then Gemma first at 280 tokens on the least-sure questions | planned 10.8 h for 10,000 at cautious speeds |

- **Time safety.** Every pass has a hard deadline (the session is treated as ending at 11.6 h). A pass that runs late stops early and the blend falls back to the other model for those questions. The notebook always writes a complete `submission.csv`, and its log ends with `COMPLETE BLEND` / `COMPLETE ROUTE` or `REDUCED …`.
- **Never fails (v6).** An unreadable or missing image gets a grey picture (listed in the log under `IMAGES NOT READABLE`); a question with fewer than five options can only get one of its own letters; a repeated id is answered once per row in file order; a model process that fails twice is skipped and the other models and the text prior answer. On clean data the answers are identical to v5/v4 (tested locally with small stand-in models on six cases, including forced crashes and a hostile input file).
- **Resources.** 2×T4; measured peak GPU memory 7.4 / 11.7 GiB (Gemma, two cards) and 10.2 / 9.9 GiB (Qwen); about 20 GB of `/tmp` for the copied Qwen weights (package-1 and -2 hold 10.6 + 9.8 GB in all).
- **Smoke test.** `SMOKE_TEST = True` in the first cell runs 40 held-out questions in about 20 minutes and compares the scores with the saved reference.

## Reproduce the training (run order)
`training/` → `scoring/` → `validation/onneshon-blend` → `validation/onneshon-audit` → `validation/onneshon-hidden-route` → `packaging/onneshon-package-1,2,3` → `inference/`. Each notebook's `kernel-metadata.json` lists the exact inputs it reads.

## Key results (P300 holdout; see the paper for the full tables)
| System | Accuracy |
|---|---|
| Qwen3.5-9B zero-shot | 68.3% |
| Gemma-4-31B zero-shot (4-bit) | 78.7% |
| Gemma-4-31B LoRA, first adapter | 85.7% (560 tokens, reversed) |
| Final blend, selection-aware nested CV | **88.8% ± 0.7** |
| Final blend, public leaderboard | **88.0%** |

## Team
| Member | Kaggle | Main contributions |
|---|---|---|
| Md. Samiul Islam Siam (leader) | siam180 | Gemma-4-31B LoRA first and E2 adapters |
| Syed Muhtasim Alam Apon | muhtasimsyed001 | pipeline, model selection, blend and audit, offline package |
| Partho Kumar Mondal | parthokumarmondal | Qwen3.5-9B LoRA runs, test scoring, offline verification |
| Taeen [full name] | mashfikuzzamantaeen | Gemma seed-7 adapter, test scoring passes |

## Building the documents
- `python tools/make_figures.py` → `05_paper/figures/` (matplotlib; every number is read from `03_evidence` files)
- `python tools/make_diagrams.py` → `04_architecture/*.excalidraw` (open on excalidraw.com; the SVGs are Excalidraw's own exports, the PNGs are 3× renders of them)
- `05_paper`: `xelatex paper && bibtex paper && xelatex paper && xelatex paper` (IEEEtran, Times New Roman, Nirmala UI for Bangla)
- `python tools/make_slides.py` → `06_slides/onneshon_slides.pptx`. The template font is **Roboto Mono** (Google Fonts, Apache-2.0); install it for an exact look. Without it, viewers substitute another monospace font.
