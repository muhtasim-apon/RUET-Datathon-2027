# %% [markdown]
# # অন্বেষণ (Onneshon) · Model Selection Bake-off
# ### RUET CSE Fest 2K27 AI Datathon: choosing the best open VLMs for Bangla cultural VQA, then producing an ensemble member
#
# **Why this notebook exists.** Zero-shot, Qwen3.5-9B scores 0.520 and Qwen3-VL-8B 0.513. The questions are dominated by **Bangladesh cultural knowledge** (districts, monuments, national symbols, local varieties). BanglaVerse (arXiv 2603.21165) reports that missing cultural knowledge, not visual grounding, is the main bottleneck. Larger language backbones carry more of that knowledge, so this notebook measures them **head-to-head on the shared holdout** and picks the best one under the T4 time budget.
#
# | # | Stage | What happens |
# |---|---|---|
# | 1 | Data and split | Recreates the **shared stratified 15% holdout** (`split.csv`, seed 42), identical to `onneshon_bangla_vqa`, so every model is blendable |
# | 2 | Candidate registry | Licence-checked, T4-feasible candidates (all **Apache-2.0**). Weights come from **Kaggle Models** inputs (no 60 GB download) |
# | 3 | Bake-off | Each candidate scores the holdout (letter-logit scoring, 1 view). Records accuracy, log-loss, per-question-type accuracy, s/sample, VRAM, projected hidden-test time |
# | 4 | Selection rule | Best holdout accuracy whose projected 10k-sample time fits the hidden-test budget |
# | 5 | Member run | The winner (or a chosen candidate) scores holdout + test with **cyclic option-permutation TTA** and writes `probs.npz` for the weighted ensemble |
#
# **Candidates and why** (screened with the `datathon-research` skill):
#
# | Candidate | Licence | How it fits on 2×T4 | Rationale |
# |---|---|---|---|
# | Qwen3.5-27B (dense VLM) | Apache-2.0 | 4-bit NF4, split across both GPUs | Largest dense Qwen3.5, 201 languages, strongest knowledge candidate |
# | Gemma-4-31B-it (dense VLM) | Apache-2.0 | 4-bit NF4, split across both GPUs | Different family (diversity for the ensemble), 140+ languages |
# | Gemma-4-12B-it | Apache-2.0 | 4-bit on one T4, two workers in parallel | Mid-size, fast, cheap to fine-tune later |
# | Qwen3.5-9B (reference) | Apache-2.0 | 4-bit on one T4, two workers in parallel | Same-holdout reference for the earlier benchmark |
#
# **Excluded, with reasons:** BanglaBERT (CC BY-NC-SA 4.0, non-commercial, breaks rule 6c) · TigerLLM (Gemma-2/3 terms, conflicting CC licences, text-only) · MoE models such as Gemma-4-26B-A4B and Qwen3.5-35B-A3B (Transformers v5 stores the experts as fused 3-D tensors that bitsandbytes does not quantize, so a "4-bit" load needs about 50 GB and cannot fit on 2×T4).
#
# **Compliance.** Internet is used only for `pip` and public open-weight checkpoints. No external APIs, no test labels, no ID rules. All models are Apache-2.0.
#
# > **Run:** *GPU T4 × 2*, *Internet On*. Inputs: the competition data plus the Kaggle Models listed in `kernel-metadata.json`. First run `SMOKE_TEST = True` (≈15 min).

# %% [markdown]
# ## 0 · Configuration

# %%
import time
NOTEBOOK_T0 = time.time()

SMOKE_TEST = False
MODE = "member"            # "select" (bake-off only) | "member" (run MEMBER_NAME only) | "select+member" (bake-off, then winner)
MEMBER_NAME = "gemma4_31b"  # bake-off v6 winner: 78.7% zero-shot (px), 2.31 s/sample
MEMBER_PROMPT = "px"        # used when the bake-off is not re-run in this session
# for MODE="member", or to force the member in "select+member" (e.g. "gemma4_31b")
SEED, N_VAL = 42, 300       # TEAM SPLIT (P300): sorted ids, random.Random(42).shuffle, first 300 = holdout
TIME_BUDGET_H = 11.3        # wall-clock budget for this notebook (Kaggle limit 12 h)
HIDDEN_VIEW_BUDGET_H = 6.0  # a selectable model must score 10k hidden samples x 1 view within this
SELECT_VIEWS = 1            # views used in the bake-off
MAX_VIEWS = 1               # member-run views. v1 logs: 5-view cyclic TTA was WORSE than view 0 for both 9B members
PROMPTS = ["px", "bn"]      # px = teammate's English expert scaffold (best so far) vs Bangla instruction (language ablation)
MAX_SIDE = 1280             # teammate run: full resolution helps Bangla OCR questions (77% on OCR/text)
INFER_BATCH = 2
REF_ZS_9B_FP16 = 0.6833     # Qwen3.5-9B fp16, px prompt, 1280 px, same P300 holdout (teammate notebook 01)

# kaggle: substring of the attached Kaggle Model path; hf: fallback Hugging Face id; multi_gpu: split across both T4s
# quant4: 4-bit NF4 (needed above ~12B on 2xT4). The teammate's fp16 Qwen3.5-9B beat our 4-bit 9B by ~10 points
# (Unsloth also warns about Qwen3.5 quantisation error), so models that fit in fp16 run unquantised.
CANDIDATES = FULL_CANDIDATES = [
    dict(name="gemma4_31b", kaggle="gemma-4-31b-it", hf="google/gemma-4-31B-it", params_b=31, multi_gpu=True, quant4=True, max_side=1280),
    dict(name="gemma4_12b", kaggle="gemma-4-12b-it", hf="google/gemma-4-12b-it", params_b=12, multi_gpu=True, quant4=False, max_side=1280),
    dict(name="qwen35_27b", kaggle="qwen3.5-27b", hf="Qwen/Qwen3.5-27B", params_b=27, multi_gpu=True, quant4=True, max_side=896),
]   # reference: Qwen3.5-9B fp16 zero-shot = REF_ZS_9B_FP16 on the same holdout (not re-run)
if SMOKE_TEST:              # tiny models exercise the fp16 split path and the 4-bit split path
    CANDIDATES = [
        dict(name="qwen35_08b", kaggle=None, hf="Qwen/Qwen3.5-0.8B", params_b=0.8, multi_gpu=True, quant4=False, max_side=1280),
        dict(name="gemma4_e2b", kaggle="gemma-4-e2b-it", hf="google/gemma-4-E2B-it", params_b=5, multi_gpu=True, quant4=True, max_side=1280),
    ]
    MAX_VIEWS, TIME_BUDGET_H = 1, 1.0
print("MODE", MODE, "| SMOKE_TEST", SMOKE_TEST, "| candidates", [c["name"] for c in CANDIDATES])

# %% [markdown]
# ## 1 · Environment
# The same pinned stack as the main notebook (`transformers==5.13.0`). T4 (sm75) has no bf16 and no FlashAttention-2, so everything runs in **fp16 + SDPA**. If fp16 overflows (a known Gemma risk), models up to 13B retry with fp32 compute.

# %%
import subprocess, sys, os, json, csv, random, collections, shutil, glob
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.13.0", "peft==0.22.0", "bitsandbytes", "accelerate"], check=True)
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
N_GPU = torch.cuda.device_count()
for i in range(N_GPU):
    print(f"GPU{i}:", torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1), "GiB")
assert N_GPU >= 1, "Enable GPU T4 x2."
print("free disk /tmp:", round(shutil.disk_usage("/tmp").free / 2**30, 1), "GiB")

# %% [markdown]
# ## 2 · Core library (`onneshon.py`, v2)
# A superset of the main notebook's library: the same prompt, image loader, letter-logit scoring and cyclic TTA, so the probabilities are directly comparable. New in v2: **`multi_gpu`** (4-bit model split over both T4s with `device_map="auto"`), **`compute_fp32`** fallback, and **`view_ids`** so extra TTA views can be added without recomputing view 0.

# %%
ONNESHON_SRC = r'''
import json, math, os, random, time, gc
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps

LETTERS = "ABCDE"
INSTRUCTION_BN = ("ছবিটি মনোযোগ দিয়ে দেখুন এবং প্রশ্নটির সঠিক উত্তর বেছে নিন। "
                  "শুধু সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D বা E) লিখুন।")
INSTRUCTION_EN = ("Look at the image carefully and answer the Bangla multiple-choice question about Bangladesh. "
                  "Choose the single correct option and reply with only its letter (A, B, C, D or E).")
SKIP_MODULES = ["visual", "vision_tower", "vision_model", "multi_modal_projector", "embed_vision",
                "mm_projector", "audio", "lm_head"]


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_image(root, rel, max_side):
    path = Path(root) / rel
    with Image.open(path) as f:
        try:
            f.seek(0)
        except Exception:
            pass
        try:
            im = ImageOps.exif_transpose(f)
        except Exception:
            im = f
        im = im.convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    if min(im.size) < 56:                          # some processors reject tiny images
        k = 56 / min(im.size)
        im = im.resize((round(im.width * k), round(im.height * k)), Image.Resampling.BICUBIC)
    return im


def build_text(question, options, prompt="px"):
    """px: teammate's English expert scaffold around the Bangla question (validated 68.3% zero-shot, 77.3% LoRA).
    en: short English instruction. bn: Bangla instruction (v1 9B members)."""
    opts = "\n".join(f"{l}. {o}" for l, o in zip(LETTERS, options))
    if prompt == "px":
        return ("You are an expert on Bangladesh: its culture, history, places, food, festivals, people, "
                "politics and the Bangla language. Look at the image carefully. If the question is about "
                "written text, read the Bangla text in the image exactly.\n\n"
                f"প্রশ্ন: {question}\n\nবিকল্পসমূহ:\n{opts}\n\n"
                "Answer with only the letter (A, B, C, D or E) of the correct option.")
    if prompt == "en":
        return f"{INSTRUCTION_EN}\n\nQuestion: {question}\n\nOptions:\n{opts}\n\nAnswer with one letter."
    return f"{INSTRUCTION_BN}\n\nপ্রশ্ন: {question}\n\nবিকল্পসমূহ:\n{opts}"


def chat_prompt(processor, text):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    try:
        return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def letter_token_ids(tokenizer):
    ids = []
    for l in LETTERS:
        t = tokenizer.encode(l, add_special_tokens=False)
        if len(t) != 1:
            raise ValueError(f"Letter {l} is not a single token: {t}")
        ids.append(t[0])
    if len(set(ids)) != 5:
        raise ValueError("Answer letters must map to 5 distinct tokens")
    return ids


def fix_tied_embeddings(model, log=print):
    """device_map="auto" can place a tied lm_head (Gemma, small Qwen) on the last GPU, which drags the shared
    embedding weight there while the embedding's hook still expects inputs on GPU0 -> device mismatch.
    Move the tied head (and so the shared weight) to the embedding's execution device and re-hook it."""
    emb, head = model.get_input_embeddings(), model.get_output_embeddings()
    if emb is None or head is None or getattr(head, "weight", None) is None:
        return
    if head.weight.data_ptr() != emb.weight.data_ptr():
        return                                      # not tied: nothing to do
    hook = getattr(emb, "_hf_hook", None)
    target = torch.device(getattr(hook, "execution_device", None) or "cuda:0")
    if emb.weight.device == target:
        return
    from accelerate.hooks import remove_hook_from_module, add_hook_to_module, AlignDevicesHook
    remove_hook_from_module(head)
    head.to(target)
    emb.to(target)                                   # also the embedding's own buffers (Gemma: embed_scale)
    add_hook_to_module(head, AlignDevicesHook(execution_device=target, io_same_device=True))
    log(f"tied embeddings moved to {target}")


def is_tied(model_id):
    from transformers import AutoConfig
    try:
        c = AutoConfig.from_pretrained(model_id)
    except Exception:
        return False
    return bool(getattr(c, "tie_word_embeddings", False) or getattr(getattr(c, "text_config", None), "tie_word_embeddings", False))


def tied_caps(max_memory, model_id, shift_gib=3):
    """A tied head ends up on GPU0 (see fix_tied_embeddings), so leave GPU0 that much more room."""
    caps = dict(max_memory)
    v = str(caps.get(0, ""))
    if v.endswith("GiB") and is_tied(model_id):
        caps[0] = f"{max(4, float(v[:-3]) - shift_gib):g}GiB"
    return caps


def load_vlm_class(model_id, **kw):
    """AutoModelForImageTextToText first (Qwen3.5-9B, Gemma 4); AutoModelForMultimodalLM as the fallback (Qwen3.5-27B card)."""
    import transformers
    errors = []
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            return cls.from_pretrained(model_id, **kw)
        except (ValueError, KeyError) as e:      # unrecognised config for this auto class
            errors.append(f"{cls_name}: {str(e)[:300]}")
    raise RuntimeError("no auto class could load " + str(model_id) + "\n" + "\n".join(errors))


class VLM:
    """Processor + 4-bit model + letter ids. multi_gpu=True splits the model across all visible GPUs."""

    def __init__(self, model_id, device=None, quant4=True, adapter=None, multi_gpu=False, compute_fp32=False, max_memory=None,
                 prompt="bn"):
        from transformers import AutoProcessor, BitsAndBytesConfig
        self.prompt = prompt
        self.dtype = torch.float32 if compute_fp32 else torch.float16
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"
        kw = dict(dtype=self.dtype, attn_implementation="sdpa")
        if multi_gpu and torch.cuda.device_count() > 1:
            n = torch.cuda.device_count()
            # GPU0 also holds the vision tower, embeddings and activations, so leave it more headroom
            kw["device_map"] = "auto"
            kw["max_memory"] = tied_caps(max_memory or {i: ("11GiB" if i == 0 else "14GiB") for i in range(n)}, model_id)
            self.device = "cuda:0"
        else:
            self.device = device or "cuda:0"
            kw["device_map"] = {"": self.device}
        if quant4:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.dtype, llm_int8_skip_modules=SKIP_MODULES)
        self.model = load_vlm_class(model_id, **kw)
        dm = getattr(self.model, "hf_device_map", None) or {}
        if not quant4 and any(str(d) in ("cpu", "disk", "meta") for d in dm.values()):
            print("fp16 does not fit on the GPUs (would offload to CPU) -> reloading in 4-bit NF4", flush=True)
            del self.model; gc.collect(); torch.cuda.empty_cache()
            quant4 = True
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.dtype, llm_int8_skip_modules=SKIP_MODULES)
            self.model = load_vlm_class(model_id, **kw)
        self.quant4 = quant4
        if kw["device_map"] == "auto":
            fix_tied_embeddings(self.model)
        self.model.config.use_cache = False
        self.nested_images = "gemma" in str(getattr(self.model.config, "model_type", "")).lower()
        self.letter_ids = letter_token_ids(self.processor.tokenizer)
        if adapter is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def encode(self, rows, perms, root, max_side):
        texts, images = [], []
        for row, perm in zip(rows, perms):
            opts = [row["options_bn"][j] for j in perm]
            texts.append(chat_prompt(self.processor, build_text(row["question_bn"], opts, self.prompt)))
            images.append(load_image(root, row["image"], max_side))
        imgs = [[im] for im in images] if self.nested_images else images
        enc = self.processor(text=texts, images=imgs, padding=True, return_tensors="pt")
        return enc.to(device=self.device, dtype=self.dtype)

    def letter_logits(self, enc):
        try:
            out = self.model(**enc, logits_to_keep=1, use_cache=False)
        except TypeError:
            out = self.model(**enc, use_cache=False)
        return out.logits[:, -1, :].float()[:, self.letter_ids]


@torch.no_grad()
def predict_views(vlm, rows, root, max_side, n_views=5, batch_size=4, deadline=None, log=print, view_ids=None, partial=None):
    """Cyclic option-permutation TTA. View k shows original option (j+k)%5 at position j.
    Returns log-probs (N, V, 5) in ORIGINAL option order."""
    vlm.model.eval()
    N = len(rows)
    view_ids = list(range(n_views)) if view_ids is None else list(view_ids)
    views, t_start = [], time.time()
    bad, max_bad = [], max(3, N // 100)              # a rare unusable row gets uniform scores; a broken model still stops
    for n_done, k in enumerate(view_ids):
        if n_done > 0 and deadline is not None:
            per_view = (time.time() - t_start) / n_done
            if time.time() + per_view > deadline:
                log(f"[time-guard] stopping after {n_done} TTA views")
                break
        perm = [(j + k) % 5 for j in range(5)]
        out = np.zeros((N, 5), dtype=np.float32)
        i, bs = 0, batch_size
        while i < N:
            batch = rows[i:i + bs]
            try:
                enc = vlm.encode(batch, [perm] * len(batch), root, max_side)
                lp = torch.log_softmax(vlm.letter_logits(enc), dim=-1).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2); log(f"OOM -> batch {bs}"); continue
            if not np.isfinite(lp).all():
                # one overflowing row can spread through the padding: rescore the rows one at a time
                lp = np.concatenate([torch.log_softmax(vlm.letter_logits(vlm.encode([r], [perm], root, max_side)), dim=-1).cpu().numpy()
                                     for r in batch])
                for b in np.where(~np.isfinite(lp).all(1))[0]:
                    bad.append(batch[b]["id"]); lp[b] = math.log(0.2)
                    log(f"non-finite scores for {batch[b]['id']} -> uniform ({len(bad)} so far)")
                if len(bad) > max_bad:
                    raise FloatingPointError("Too many non-finite letter scores (fp16 overflow?)")
            for b in range(len(batch)):
                out[i + b, perm] = lp[b]
            i += len(batch)
            if (i // bs) % 100 == 0 or i == N:
                log(f"view {k}: {i}/{N} ({time.time()-t_start:.0f}s)")
                if partial:                           # finished rows survive a crash or a session timeout
                    np.savez_compressed(partial, logp=out[:i], view=k, ids=np.array([r["id"] for r in rows[:i]]))
        views.append(out)
    return np.stack(views, axis=1)


def accuracy(rows, logp):
    y = np.array([LETTERS.index(r["answer"]) for r in rows])
    return float((logp.argmax(-1) == y).mean())
'''
with open("onneshon.py", "w", encoding="utf-8") as f:
    f.write(ONNESHON_SRC)
print("wrote onneshon.py")

# %% [markdown]
# ## 3 · Data, integrity checks and the shared holdout
# **Team split P300** (adopted 6 Dec): sorted train ids shuffled with `random.Random(42)`, the first 300 are the holdout. It is identical to the teammate's LoRA notebook (Qwen3.5-9B fp16, holdout 77.3%, public 0.7553), so that strongest member can be blended without retraining. The earlier stratified 15% split is retired.

# %%
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import display
from sklearn.model_selection import train_test_split
import onneshon as on

INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
roots = [p.parent for p in INPUT.rglob("sample_submission.csv")
         if (p.parent / "train.jsonl").is_file() and (p.parent / "test.jsonl").is_file()]
assert roots, "Attach the competition data."
DATA = roots[0]
train_rows, test_rows = on.load_jsonl(DATA / "train.jsonl"), on.load_jsonl(DATA / "test.jsonl")
with open(DATA / "sample_submission.csv", newline="", encoding="utf-8-sig") as fh:
    submission_ids = [r["id"] for r in csv.DictReader(fh)]
test_by_id = {r["id"]: r for r in test_rows}
assert set(submission_ids) == set(test_by_id) and not ({r["id"] for r in train_rows} & set(test_by_id))

QTYPES = [("কীভাবে", "how"), ("কিভাবে", "how"), ("কেন", "why"), ("কখন", "when"), ("কোথায়", "where"),
          ("কত", "how-many/much"), ("কোন", "which"), ("কারা", "who"), ("কে ", "who"), ("কী", "what"), ("কি", "what")]
def qtype(q):
    q = q + " "
    for kw, name in QTYPES:
        if kw in q:
            return name
    return "other"

# TEAM SPLIT (P300), identical to the teammate's LoRA notebook (public 0.7553) so its member is blendable.
_ids = sorted(r["id"] for r in train_rows)
random.Random(SEED).shuffle(_ids)
_ho_set = set(_ids[:N_VAL])
holdout_rows = [r for r in train_rows if r["id"] in _ho_set]          # train-file order
pd.DataFrame({"id": [r["id"] for r in train_rows],
              "split": ["holdout" if r["id"] in _ho_set else "fit" for r in train_rows]}).to_csv(OUT / "split.csv", index=False)
test_rows_run = [test_by_id[i] for i in submission_ids]
if SMOKE_TEST:
    holdout_rows, test_rows_run = holdout_rows[:24], test_rows_run[:16]
y_ho = np.array([on.LETTERS.index(r["answer"]) for r in holdout_rows])
print(f"train {len(train_rows)} | holdout {len(holdout_rows)} | test {len(test_rows_run)} | data {DATA}")

# %% [markdown]
# ## 4 · Model resolution and GPU workers
# Weights are taken from attached **Kaggle Models** (mounted read-only, no disk cost). Otherwise they are downloaded from the Hugging Face Hub. Each candidate runs in **fresh worker processes**, so GPU memory is fully released between models:
# * `multi_gpu` model → one worker that sees both T4s (pipeline split).
# * single-GPU model → one worker per T4, each scoring half the rows (data parallel).

# %%
from huggingface_hub import snapshot_download
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    pass

_configs = None
def resolve_model(c):
    global _configs
    if c.get("kaggle"):
        if _configs is None:
            _configs = [p.parent for p in INPUT.rglob("config.json") if "competitions" not in str(p)]
        hits = [p for p in _configs if c["kaggle"].lower() in str(p).lower()]
        if hits:
            return str(min(hits, key=lambda p: len(str(p))))
    if c.get("hf"):
        for attempt in range(6):
            try:
                return snapshot_download(c["hf"], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"])
            except Exception as e:
                print(f"  download attempt {attempt+1} failed: {str(e)[:150]}"); time.sleep(30 * (attempt + 1))
    return None

for c in FULL_CANDIDATES + CANDIDATES:    # check the Kaggle Model mounts up front (also in the smoke test)
    if c.get("kaggle"):
        if _configs is None:
            _configs = [p.parent for p in INPUT.rglob("config.json") if "competitions" not in str(p)]
        hits = [str(p) for p in _configs if c["kaggle"].lower() in str(p).lower()]
        print(f"{c['name']:<12} kaggle mount: {min(hits, key=len) if hits else 'NOT ATTACHED -> HF fallback ' + c['hf']}")

json.dump({"data": str(DATA)}, open("sel_cfg.json", "w"))
WORKER_SRC = r'''
import json, sys, time, os, traceback
import numpy as np, torch
import onneshon as on
task = json.load(open(sys.argv[1]))
data = json.load(open("sel_cfg.json"))["data"]
by_id = {r["id"]: r for r in on.load_jsonl(os.path.join(data, "train.jsonl")) + on.load_jsonl(os.path.join(data, "test.jsonl"))}
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
res = {"load_s": None, "splits": {}}
try:
    t = time.time()
    vlm = on.VLM(task["model_path"], multi_gpu=task["multi_gpu"], compute_fp32=task["fp32"], quant4=task["quant4"])
    res["quant4"] = vlm.quant4
    res["load_s"] = time.time() - t
    log("loaded in", round(res["load_s"]), "s | mem GiB", [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())])
    for sp in task["splits"]:
        vlm.prompt = sp.get("prompt", "bn")
        rows = [by_id[i] for i in sp["ids"]]
        t = time.time()
        lp = on.predict_views(vlm, rows, data, task["max_side"], batch_size=task["batch"], log=log, view_ids=sp["view_ids"],
                              partial=task["out_prefix"] + f"_{sp['name']}_partial.npz")
        res["splits"][sp["name"]] = {"seconds": time.time() - t, "n": len(rows), "views": lp.shape[1]}
        np.save(task["out_prefix"] + f"_{sp['name']}.npy", lp)
    res["peak_mem_gb"] = [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]
    json.dump(res, open(task["out_prefix"] + "_meta.json", "w"))
    log("WORKER DONE", json.dumps(res))
except FloatingPointError:
    log("FP16_OVERFLOW", traceback.format_exc()[-800:]); sys.exit(3)
except torch.cuda.OutOfMemoryError:
    log("CUDA_OOM", traceback.format_exc()[-800:]); sys.exit(4)
'''
open("sel_worker.py", "w", encoding="utf-8").write(WORKER_SRC)
os.makedirs("work", exist_ok=True)

def run_candidate(c, splits, fp32=False):
    """splits: list of dict(name, rows, view_ids). Returns ({name: logp (N,V,5)}, meta) or (None, error)."""
    path = resolve_model(c)
    if path is None:
        return None, "model not found (attach the Kaggle Model or enable internet)"
    groups = [list(range(N_GPU))] if (c["multi_gpu"] or N_GPU == 1) else [[g] for g in range(N_GPU)]
    procs, t0 = [], time.time()
    for w, gpus in enumerate(groups):
        task = {"model_path": path, "multi_gpu": c["multi_gpu"], "fp32": fp32, "max_side": c.get("max_side", MAX_SIDE),
                "quant4": c.get("quant4", True), "batch": INFER_BATCH,
                "out_prefix": f"work/{c['name']}_w{w}",
                "splits": [{"name": s["name"], "view_ids": s["view_ids"], "prompt": s.get("prompt", "bn"),
                            "ids": [r["id"] for r in np.array_split(np.array(s["rows"], dtype=object), len(groups))[w]]}
                           for s in splits]}
        json.dump(task, open(f"work/task_{c['name']}_w{w}.json", "w"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)))
        logf = open(f"work/log_{c['name']}_w{w}.txt", "w")
        procs.append((subprocess.Popen([sys.executable, "sel_worker.py", f"work/task_{c['name']}_w{w}.json"], env=env,
                                       stdout=logf, stderr=subprocess.STDOUT), logf, w))
    last = time.time()
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(15)
        if time.time() - last > 600:
            last = time.time()
            for _, _, w in procs:
                tail = open(f"work/log_{c['name']}_w{w}.txt", encoding="utf-8", errors="ignore").read().strip().splitlines()[-1:] or [""]
                print(f"  [{(time.time()-NOTEBOOK_T0)/3600:.2f}h] {c['name']} w{w}: {tail[0][:160]}", flush=True)
    codes = [p.returncode for p, logf, _ in procs]
    for _, logf, _ in procs:
        logf.close()
    if any(codes):
        txt = "\n".join(open(f"work/log_{c['name']}_w{w}.txt", encoding="utf-8", errors="ignore").read()[-2500:] for _, _, w in procs)
        if 3 in codes and not fp32 and c["params_b"] <= 13:
            print(f"  {c['name']}: fp16 overflow -> retrying with fp32 compute")
            return run_candidate(c, splits, fp32=True)
        print(txt)
        return None, ("fp16 overflow" if 3 in codes else "CUDA OOM" if 4 in codes else f"worker exit {codes}")
    out = {s["name"]: np.concatenate([np.load(f"work/{c['name']}_w{w}_{s['name']}.npy") for w in range(len(groups))]) for s in splits}
    metas = [json.load(open(f"work/{c['name']}_w{w}_meta.json")) for w in range(len(groups))]
    meta = {"model_path": path, "fp32": fp32, "workers": len(groups), "wall_s": time.time() - t0, "quant4": metas[0].get("quant4"),
            "load_s": max(m["load_s"] for m in metas), "peak_mem_gb": [m["peak_mem_gb"] for m in metas]}
    for s in splits:   # effective throughput across workers (slowest worker sets the wall time)
        sec = max(m["splits"][s["name"]]["seconds"] for m in metas)
        meta[f"{s['name']}_s_per_sample_view"] = sec / (len(s["rows"]) * len(s["view_ids"]))
    return out, meta

def logloss(lp, y):
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    return float(-lp[np.arange(len(y)), y].mean())

def remaining_h():
    return TIME_BUDGET_H - (time.time() - NOTEBOOK_T0) / 3600

# %% [markdown]
# ## 5 · Bake-off on the shared holdout
# Each candidate scores the holdout with one view (identity option order). The projected **hidden-test time** is `s/sample × 10,000` for one view. Above `HIDDEN_VIEW_BUDGET_H` a model is not selectable, however accurate, because the frozen inference has to finish in 12 h together with the other members.

# %%
results, sel_dir = [], OUT / "select"
sel_dir.mkdir(exist_ok=True)
if MODE in ("select", "select+member"):
    for c in CANDIDATES:
        if remaining_h() < (0.1 if SMOKE_TEST else 1.0):   # v1 bug: smoke budget is 1.0 h, so "< 1.0" skipped every model
            print("time budget nearly used, stopping the bake-off"); break
        print(f"=== {c['name']} ({(time.time()-NOTEBOOK_T0)/3600:.2f}h elapsed)", flush=True)
        # one model load scores the holdout once per prompt (the ablation costs no extra load time)
        out, meta = run_candidate(c, [{"name": f"holdout_{p}", "rows": holdout_rows, "view_ids": list(range(SELECT_VIEWS)), "prompt": p}
                                      for p in PROMPTS])
        if out is None:
            results.append({"name": c["name"], "error": meta}); print("  FAILED:", meta); continue
        by_prompt = {p: out[f"holdout_{p}"] for p in PROMPTS}
        acc_p = {p: on.accuracy(holdout_rows, v.mean(1)) for p, v in by_prompt.items()}
        nll_p = {p: logloss(v.mean(1), y_ho) for p, v in by_prompt.items()}
        best_p = min(PROMPTS, key=lambda p: (-acc_p[p], nll_p[p]))
        lp = by_prompt[best_p]
        np.savez_compressed(sel_dir / f"{c['name']}.npz", holdout=lp, holdout_ids=np.array([r["id"] for r in holdout_rows]),
                            **{f"holdout_{p}": v for p, v in by_prompt.items()})
        spv = float(np.mean([meta[f"holdout_{p}_s_per_sample_view"] for p in PROMPTS]))
        rec = {"name": c["name"], "prompt": best_p, "holdout_acc": acc_p[best_p], "holdout_logloss": nll_p[best_p],
               **{f"acc_{p}": acc_p[p] for p in PROMPTS}, **{f"nll_{p}": nll_p[p] for p in PROMPTS},
               "s_per_sample_view": spv, "hidden10k_h_per_view": spv * 10000 / 3600, "load_min": meta["load_s"] / 60,
               "peak_mem_gb": meta["peak_mem_gb"], "fp32": meta["fp32"], "quant4": meta["quant4"], "max_side": c.get("max_side", MAX_SIDE),
               "workers": meta["workers"], "delta_vs_9b_fp16_ref": acc_p[best_p] - REF_ZS_9B_FP16}
        rec["selectable"] = rec["hidden10k_h_per_view"] <= HIDDEN_VIEW_BUDGET_H
        qt = pd.Series([qtype(r["question_bn"]) for r in holdout_rows])
        rec["per_qtype_acc"] = pd.Series(lp.mean(1).argmax(1) == y_ho).groupby(qt).mean().round(3).to_dict()
        results.append(rec); print("  ", {k: v for k, v in rec.items() if k != "per_qtype_acc"}, flush=True)
        json.dump(results, open(OUT / "selection_results.json", "w"), indent=1, default=float)

    ok = [r for r in results if "error" not in r]
    if ok:
        table = pd.DataFrame(ok).drop(columns=["per_qtype_acc"]).sort_values("holdout_acc", ascending=False)
        display(table.round(4))
        display(pd.DataFrame({r["name"]: r["per_qtype_acc"] for r in ok}).assign(n=pd.Series([qtype(r["question_bn"]) for r in holdout_rows]).value_counts()))
    for r in results:
        if "error" in r:
            print("failed:", r["name"], "->", r["error"])

# %% [markdown]
# ## 6 · Selection rule
# Pick the most accurate **selectable** candidate (ties broken by log-loss). `MEMBER_NAME` overrides it, for example so a teammate's account can run the second-best model as another ensemble member.

# %%
member = None
if MODE == "member" or MEMBER_NAME:
    member = next(c for c in CANDIDATES if c["name"] == MEMBER_NAME)
elif MODE == "select+member":
    pool = sorted([r for r in results if "error" not in r and r["selectable"]], key=lambda r: (-r["holdout_acc"], r["holdout_logloss"]))
    if pool:
        member = next(c for c in CANDIDATES if c["name"] == pool[0]["name"])
        print("selected member:", member["name"], "| ranking:", [(r["name"], round(r["holdout_acc"], 4)) for r in pool])
    else:
        print("no selectable candidate")
json.dump({"selected": member["name"] if member else None, "results": results}, open(OUT / "selection_results.json", "w"), indent=1, default=float)

# %% [markdown]
# ## 7 · Member run: TTA on holdout + test → `probs.npz`
# The number of TTA views is the largest that fits the remaining budget (per-view time = (holdout + test) × s/sample, plus reload time). If the bake-off already scored view 0 of the holdout, it is reused. Output follows the **ensemble contract** (`ensemble-weighting` skill): log-probs `(N, V, 5)` in original option order, plus ids and `member.json`.

# %%
if member is not None:
    prev = next((r for r in results if r.get("name") == member["name"] and "error" not in r), None)
    spv = prev["s_per_sample_view"] if prev else 2.4 * member["params_b"] / 31    # rough prior if not benchmarked
    per_view_h = (len(holdout_rows) + len(test_rows_run)) * spv / 3600
    V = int(max(0, min(MAX_VIEWS, (remaining_h() - 0.5) // per_view_h)))
    print(f"{member['name']}: ~{per_view_h:.2f} h per view, remaining {remaining_h():.2f} h -> {V} views")
    if V >= 1:
        have0 = prev is not None and SELECT_VIEWS >= 1
        ho_views = list(range(1 if have0 else 0, V))
        prompt = prev["prompt"] if prev else MEMBER_PROMPT
        splits = ([{"name": "holdout", "rows": holdout_rows, "view_ids": ho_views, "prompt": prompt}] if ho_views else []) + \
                 [{"name": "test", "rows": test_rows_run, "view_ids": list(range(V)), "prompt": prompt}]
        out, meta = run_candidate(member, splits)
        if out is None:
            raise RuntimeError(f"member run FAILED: {meta} (finished rows are in work/*_partial.npz)")
        else:
            ho = out.get("holdout")
            if have0:
                v0 = np.load(sel_dir / f"{member['name']}.npz")["holdout"][:, :1]
                ho = v0 if ho is None else np.concatenate([v0, ho], axis=1)
            mdir = OUT / f"member_{member['name']}"; mdir.mkdir(exist_ok=True)
            np.savez_compressed(mdir / "probs.npz", holdout=ho, test=out["test"],
                                holdout_ids=np.array([r["id"] for r in holdout_rows]), test_ids=np.array([r["id"] for r in test_rows_run]))
            info = {"member": member["name"], "model_path": meta["model_path"], "licence": "Apache-2.0", "type": "zero-shot", "prompt": prompt,
                    "max_side": member.get("max_side", MAX_SIDE), "quant4": meta["quant4"], "views_holdout": int(ho.shape[1]), "views_test": int(out["test"].shape[1]),
                    "holdout_acc_1view": on.accuracy(holdout_rows, ho[:, 0]), "holdout_acc_tta": on.accuracy(holdout_rows, ho.mean(1)),
                    "s_per_sample_view": meta["test_s_per_sample_view"], "fp32": meta["fp32"], "train_on_full": False,
                    "notebook": "onneshon-model-selection"}
            json.dump(info, open(mdir / "member.json", "w"), indent=1)
            print(info)
            if not SMOKE_TEST:   # stand-alone submission from this member alone (safety net)
                pred = {r["id"]: on.LETTERS[i] for r, i in zip(test_rows_run, out["test"].mean(1).argmax(1))}
                sub = pd.DataFrame({"id": submission_ids, "answer": [pred[i] for i in submission_ids]})
                assert sub.answer.isin(list(on.LETTERS)).all() and len(sub) == len(test_rows)
                sub.to_csv(OUT / "submission.csv", index=False)
                print("wrote submission.csv", sub.answer.value_counts(normalize=True).round(3).to_dict())
print(f"Total runtime {(time.time()-NOTEBOOK_T0)/3600:.2f} h")

# %% [markdown]
# ## 8 · Notes
# * **Same holdout as every other member**: the outputs drop straight into `onneshon_ensemble`.
# * **Zero-shot first**: large models bring cultural knowledge without training. Fine-tuned 9B/12B members bring task fit. The weighted ensemble combines both.
# * **Hidden test**: a model's selection already accounts for its 10k-sample time. The frozen inference notebook reuses `onneshon.py` v2 with the Kaggle Model inputs.
#
# ### References
# * Qwen Team, *Qwen3.5* (Apache-2.0): https://huggingface.co/Qwen/Qwen3.5-27B · Kaggle Models `qwen-lm/qwen-3-5`
# * Google DeepMind, *Gemma 4* (Apache-2.0): https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/ · Kaggle Models `google/gemma-4`
# * *BanglaVerse* benchmark, arXiv 2603.21165 (the cultural-knowledge bottleneck)
# * Dettmers et al., *QLoRA*, 2023 (NF4). Zheng et al., *LLMs Are Not Robust Multiple Choice Selectors*, ICLR 2024
# * Libraries: PyTorch, Hugging Face Transformers / Accelerate, bitsandbytes, scikit-learn, pandas
