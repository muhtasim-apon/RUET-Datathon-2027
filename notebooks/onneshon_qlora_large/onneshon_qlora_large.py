# %% [markdown]
# # অন্বেষণ (Onneshon) · Large-VLM QLoRA member
# ### RUET CSE Fest 2K27 AI Datathon: 27–31B open VLM, 4-bit split over 2 × T4, budget-aware QLoRA, letter-logit scoring
#
# **Why.** The 9B QLoRA members plateau at 0.65–0.67 holdout accuracy. The questions are dominated by Bangladesh cultural knowledge, and both BanglaVerse (arXiv 2603.21165: Gemma-3 4B → 12B → 27B = 50.6 → 60.0 → 64.8) and the bake-off (`onneshon_selection`) show that **backbone capacity** is the main lever. This notebook fine-tunes the bake-off winner (Qwen3.5-27B or Gemma-4-31B-it, both Apache-2.0) and writes an ensemble member.
#
# | # | Stage | Key ideas |
# |---|---|---|
# | 1 | Data and shared holdout | Same stratified 15% split (seed 42) as every member → blendable `probs.npz` |
# | 2 | Model | 4-bit NF4 base from the attached **Kaggle Model**, split across both T4s (`device_map="auto"`), fp16 + SDPA |
# | 3 | Budget-aware QLoRA | A short **probe** measures s/sample; the number of training samples is then set so the **cosine schedule finishes** before the training deadline (instead of being cut mid-schedule). Adapter checkpoints every 40 optimizer steps |
# | 4 | Objective | 5-way cross-entropy on the answer-letter logits + **option-permutation augmentation** (same as the 9B members) |
# | 5 | Inference | One forward pass per view. v1 logs showed 5-view cyclic TTA was *worse* than view 0, so holdout gets 2 views (lets the ensemble decide) and test gets 1 view |
# | 6 | Output | `member_large/probs.npz` + `member.json` (ensemble contract) and a stand-alone `submission.csv` |
#
# **Hyperparameters** are transferred from the 9B runs (member B — higher LR/rank/resolution — beat member A on accuracy *and* log-loss) and scaled down in LR for the larger model: r=16, α=32, lr=1e-4, label smoothing 0.05, 560 px, batch 1 × accumulation 16, 5% warmup, cosine. A full Optuna search on a 27B model does not fit the GPU budget; this is stated honestly in the paper.
#
# **Compliance.** Internet only for `pip`. Weights come from Kaggle Models. No external APIs, no test labels, no ID rules. Apache-2.0 models only.
#
# > **Run:** *GPU T4 × 2*, *Internet On*, inputs = competition data + the Kaggle Model in `kernel-metadata.json`. First `SMOKE_TEST = True` (tiny model, ≈15 min), then the full run.

# %% [markdown]
# ## 0 · Configuration

# %%
import time
NOTEBOOK_T0 = time.time()

SMOKE_TEST = True
STAGE = "train+infer"       # "train+infer" | "train" (save adapter only) | "infer" (use ADAPTER_INPUT from an earlier run)
ADAPTER_INPUT = None        # for STAGE="infer": substring of the attached kernel-output path that holds member_large/adapter
TRAIN_ON_FULL = False       # refit on fit + holdout (1 epoch = 1.18x the CV run's steps). Holdout scores become optimistic,
                            # so member.json is flagged and the ensemble reuses the weights fitted on the 85 % run

MODEL = dict(name="qwen35_27b", kaggle="qwen3.5-27b", hf="Qwen/Qwen3.5-27B")        # set from the bake-off winner
# MODEL = dict(name="gemma4_31b", kaggle="gemma-4-31b-it", hf="google/gemma-4-31B-it")
PROMPT = "px"               # winning prompt from selection_results.json ("px", "en" or "bn")
QUANT4 = True               # False = fp16 LoRA (no quantisation; teammate's 9B fp16 LoRA reached 77.3%). Falls back to 4-bit if it would not fit
INFER_S_PER_SAMPLE = 2.5    # bake-off s/sample/view for this model (used to reserve inference time)

SEED, N_VAL = 42, 300       # TEAM SPLIT (P300): sorted ids, random.Random(42).shuffle, first 300 = holdout (never change)
TRAIN_SEED = 42             # LoRA init + data order + option shuffles; change it for seed-ensemble members
GROUP = None                # same string for runs of one recipe with different TRAIN_SEED -> averaged as one member
TIME_BUDGET_H = 11.4
HP = dict(lr=1e-4, lora_r=16, lora_alpha=32, lora_dropout=0.05, max_side=1280, label_smoothing=0.05,
          max_epochs=1.0, batch_size=1, grad_accum=16, warmup_frac=0.05, weight_decay=0.01, max_grad_norm=1.0,
          ckpt_every=40, probe_samples=16)
HOLDOUT_VIEWS, TEST_VIEWS, INFER_BATCH = 2, 1, 2
MAX_MEMORY = {0: "10GiB", 1: "13GiB"}      # weight placement caps; the rest is activation headroom

if SMOKE_TEST:
    MODEL = dict(name="qwen35_08b", kaggle=None, hf="Qwen/Qwen3.5-0.8B")
    QUANT4 = False                         # smoke-test the fp16 LoRA path on a real 2-GPU split
    HP.update(grad_accum=4, ckpt_every=2, probe_samples=4)
    INFER_S_PER_SAMPLE, TIME_BUDGET_H = 0.3, 1.0
    MAX_MEMORY = {0: "400MiB", 1: "13GiB"}  # force a real two-GPU split so the smoke test exercises that code path
print("MODEL", MODEL["name"], "| PROMPT", PROMPT, "| STAGE", STAGE, "| SMOKE_TEST", SMOKE_TEST)

# %% [markdown]
# ## 1 · Environment
# Pinned `transformers==5.13.0` (≥5.10.1 contains the Gemma-4 fp16 vision-pooler fix). T4 (sm75): no bf16, no FlashAttention-2 → fp16 + SDPA. Qwen3.5's Gated-DeltaNet layers use the PyTorch fallback (flash-linear-attention has no sm75 build); this is slower but numerically fine for single-pass letter scoring.

# %%
import subprocess, sys, os, json, csv, random, collections, shutil
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.13.0", "peft==0.22.0", "bitsandbytes", "accelerate"], check=True)
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch, transformers, peft
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
N_GPU = torch.cuda.device_count()
for i in range(N_GPU):
    print(f"GPU{i}:", torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1), "GiB")
assert N_GPU >= 1, "Enable GPU T4 x2."

# %% [markdown]
# ## 2 · Core library (`onneshon.py`, v3)
# v2 (selection notebook: multi-GPU loader, prompt variants, auto-class fallback) + the QLoRA code of the 9B notebook, extended with a **sample budget** (`max_samples`), periodic adapter checkpoints and a timing probe.

# %%
ONNESHON_SRC = r'''
import json, math, os, random, time, gc
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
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
    import transformers
    errors = []
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            return cls.from_pretrained(model_id, **kw)
        except (ValueError, KeyError) as e:
            errors.append(f"{cls_name}: {str(e)[:300]}")
    raise RuntimeError("no auto class could load " + str(model_id) + "\n" + "\n".join(errors))


class VLM:
    """Processor + 4-bit model + letter ids. multi_gpu=True splits the model across all visible GPUs."""

    def __init__(self, model_id, adapter=None, multi_gpu=True, max_memory=None, prompt="px", compute_fp32=False, quant4=True):
        from transformers import AutoProcessor, BitsAndBytesConfig
        self.prompt = prompt
        self.dtype = torch.float32 if compute_fp32 else torch.float16
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"
        kw = dict(dtype=self.dtype, attn_implementation="sdpa")
        n = torch.cuda.device_count()
        if multi_gpu and n > 1:
            kw["device_map"] = "auto"
            kw["max_memory"] = tied_caps({int(k): v for k, v in (max_memory or {0: "10GiB", 1: "13GiB"}).items()}, model_id)
        else:
            kw["device_map"] = {"": "cuda:0"}
        self.device = "cuda:0"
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
        return out.logits[:, -1, :].float()[:, self.letter_ids].to("cuda:0")


def add_lora(vlm, r, alpha, dropout):
    from peft import LoraConfig, get_peft_model
    model = vlm.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lin_types = (torch.nn.Linear,)
    try:
        import bitsandbytes as bnb
        lin_types = (bnb.nn.Linear4bit, torch.nn.Linear)
    except ImportError:
        pass
    targets = sorted({n for n, m in model.named_modules()
                      if isinstance(m, lin_types) and not any(s in n for s in SKIP_MODULES)})
    if not targets:
        raise RuntimeError("No LoRA target modules found")
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=targets, bias="none")
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()           # fp32 master weights for LoRA params (fp16 AMP + GradScaler)
    vlm.model = model
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA: {len(targets)} target linears | trainable {n_tr/1e6:.1f}M params", flush=True)
    return vlm


def _micro_step(vlm, batch, perms, labels, root, hp, use_amp):
    enc = vlm.encode(batch, perms, root, hp["max_side"])
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        logits = vlm.letter_logits(enc)
    return F.cross_entropy(logits.float(), torch.tensor(labels, device=logits.device), label_smoothing=hp["label_smoothing"])


def _perm_batch(rng, batch):
    perms, labels = [], []
    for r in batch:
        p = list(rng.permutation(5))
        perms.append(p); labels.append(p.index(LETTERS.index(r["answer"])))
    return perms, labels


def probe_train_speed(vlm, rows, root, hp, n=16, warmup=2, seed=0, log=print):
    """Forward+backward on n samples without an optimizer step; returns seconds per training sample."""
    rng = np.random.default_rng(seed)
    use_amp = vlm.dtype == torch.float16
    vlm.model.train()
    t = None
    for k in range(warmup + n):
        if k == warmup:
            torch.cuda.synchronize(); t = time.time()
        batch = [rows[k % len(rows)]]
        perms, labels = _perm_batch(rng, batch)
        loss = _micro_step(vlm, batch, perms, labels, root, hp, use_amp)
        loss.backward()
    torch.cuda.synchronize()
    spt = (time.time() - t) / n
    vlm.model.zero_grad(set_to_none=True)
    log(f"PROBE train {spt:.2f} s/sample | peak GiB {[round(torch.cuda.max_memory_allocated(i)/2**30, 2) for i in range(torch.cuda.device_count())]}")
    return spt


def train_lora(vlm, train_rows, root, hp, max_samples, save_dir, deadline=None, seed=42, log=print):
    """5-way discriminative fine-tuning with option-permutation augmentation.
    The sample stream is ceil(epochs) concatenated permutations truncated to max_samples, so the cosine schedule
    is sized to what fits in the budget and actually finishes."""
    from transformers import get_cosine_schedule_with_warmup
    rng = np.random.default_rng(seed)
    model = vlm.model
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])
    bs, accum = hp["batch_size"], hp["grad_accum"]
    n_ep = max(1, math.ceil(max_samples / len(train_rows)))
    order = np.concatenate([rng.permutation(len(train_rows)) for _ in range(n_ep)])[:max_samples]
    total = max(1, math.ceil(len(order) / (bs * accum)))
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(hp["warmup_frac"] * total)), total)
    use_amp = vlm.dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    log(f"train: {len(order)} samples ({len(order)/len(train_rows):.2f} epochs) -> {total} optimizer steps")
    model.train()
    run_loss, run_n, micro, step, t0, skipped, gnorms = 0.0, 0, 0, 0, time.time(), 0, []
    for i in range(0, len(order), bs):
        batch = [train_rows[j] for j in order[i:i + bs]]
        perms, labels = _perm_batch(rng, batch)
        loss = _micro_step(vlm, batch, perms, labels, root, hp, use_amp)
        if not torch.isfinite(loss):
            skipped += 1; log("non-finite loss, skipping micro-batch"); continue
        scaler.scale(loss / accum).backward()
        run_loss += loss.item() * len(batch); run_n += len(batch); micro += 1
        last = i + bs >= len(order)
        if micro % accum == 0 or last:
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, hp["max_grad_norm"]))   # Gemma-4: ill-conditioned image-token grads
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            gnorms.append(gnorm)
            if step % 10 == 0 or last:
                log(f"step {step}/{total} loss {run_loss/max(run_n,1):.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"gnorm {np.median(gnorms[-10:]):.2f} ({time.time()-t0:.0f}s)")
            if step % hp["ckpt_every"] == 0 or last:
                model.save_pretrained(save_dir)
                json.dump({"step": step, "total": total, "samples": i + bs}, open(os.path.join(save_dir, "progress.json"), "w"))
        if deadline is not None and time.time() > deadline:
            log("[time-guard] training deadline reached"); model.save_pretrained(save_dir); break
    return {"steps": step, "total_steps": total, "samples": int(min(i + bs, len(order))), "epochs": len(order) / len(train_rows),
            "train_loss": run_loss / max(run_n, 1), "minutes": (time.time() - t0) / 60, "skipped": skipped,
            "gnorm_median": float(np.median(gnorms)) if gnorms else None}


@torch.no_grad()
def predict_views(vlm, rows, root, max_side, n_views=1, batch_size=2, deadline=None, log=print, view_ids=None):
    """Cyclic option-permutation views. View k shows original option (j+k)%5 at position j.
    Returns log-probs (N, V, 5) in ORIGINAL option order."""
    vlm.model.eval()
    N = len(rows)
    view_ids = list(range(n_views)) if view_ids is None else list(view_ids)
    views, t_start = [], time.time()
    for n_done, k in enumerate(view_ids):
        if n_done > 0 and deadline is not None:
            per_view = (time.time() - t_start) / n_done
            if time.time() + per_view > deadline:
                log(f"[time-guard] stopping after {n_done} views"); break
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
                raise FloatingPointError("Non-finite letter scores (fp16 overflow?)")
            for b in range(len(batch)):
                out[i + b, perm] = lp[b]
            i += len(batch)
            if (i // bs) % 200 == 0 or i == N:
                log(f"view {k}: {i}/{N} ({time.time()-t_start:.0f}s)")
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
# ## 3 · Data and the shared holdout
# Byte-for-byte the same split procedure as `onneshon_bangla_vqa` and `onneshon_selection` (stratified by answer letter × question type, seed 42), so `split.csv` matches and this member blends with every other one.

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

# TEAM SPLIT (P300), identical to the teammate's LoRA notebook, so all members blend on the same 300 holdout rows.
_ids = sorted(r["id"] for r in train_rows)
random.Random(SEED).shuffle(_ids)
_ho_set = set(_ids[:N_VAL])
fit_rows = [r for r in train_rows if r["id"] not in _ho_set]
holdout_rows = [r for r in train_rows if r["id"] in _ho_set]
pd.DataFrame({"id": [r["id"] for r in train_rows],
              "split": ["holdout" if r["id"] in _ho_set else "fit" for r in train_rows]}).to_csv(OUT / "split.csv", index=False)
test_rows_run = [test_by_id[i] for i in submission_ids]
if TRAIN_ON_FULL:
    fit_rows = fit_rows + holdout_rows
if SMOKE_TEST:
    fit_rows, holdout_rows, test_rows_run = fit_rows[:24], holdout_rows[:16], test_rows_run[:12]
print(f"fit {len(fit_rows)} | holdout {len(holdout_rows)} | test {len(test_rows_run)} | data {DATA}")

# %% [markdown]
# ## 4 · Resolve the model and the time plan
# The inference reserve is computed from the bake-off's measured s/sample: (holdout × views + test × views) × s/sample, plus two model loads and a margin. Everything before that is training time.

# %%
from huggingface_hub import snapshot_download

def resolve_model(c):
    if c.get("kaggle"):
        hits = [p.parent for p in INPUT.rglob("config.json") if "competitions" not in str(p) and c["kaggle"].lower() in str(p).lower()]
        if hits:
            return str(min(hits, key=lambda p: len(str(p))))
        print("Kaggle Model not attached:", c["kaggle"], "-> HF fallback")
    for attempt in range(6):
        try:
            return snapshot_download(c["hf"], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"])
        except Exception as e:
            print(f"download attempt {attempt+1} failed: {str(e)[:150]}"); time.sleep(30 * (attempt + 1))
    raise RuntimeError("model not found")

MODEL_PATH = resolve_model(MODEL)
budget_end = NOTEBOOK_T0 + TIME_BUDGET_H * 3600
infer_reserve_s = ((len(holdout_rows) * HOLDOUT_VIEWS + len(test_rows_run) * TEST_VIEWS) * INFER_S_PER_SAMPLE
                   + (0.05 if SMOKE_TEST else 0.35) * 3600)            # reload + safety margin
train_deadline = budget_end - (infer_reserve_s if STAGE == "train+infer" else 0.25 * 3600)
infer_deadline = budget_end - 10 * 60
print(f"model {MODEL_PATH}\ninference reserve {infer_reserve_s/3600:.2f} h | training must end in {(train_deadline-time.time())/3600:.2f} h")

cfg = {"data": str(DATA), "model_path": MODEL_PATH, "prompt": PROMPT, "seed": TRAIN_SEED, "hp": HP, "max_memory": MAX_MEMORY, "quant4": QUANT4,
       "fit": [r["id"] for r in fit_rows], "holdout": [r["id"] for r in holdout_rows], "test": [r["id"] for r in test_rows_run],
       "train_deadline": train_deadline, "infer_deadline": infer_deadline, "holdout_views": HOLDOUT_VIEWS,
       "test_views": TEST_VIEWS, "infer_batch": INFER_BATCH, "out_dir": str(OUT / "member_large"), "stage": STAGE}
if STAGE == "infer":
    hits = [p.parent for p in INPUT.rglob("adapter_config.json") if ADAPTER_INPUT and ADAPTER_INPUT in str(p)]
    assert hits, "ADAPTER_INPUT not found among inputs"
    cfg["adapter"] = str(hits[0])
json.dump(cfg, open("large_cfg.json", "w"))

# %% [markdown]
# ## 5 · Worker: probe → budget-aware QLoRA → inference
# One process sees both T4s (the 4-bit model is split across them). Running in a subprocess keeps the notebook kernel responsive and frees all GPU memory between the training and inference phases.

# %%
WORKER_SRC = r'''
import json, sys, time, os, gc, math
import numpy as np, torch
import onneshon as on
cfg = json.load(open("large_cfg.json"))
hp = cfg["hp"]
by_id = {r["id"]: r for r in on.load_jsonl(os.path.join(cfg["data"], "train.jsonl")) + on.load_jsonl(os.path.join(cfg["data"], "test.jsonl"))}
rows = lambda k: [by_id[i] for i in cfg[k]]
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
out = cfg["out_dir"]; os.makedirs(out + "/adapter", exist_ok=True)
info = {"model_path": cfg["model_path"], "prompt": cfg["prompt"], "hp": hp}
on.seed_all(cfg["seed"])

if cfg["stage"] in ("train+infer", "train"):
    t = time.time()
    vlm = on.VLM(cfg["model_path"], multi_gpu=True, max_memory=cfg["max_memory"], prompt=cfg["prompt"], quant4=cfg["quant4"])
    info["quant4"] = vlm.quant4
    info["load_s"] = time.time() - t
    log("loaded in", round(info["load_s"]), "s | GiB", [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())])
    vlm = on.add_lora(vlm, hp["lora_r"], hp["lora_alpha"], hp["lora_dropout"])
    fit = rows("fit")
    spt = on.probe_train_speed(vlm, fit, cfg["data"], hp, n=hp["probe_samples"], log=log)
    avail = cfg["train_deadline"] - time.time()
    max_samples = int(min(hp["max_epochs"] * len(fit), 0.93 * avail / spt))
    info.update(train_s_per_sample=spt, planned_samples=max_samples, planned_epochs=max_samples / len(fit))
    log(f"PLAN {max_samples} samples = {max_samples/len(fit):.2f} epochs in {avail/3600:.2f} h")
    if max_samples < 0.6 * len(fit):
        log("WARNING: under 0.6 epoch fits; consider STAGE='train' in its own session, then STAGE='infer'")
    hist = on.train_lora(vlm, fit, cfg["data"], hp, max_samples=max(max_samples, hp["grad_accum"]), save_dir=out + "/adapter",
                         deadline=cfg["train_deadline"], seed=cfg["seed"], log=log)
    info["train"] = hist; log("TRAIN DONE", json.dumps(hist))
    json.dump(info, open(out + "/train_log.json", "w"), indent=1)
    del vlm; gc.collect(); torch.cuda.empty_cache()

if cfg["stage"] in ("train+infer", "infer"):
    adapter = cfg.get("adapter", out + "/adapter")
    vlm = on.VLM(cfg["model_path"], adapter=adapter, multi_gpu=True, max_memory=cfg["max_memory"], prompt=cfg["prompt"],
                 quant4=info.get("quant4", cfg["quant4"]))
    t = time.time()
    ho = on.predict_views(vlm, rows("holdout"), cfg["data"], hp["max_side"], n_views=cfg["holdout_views"], batch_size=cfg["infer_batch"], log=log)
    ho_s = (time.time() - t) / (len(cfg["holdout"]) * ho.shape[1])
    info.update(holdout_acc_view0=on.accuracy(rows("holdout"), ho[:, 0]), holdout_acc_mean=on.accuracy(rows("holdout"), ho.mean(1)),
                infer_s_per_sample_view=ho_s)
    log(f"HOLDOUT view0 {info['holdout_acc_view0']:.4f} | {ho.shape[1]}-view {info['holdout_acc_mean']:.4f} | {ho_s:.2f} s/sample/view")
    t = time.time()
    te = on.predict_views(vlm, rows("test"), cfg["data"], hp["max_side"], n_views=cfg["test_views"], batch_size=cfg["infer_batch"],
                          deadline=cfg["infer_deadline"], log=log)
    info["test_s_per_sample_view"] = (time.time() - t) / (len(cfg["test"]) * te.shape[1])
    np.savez_compressed(out + "/probs.npz", holdout=ho, test=te, holdout_ids=np.array(cfg["holdout"]), test_ids=np.array(cfg["test"]))
    json.dump(info, open(out + "/infer_log.json", "w"), indent=1)
    log("MEMBER DONE")
'''
open("large_worker.py", "w", encoding="utf-8").write(WORKER_SRC)

logf = open("log_large.txt", "w")
proc = subprocess.Popen([sys.executable, "large_worker.py"], env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, range(N_GPU)))),
                        stdout=logf, stderr=subprocess.STDOUT)
last = time.time()
while proc.poll() is None:
    time.sleep(20)
    if time.time() - last > 600:
        last = time.time()
        tail = open("log_large.txt", encoding="utf-8", errors="ignore").read().strip().splitlines()[-1:] or [""]
        print(f"[{(time.time()-NOTEBOOK_T0)/3600:.2f}h] {tail[0][:200]}", flush=True)
logf.close()
print(open("log_large.txt", encoding="utf-8", errors="ignore").read()[-5000:])
if proc.returncode != 0:
    raise RuntimeError(f"worker failed (exit {proc.returncode})")

# %% [markdown]
# ## 6 · Results, member contract and safety-net submission

# %%
mdir = OUT / "member_large"
if STAGE != "train":
    z = np.load(mdir / "probs.npz")
    ho, te = z["holdout"], z["test"]
    y_ho = np.array([on.LETTERS.index(r["answer"]) for r in holdout_rows])
    logs = {}
    for f in ("train_log.json", "infer_log.json"):
        if (mdir / f).is_file():
            logs.update(json.load(open(mdir / f)))
    member = {"member": f"{MODEL['name']}_qlora", "model": MODEL["hf"], "model_path": MODEL_PATH, "licence": "Apache-2.0",
              "type": "qlora" if logs.get("quant4", QUANT4) else "lora-fp16", "prompt": PROMPT, "max_side": HP["max_side"], "views_holdout": int(ho.shape[1]),
              "views_test": int(te.shape[1]), "holdout_acc_view0": float((ho[:, 0].argmax(1) == y_ho).mean()),
              "holdout_acc_tta": float((ho.mean(1).argmax(1) == y_ho).mean()),
              "s_per_sample_view": logs.get("test_s_per_sample_view"), "train_epochs": logs.get("train", {}).get("epochs"),
              "train_on_full": TRAIN_ON_FULL, "notebook": "onneshon-qlora-large", "hp": HP,
              "train_seed": TRAIN_SEED, "group": GROUP, "split": "P300"}
    json.dump(member, open(mdir / "member.json", "w"), indent=1, default=float)
    display(pd.Series(member).to_frame("value"))
    qt = pd.Series([qtype(r["question_bn"]) for r in holdout_rows])
    display(pd.DataFrame({"acc": pd.Series(ho[:, 0].argmax(1) == y_ho).groupby(qt).mean(), "n": qt.value_counts()}).round(3))
    if not SMOKE_TEST:
        pred = {r["id"]: on.LETTERS[i] for r, i in zip(test_rows_run, te[:, 0].argmax(1))}
        sub = pd.DataFrame({"id": submission_ids, "answer": [pred[i] for i in submission_ids]})
        assert len(sub) == len(test_rows) and sub.id.tolist() == submission_ids and sub.answer.isin(list(on.LETTERS)).all()
        sub.to_csv(OUT / "submission.csv", index=False)
        print("wrote submission.csv", sub.answer.value_counts(normalize=True).sort_index().round(3).to_dict())
    else:
        print("SMOKE_TEST finished end to end.")
print(f"Total runtime {(time.time()-NOTEBOOK_T0)/3600:.2f} h")

# %% [markdown]
# ## 7 · Notes
# * **Budget-aware schedule:** the probe measures the real s/sample on this model and image size, and the cosine schedule is sized to what fits. A run that is cut by the time guard still has its latest checkpoint saved (every 40 optimizer steps).
# * **Two-session fallback:** `STAGE="train"` saves only the adapter; a second run with `STAGE="infer"` and the first run's output attached (`ADAPTER_INPUT`) scores holdout and test.
# * **Hidden test:** at ~`s_per_sample_view` × 10k for one view; the frozen inference notebook reuses `onneshon.py` v3.
#
# ### References
# * Qwen Team, *Qwen3.5* (Apache-2.0) · Google DeepMind, *Gemma 4* (Apache-2.0), via Kaggle Models
# * Dettmers et al., *QLoRA*, NeurIPS 2023 · Hu et al., *LoRA*, ICLR 2022
# * *BanglaVerse*, arXiv 2603.21165 (cultural knowledge bottleneck, scale curve, English vs Bangla prompts)
# * Zheng et al., *Large Language Models Are Not Robust Multiple Choice Selectors*, ICLR 2024
# * Libraries: PyTorch, Hugging Face Transformers / PEFT / Accelerate, bitsandbytes, scikit-learn, pandas
