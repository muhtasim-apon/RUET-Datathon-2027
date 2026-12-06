# %% [markdown]
# # অন্বেষণ (Onneshon) · Bangla Visual Question Answering
# ### RUET CSE Fest 2K27 AI Datathon: QLoRA-fine-tuned Qwen3-VL-8B ensemble (teammate run), permutation TTA and holdout-tuned blending
#
# **Task.** Each sample has an image, a Bangla question and five Bangla options. Predict the correct letter (A–E). The metric is accuracy.
#
# **What this notebook does (end to end, in one Kaggle session on 2 × T4):**
#
# | # | Stage | Key ideas |
# |---|---|---|
# | 1 | Setup and data audit | ID, schema and image integrity checks; stratified 85/15 holdout |
# | 2 | EDA | Bangla question-type taxonomy, answer-position balance, length and format statistics |
# | 3 | Classical ML baseline | Char n-gram TF-IDF + Logistic Regression **text-only prior** (how far can you get without the image?) |
# | 4 | Hyperparameter search | **Optuna TPE** over LR, LoRA rank/alpha, image resolution and label smoothing. Two GPU workers share one study, scored on an *inner* validation split, never on the holdout |
# | 5 | Fine-tuning | **QLoRA** (4-bit NF4 base, fp16 LoRA on every language-model linear layer, vision tower frozen). The loss is a **5-way discriminative objective on the answer-letter logits**. **Option-permutation augmentation** removes position bias. Cosine schedule with warmup, gradient clipping, best-epoch checkpointing on the holdout |
# | 6 | Ensemble training | Two members (best and second-best HPO configs, different seeds) train **in parallel, one per T4** |
# | 7 | Inference | **Letter-logit scoring** (one forward pass, no text generation). **5-view cyclic option-permutation TTA**, mapped back to the original options. Time-budget guard |
# | 8 | Blending and analysis | Holdout-tuned member weights + text-prior weight; ablations (TTA views, members, prior); per-question-type accuracy; calibration |
# | 9 | Submission | Validated `submission.csv`; raw probabilities saved for cross-run ensembling |
#
# **Compliance (rulebook §3–4).** All training and inference run inside this Kaggle notebook. Internet is used only to `pip install` libraries and download the open-weight checkpoint (allowed during training/setup). No external APIs, no web search, no test labels, no ID-based rules. The model is **Qwen3.5 (Apache-2.0)**. Sources are cited at the end.
#
# > **How to run:** *Accelerator → GPU T4 × 2*, *Internet → On*, add the competition data via *Add Input*. First run once with `SMOKE_TEST = True` (≈10–15 min, tiny model, checks the whole pipeline), then set it to `False` and **Save Version → Save & Run All**. The full run takes roughly 6–9 h, inside the 12 h limit.

# %% [markdown]
# ## 0 · Configuration
# Every tunable lives here. Teammates can run the same notebook with a different `MEMBERS` setup (another seed or model) and ensemble the saved `probs_*.npz` files afterwards.

# %%
import time
NOTEBOOK_T0 = time.time()

SMOKE_TEST = False          # True → tiny model + few samples: checks the whole pipeline in ~10-15 min
TRAIN_ON_FULL = False       # True → members train on 100% of train (holdout metrics become optimistic; use only after validating)
RUN_HPO = False             # Optuna hyperparameter search before training the members (v1: off to save ~1.5 GPU-h)

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"  # teammate run: different model family for ensemble diversity (Apache-2.0)
SMOKE_MODEL_ID = "Qwen/Qwen3.5-0.8B"

SEED = 42
HOLDOUT_FRAC = 0.15
TIME_BUDGET_H = 11.3        # hard wall-clock budget for the whole notebook (Kaggle limit: 12 h)

# Default hyperparameters (used directly when RUN_HPO=False, and as the HPO baseline trial)
BASE_HP = dict(lr=1e-4, lora_r=16, lora_alpha=32, lora_dropout=0.05, max_side=560,
               label_smoothing=0.05, epochs=1, batch_size=1, grad_accum=16, warmup_frac=0.05,
               weight_decay=0.0, max_grad_norm=1.0)

HPO = dict(n_trials_per_worker=3, timeout_min=80, train_subset=700, val_subset=220, epochs=1)
TTA_VIEWS = 5               # cyclic option permutations at inference (1 = no TTA)
INFER_BATCH = 4

if SMOKE_TEST:
    MODEL_ID = SMOKE_MODEL_ID
    BASE_HP.update(epochs=1, grad_accum=4)
    HPO.update(n_trials_per_worker=1, timeout_min=10, train_subset=24, val_subset=16, epochs=1)
    TTA_VIEWS = 2
print("MODEL_ID:", MODEL_ID, "| SMOKE_TEST:", SMOKE_TEST, "| RUN_HPO:", RUN_HPO, "| TRAIN_ON_FULL:", TRAIN_ON_FULL)

# %% [markdown]
# ## 1 · Environment
# Pin `transformers==5.13.0`, the version the organizers' starter notebook validated for Qwen3.5 on T4. T4 GPUs (sm75) have **no bf16 and no FlashAttention-2**, so everything runs in **fp16 + PyTorch SDPA**.

# %%
import subprocess, sys, os
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.13.0", "peft", "bitsandbytes",
                "accelerate", "optuna"], check=True)
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch, transformers, peft
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
N_GPU = torch.cuda.device_count()
for i in range(N_GPU):
    print(f"GPU{i}:", torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1), "GiB")
assert N_GPU >= 1, "Enable a GPU accelerator (GPU T4 x2)."

# %% [markdown]
# ## 2 · Core library (`onneshon.py`)
# Written to disk so the **two GPU worker processes** (one per T4) can import it. It contains data loading, prompting, letter-logit scoring, QLoRA setup, the training loop with permutation augmentation, and TTA inference.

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
# modules that stay un-quantized and LoRA-free (vision encoder / projector / audio / head)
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
            f.seek(0)                      # first frame of GIF/WebP animations
        except Exception:
            pass
        try:
            im = ImageOps.exif_transpose(f)
        except Exception:
            im = f
        im = im.convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im


def build_text(question, options):
    opts = "\n".join(f"{l}. {o}" for l, o in zip(LETTERS, options))
    return f"{INSTRUCTION_BN}\n\nপ্রশ্ন: {question}\n\nবিকল্পসমূহ:\n{opts}"


def chat_prompt(processor, text):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    try:
        return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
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


class VLM:
    """Processor + model + letter ids; encodes (row, option-permutation) pairs and returns letter logits."""

    def __init__(self, model_id, device=None, quant4=None, adapter=None):
        from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
        # defaults: Kaggle T4 (cuda, fp16, 4-bit). Env overrides exist only for local CPU unit tests.
        device = device or os.environ.get("ONNESHON_DEVICE", "cuda:0")
        if quant4 is None:
            quant4 = os.environ.get("ONNESHON_QUANT4", "1") == "1"
        self.dtype = torch.float32 if os.environ.get("ONNESHON_FP32") == "1" else torch.float16
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"
        kw = dict(dtype=self.dtype, attn_implementation="sdpa", device_map={"": device})
        if quant4:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=SKIP_MODULES)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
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
            texts.append(chat_prompt(self.processor, build_text(row["question_bn"], opts)))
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
    n_all = sum(p.numel() for p in model.parameters())
    print(f"LoRA: {len(targets)} target linears | trainable {n_tr/1e6:.1f}M / {n_all/1e9:.2f}B params", flush=True)
    return vlm


@torch.no_grad()
def predict_views(vlm, rows, root, max_side, n_views=5, batch_size=4, deadline=None, log=print):
    """Cyclic option-permutation TTA. View k shows original option (j+k)%5 at position j.
    Returns log-probs of shape (N, V, 5) in ORIGINAL option order; V <= n_views (time guard drops views)."""
    vlm.model.eval()
    N = len(rows)
    views = []
    t_start = time.time()
    for k in range(n_views):
        if k > 0 and deadline is not None:
            per_view = (time.time() - t_start) / k
            if time.time() + per_view > deadline:
                log(f"[time-guard] stopping after {k} TTA views")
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
                raise RuntimeError("Non-finite letter scores (fp16 overflow?)")
            for b in range(len(batch)):
                out[i + b, perm] = lp[b]       # position j holds original option perm[j]
            i += len(batch)
            if (i // bs) % 100 == 0 or i == N:
                log(f"view {k+1}/{n_views}: {i}/{N} ({time.time()-t_start:.0f}s)")
        views.append(out)
    return np.stack(views, axis=1)


def accuracy(rows, logp):
    y = np.array([LETTERS.index(r["answer"]) for r in rows])
    return float((logp.argmax(-1) == y).mean())


def train_lora(vlm, train_rows, root, hp, val_rows=None, save_dir=None, deadline=None, seed=42, log=print):
    """5-way discriminative fine-tuning on answer-letter logits with option-permutation augmentation."""
    from transformers import get_cosine_schedule_with_warmup
    rng = np.random.default_rng(seed)
    model = vlm.model
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])
    bs, accum = hp["batch_size"], hp["grad_accum"]
    steps_per_epoch = math.ceil(len(train_rows) / (bs * accum))
    total = steps_per_epoch * hp["epochs"]
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(hp["warmup_frac"] * total)), total)
    use_amp = vlm.dtype == torch.float16 and str(vlm.device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, best_acc, step, t0 = [], -1.0, 0, time.time()
    stop = False
    for epoch in range(hp["epochs"]):
        model.train()
        order = rng.permutation(len(train_rows))
        run_loss, run_n, micro = 0.0, 0, 0
        for i in range(0, len(order), bs):
            batch = [train_rows[j] for j in order[i:i + bs]]
            perms, labels = [], []
            for r in batch:
                p = list(rng.permutation(5))
                perms.append(p)
                labels.append(p.index(LETTERS.index(r["answer"])))
            enc = vlm.encode(batch, perms, root, hp["max_side"])
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = vlm.letter_logits(enc)
            loss = F.cross_entropy(logits.float(), torch.tensor(labels, device=logits.device),
                                   label_smoothing=hp["label_smoothing"])
            if not torch.isfinite(loss):
                log("non-finite loss, skipping micro-batch"); opt.zero_grad(set_to_none=True); continue
            scaler.scale(loss / accum).backward()
            run_loss += loss.item() * len(batch); run_n += len(batch); micro += 1
            if micro % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, hp["max_grad_norm"])
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
                if step % 10 == 0:
                    log(f"ep {epoch+1} step {step}/{total} loss {run_loss/max(run_n,1):.4f} "
                        f"lr {sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)")
            if deadline is not None and time.time() > deadline:
                log("[time-guard] training deadline reached"); stop = True; break
        rec = {"epoch": epoch + 1, "train_loss": run_loss / max(run_n, 1), "minutes": (time.time() - t0) / 60}
        if val_rows:
            lp = predict_views(vlm, val_rows, root, hp["max_side"], n_views=1, batch_size=4, log=lambda *a: None)[:, 0]
            y = np.array([LETTERS.index(r["answer"]) for r in val_rows])
            rec["val_acc"] = float((lp.argmax(-1) == y).mean())
            rec["val_nll"] = float(-lp[np.arange(len(y)), y].mean())
        history.append(rec); log(f"EPOCH {rec}")
        improved = (not val_rows) or rec["val_acc"] > best_acc
        if improved:
            best_acc = rec.get("val_acc", best_acc)
            if save_dir:
                vlm.model.save_pretrained(save_dir); log(f"saved adapter -> {save_dir}")
        if stop:
            break
    return history
'''
with open("onneshon.py", "w", encoding="utf-8") as f:
    f.write(ONNESHON_SRC)
print("wrote onneshon.py", len(ONNESHON_SRC), "chars")

# %% [markdown]
# ## 3 · Load data and audit integrity
# The same checks as the starter notebook: unique IDs, no train/test overlap, five options each, every image present.

# %%
import json, csv, random, re, math, collections
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
import onneshon as on

INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
roots = [p.parent for p in INPUT.rglob("sample_submission.csv")
         if (p.parent / "train.jsonl").is_file() and (p.parent / "test.jsonl").is_file()]
assert len(roots) >= 1, "Attach the competition data under Add Input."
DATA = roots[0]
train_rows = on.load_jsonl(DATA / "train.jsonl")
test_rows = on.load_jsonl(DATA / "test.jsonl")
with open(DATA / "sample_submission.csv", newline="", encoding="utf-8-sig") as fh:
    submission_ids = [r["id"] for r in csv.DictReader(fh)]

test_by_id = {r["id"]: r for r in test_rows}
assert len(test_by_id) == len(test_rows) and set(submission_ids) == set(test_by_id)
assert not ({r["id"] for r in train_rows} & set(test_by_id))
for split, rows in (("train", train_rows), ("test", test_rows)):
    for r in rows:
        assert len(r["options_bn"]) == 5 and (DATA / r["image"]).is_file(), r["id"]
assert all(r["answer"] in on.LETTERS for r in train_rows)
print(f"train {len(train_rows):,} | test {len(test_rows):,} | data root {DATA}")

# %% [markdown]
# ## 4 · Exploratory data analysis
# **Question-type taxonomy.** Bangla interrogatives (কোন, কী, কত, কোথায়, কে, কেন, কখন, কীভাবে) roughly separate *recognition* ("which species/district?"), *activity* ("what is he doing?"), *counting* and *cultural-knowledge* questions. We use this for stratification-aware analysis and per-type error analysis.

# %%
QTYPES = [("কীভাবে", "how"), ("কিভাবে", "how"), ("কেন", "why"), ("কখন", "when"), ("কোথায়", "where"),
          ("কত", "how-many/much"), ("কোন", "which"), ("কারা", "who"), ("কে ", "who"), ("কী", "what"), ("কি", "what")]

def qtype(q):
    q = q + " "
    for kw, name in QTYPES:
        if kw in q:
            return name
    return "other"

def frame(rows):
    df = pd.DataFrame(rows)
    df["qtype"] = df.question_bn.map(qtype)
    df["q_len"] = df.question_bn.str.len()
    df["opt_len_mean"] = df.options_bn.map(lambda o: np.mean([len(x) for x in o]))
    df["ext"] = df.image.str.rsplit(".", n=1).str[-1].str.lower()
    return df

tr_df, te_df = frame(train_rows), frame(test_rows)
fig, ax = plt.subplots(1, 4, figsize=(20, 4))
tr_df.answer.value_counts().sort_index().plot.bar(ax=ax[0], title="Train answer-letter distribution")
pd.concat([tr_df.qtype.value_counts(normalize=True).rename("train"),
           te_df.qtype.value_counts(normalize=True).rename("test")], axis=1).plot.bar(ax=ax[1], title="Question type (train vs test)")
ax[2].hist([tr_df.q_len, te_df.q_len], bins=40, label=["train", "test"]); ax[2].set_title("Question length (chars)"); ax[2].legend()
ax[3].hist([tr_df.opt_len_mean, te_df.opt_len_mean], bins=40, label=["train", "test"]); ax[3].set_title("Mean option length"); ax[3].legend()
plt.tight_layout(); plt.show()
longest = tr_df.apply(lambda r: "ABCDE"[int(np.argmax([len(o) for o in r.options_bn]))] == r.answer, axis=1).mean()
print(f"Answer = longest option in {longest:.1%} of train (chance 20%): option length is not a strong shortcut.")
display(pd.concat([tr_df.ext.value_counts().rename("train"), te_df.ext.value_counts().rename("test")], axis=1).fillna(0).astype(int))

# %%
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for ax_, r in zip(axes.ravel(), random.Random(SEED).sample(train_rows, 8)):
    ax_.imshow(on.load_image(DATA, r["image"], 384)); ax_.axis("off")
    ax_.set_title(f"{r['id']} · ans {r['answer']} · {qtype(r['question_bn'])}", fontsize=9)
plt.tight_layout(); plt.show()
print("(Bangla text is printed below because matplotlib's default font has no Bangla glyphs.)")
for r in random.Random(SEED).sample(train_rows, 3):
    print(r["id"], r["question_bn"], "|", " / ".join(r["options_bn"]), "| ans", r["answer"])

# %% [markdown]
# ## 5 · Validation design
# * **Holdout (15%)**: stratified by *answer letter × question type*. Used only for epoch selection, ensemble weights and reported metrics.
# * **Inner HPO split**: drawn from the remaining 85%, so hyperparameter search never sees the holdout and the holdout estimate stays unbiased.

# %%
from sklearn.model_selection import train_test_split
strata = [f"{r['answer']}_{qtype(r['question_bn'])}" for r in train_rows]
cnt = collections.Counter(strata)
strata = [s if cnt[s] >= 8 else s.split("_")[0] + "_rare" for s in strata]     # pool rare (letter, type) cells
cnt = collections.Counter(strata)
strata = [s if cnt[s] >= 2 else max(cnt, key=cnt.get) for s in strata]
idx_tr, idx_ho = train_test_split(np.arange(len(train_rows)), test_size=HOLDOUT_FRAC, random_state=SEED, stratify=strata)
fit_rows = [train_rows[i] for i in idx_tr]
holdout_rows = [train_rows[i] for i in idx_ho]
rng_h = random.Random(SEED)
_pool = fit_rows[:]; rng_h.shuffle(_pool)
hpo_val_rows = _pool[:HPO["val_subset"]]
hpo_train_rows = _pool[HPO["val_subset"]:HPO["val_subset"] + HPO["train_subset"]]
member_train_rows = train_rows if TRAIN_ON_FULL else fit_rows

if SMOKE_TEST:
    member_train_rows, holdout_rows = member_train_rows[:32], holdout_rows[:24]
    test_rows_run = [test_by_id[i] for i in submission_ids][:20]
else:
    test_rows_run = [test_by_id[i] for i in submission_ids]
_ho_set = set(idx_ho.tolist())
pd.DataFrame({"id": [r["id"] for r in train_rows],
              "split": ["holdout" if i in _ho_set else "fit" for i in range(len(train_rows))]}).to_csv(OUT / "split.csv", index=False)
print(f"fit {len(fit_rows)} | holdout {len(holdout_rows)} | HPO train {len(hpo_train_rows)} / val {len(hpo_val_rows)} | member train {len(member_train_rows)}")

# %% [markdown]
# ## 6 · Classical ML baseline: text-only prior
# A **char n-gram (2–5) TF-IDF + Logistic Regression** scores each (question, option) pair *without looking at the image*. It tells us how much signal is in the language alone (answer-prior biases, option style), and its log-probabilities become a weak extra feature for the final blend. Its weight is tuned on the holdout and is often ~0, which is itself a useful finding for the paper.

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack

def pair_texts(rows):
    q = [r["question_bn"] for r in rows for _ in range(5)]
    o = [opt for r in rows for opt in r["options_bn"]]
    return q, o

q_tr, o_tr = pair_texts(member_train_rows)
y_tr = np.array([int(on.LETTERS[k] == r["answer"]) for r in member_train_rows for k in range(5)])
vec_o = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200000).fit(o_tr)
vec_qo = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True, max_features=200000).fit(
    [a + " || " + b for a, b in zip(q_tr, o_tr)])

def pair_feats(rows):
    q, o = pair_texts(rows)
    return hstack([vec_o.transform(o), vec_qo.transform([a + " || " + b for a, b in zip(q, o)])]).tocsr()

text_clf = LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced").fit(pair_feats(member_train_rows), y_tr)

def text_prior(rows):
    s = text_clf.decision_function(pair_feats(rows)).reshape(-1, 5)
    s = s - s.max(1, keepdims=True)
    return s - np.log(np.exp(s).sum(1, keepdims=True))        # log-softmax over the 5 options

prior_ho, prior_te = text_prior(holdout_rows), text_prior(test_rows_run)
print(f"Text-only prior holdout accuracy: {on.accuracy(holdout_rows, prior_ho):.4f} (chance = 0.20)")

# %% [markdown]
# ## 7 · GPU worker orchestration
# Each worker is an independent Python process pinned to one T4 (`CUDA_VISIBLE_DEVICES`). The checkpoint is downloaded **once** beforehand so the workers don't race on the cache. Logs stream to files, and the notebook prints a heartbeat.

# %%
from huggingface_hub import snapshot_download
try:                                   # optional: an HF token in Kaggle Secrets avoids anonymous rate limits (HTTP 429)
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("using HF_TOKEN from Kaggle Secrets")
except Exception:
    pass
t = time.time()
for attempt in range(8):
    try:
        snapshot_download(MODEL_ID, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"])
        break
    except Exception as e:
        print(f"download attempt {attempt+1} failed: {str(e)[:150]}"); time.sleep(min(30 * (attempt + 1), 180))
else:
    raise RuntimeError("Could not download the checkpoint")
print(f"checkpoint ready in {time.time()-t:.0f}s")

json.dump({"data": str(DATA), "model_id": MODEL_ID, "seed": SEED,
           "hpo_train": [r["id"] for r in hpo_train_rows], "hpo_val": [r["id"] for r in hpo_val_rows],
           "member_train": [r["id"] for r in member_train_rows], "holdout": [r["id"] for r in holdout_rows],
           "test": [r["id"] for r in test_rows_run]}, open("run_cfg.json", "w"))

WORKER_SRC = r'''
import json, sys, time, os, gc, traceback
import numpy as np, torch
import onneshon as on

task = json.load(open(sys.argv[1]))
cfg = json.load(open("run_cfg.json"))
by_id = {r["id"]: r for r in on.load_jsonl(os.path.join(cfg["data"], "train.jsonl")) + on.load_jsonl(os.path.join(cfg["data"], "test.jsonl"))}
rows = lambda key: [by_id[i] for i in cfg[key]]
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

if task["kind"] == "hpo":
    import optuna
    vlm_base = on.VLM(cfg["model_id"])
    tr, va = rows("hpo_train"), rows("hpo_val")
    def objective(trial):
        global vlm_base
        hp = dict(task["base_hp"])
        hp["lr"] = trial.suggest_float("lr", 3e-5, 3e-4, log=True)
        hp["lora_r"] = trial.suggest_categorical("lora_r", [8, 16, 32])
        hp["lora_alpha"] = hp["lora_r"] * trial.suggest_categorical("alpha_mult", [1, 2])
        hp["max_side"] = trial.suggest_categorical("max_side", [448, 560, 672])
        hp["label_smoothing"] = trial.suggest_categorical("label_smoothing", [0.0, 0.05, 0.1])
        hp["epochs"] = task["epochs"]
        on.seed_all(cfg["seed"] + trial.number)
        try:
            vlm = on.add_lora(vlm_base, hp["lora_r"], hp["lora_alpha"], hp["lora_dropout"])
        except Exception:
            log("re-using base failed, reloading:", traceback.format_exc()[-500:])
            del vlm_base; gc.collect(); torch.cuda.empty_cache()
            vlm_base = on.VLM(cfg["model_id"])
            vlm = on.add_lora(vlm_base, hp["lora_r"], hp["lora_alpha"], hp["lora_dropout"])
        try:
            hist = on.train_lora(vlm, tr, cfg["data"], hp, val_rows=va, save_dir=None, seed=cfg["seed"] + trial.number, log=log)
        finally:
            vlm_base.model = vlm.model.unload()      # strip LoRA -> reuse the quantized base for the next trial
            gc.collect(); torch.cuda.empty_cache()
        trial.set_user_attr("val_acc", hist[-1]["val_acc"])
        log(f"TRIAL {trial.number} hp={trial.params} acc={hist[-1]['val_acc']:.4f} nll={hist[-1]['val_nll']:.4f}")
        return hist[-1]["val_nll"]
    study = optuna.load_study(study_name="onneshon", storage=task["storage"])
    study.optimize(objective, n_trials=task["n_trials"], timeout=task["timeout_s"], catch=(torch.cuda.OutOfMemoryError,))

elif task["kind"] == "member":
    hp = task["hp"]
    on.seed_all(task["seed"])
    vlm = on.VLM(cfg["model_id"])
    vlm = on.add_lora(vlm, hp["lora_r"], hp["lora_alpha"], hp["lora_dropout"])
    out = task["out_dir"]; os.makedirs(out, exist_ok=True)
    hist = on.train_lora(vlm, rows("member_train"), cfg["data"], hp, val_rows=rows("holdout"), save_dir=out + "/adapter",
                         deadline=task["train_deadline"], seed=task["seed"], log=log)
    json.dump({"hp": hp, "seed": task["seed"], "history": hist}, open(out + "/train_log.json", "w"), indent=1)
    del vlm; gc.collect(); torch.cuda.empty_cache()
    # reload best checkpoint and run TTA inference on holdout + test
    vlm = on.VLM(cfg["model_id"], adapter=out + "/adapter")
    t = time.time()
    ho = on.predict_views(vlm, rows("holdout"), cfg["data"], hp["max_side"], n_views=task["tta_views"],
                          batch_size=task["infer_batch"], log=log)
    log(f"holdout TTA done in {time.time()-t:.0f}s; acc 1-view {on.accuracy(rows('holdout'), ho[:,0]):.4f} "
        f"| {ho.shape[1]}-view {on.accuracy(rows('holdout'), ho.mean(1)):.4f}")
    te = on.predict_views(vlm, rows("test"), cfg["data"], hp["max_side"], n_views=min(task["tta_views"], ho.shape[1]),
                          batch_size=task["infer_batch"], deadline=task["infer_deadline"], log=log)
    np.savez_compressed(out + "/probs.npz", holdout=ho, test=te, holdout_ids=np.array(cfg["holdout"]), test_ids=np.array(cfg["test"]))
    log("MEMBER DONE")
'''
open("worker.py", "w", encoding="utf-8").write(WORKER_SRC)

def run_workers(tasks, names, heartbeat_s=300):
    procs = []
    for gpu, (task, name) in enumerate(zip(tasks, names)):
        json.dump(task, open(f"task_{name}.json", "w"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu % max(N_GPU, 1)))
        logf = open(f"log_{name}.txt", "w")
        procs.append((name, subprocess.Popen([sys.executable, "worker.py", f"task_{name}.json"], env=env, stdout=logf, stderr=subprocess.STDOUT), logf))
        if N_GPU == 1:          # single GPU: run sequentially
            procs[-1][1].wait()
    last = time.time()
    while any(p.poll() is None for _, p, _ in procs):
        time.sleep(15)
        if time.time() - last > heartbeat_s:
            last = time.time()
            for name, p, _ in procs:
                tail = open(f"log_{name}.txt", encoding="utf-8", errors="ignore").read().strip().splitlines()[-1:] or [""]
                print(f"[{(time.time()-NOTEBOOK_T0)/3600:.2f}h] {name}: {tail[0][:200]}", flush=True)
    for name, p, logf in procs:
        logf.close()
        if p.returncode != 0:
            print(open(f"log_{name}.txt", encoding="utf-8", errors="ignore").read()[-6000:])
            raise RuntimeError(f"worker {name} failed (exit {p.returncode})")
    print("all workers finished at", f"{(time.time()-NOTEBOOK_T0)/3600:.2f}h")

# %% [markdown]
# ## 8 · Hyperparameter optimisation (Optuna TPE, 2 parallel GPU workers)
# Short proxy runs (1 epoch on ~700 fit samples) are scored by **log-loss on the inner validation split** (smoother than accuracy on ~220 samples). The search space covers learning rate, LoRA rank and alpha multiplier, image resolution (visual-token budget) and label smoothing. The first trial is the hand-set baseline, so the search can only improve on it. *Honest note:* with a 12 h budget for a 9B VLM this is a small search (≈6 trials). The trial table is saved for the paper.

# %%
import optuna
STORAGE = f"sqlite:///{OUT}/hpo.db"
best_hp, second_hp = dict(BASE_HP), dict(BASE_HP, lr=2e-4, lora_r=32, lora_alpha=64, max_side=672)
if RUN_HPO:
    study = optuna.create_study(study_name="onneshon", storage=STORAGE, direction="minimize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=3))
    study.enqueue_trial({"lr": BASE_HP["lr"], "lora_r": BASE_HP["lora_r"], "alpha_mult": 2,
                         "max_side": BASE_HP["max_side"], "label_smoothing": BASE_HP["label_smoothing"]})
    hpo_task = lambda w: {"kind": "hpo", "worker": w, "storage": STORAGE, "n_trials": HPO["n_trials_per_worker"],
                          "timeout_s": HPO["timeout_min"] * 60, "epochs": HPO["epochs"], "base_hp": BASE_HP}
    n_w = min(2, N_GPU)
    run_workers([hpo_task(w) for w in range(n_w)], [f"hpo{w}" for w in range(n_w)])
    study = optuna.load_study(study_name="onneshon", storage=STORAGE)
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state", "duration"))
    trials.to_csv(OUT / "hpo_trials.csv", index=False); display(trials.sort_values("value"))
    done = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: t.value)
    def to_hp(p):
        return dict(BASE_HP, lr=p["lr"], lora_r=p["lora_r"], lora_alpha=p["lora_r"] * p["alpha_mult"],
                    max_side=p["max_side"], label_smoothing=p["label_smoothing"])
    if done:
        best_hp = to_hp(done[0].params)
        if len(done) > 1:
            second_hp = to_hp(done[1].params)
print("member A hp:", best_hp); print("member B hp:", second_hp)

# %% [markdown]
# ## 9 · Train the ensemble members (one per T4, in parallel), then TTA inference
# * **Member A**: best HPO config, seed 42. **Member B**: second-best config, seed 7, for diversity.
# * Each epoch is evaluated on the holdout, and the best adapter is kept (early-stopping style checkpoint selection).
# * The time guard stops training at ~62% of the budget, so inference always has room. Inference drops TTA views if it would overrun.

# %%
elapsed = time.time() - NOTEBOOK_T0
budget_end = NOTEBOOK_T0 + TIME_BUDGET_H * 3600
train_deadline = time.time() + 0.62 * (budget_end - time.time())
infer_deadline = budget_end - 15 * 60
member_specs = [("A", best_hp, SEED), ("B", second_hp, 7)][:max(1, min(2, N_GPU))]
tasks = [{"kind": "member", "hp": hp, "seed": s, "out_dir": str(OUT / f"member_{n}"), "tta_views": TTA_VIEWS,
          "infer_batch": INFER_BATCH, "train_deadline": train_deadline, "infer_deadline": infer_deadline}
         for n, hp, s in member_specs]
print(f"elapsed {elapsed/3600:.2f}h | train until +{(train_deadline-time.time())/3600:.2f}h | infer until +{(infer_deadline-time.time())/3600:.2f}h")
run_workers(tasks, [f"member_{n}" for n, _, _ in member_specs])

# %% [markdown]
# ## 10 · Results, ablations and holdout-tuned blending
# The blend score for option *k* is $\sum_m w_m \cdot \overline{\log p_m(k)} + \alpha \cdot \log p_{text}(k)$, where $\overline{\log p}$ is averaged over TTA views. $w$ and $\alpha$ are chosen on the holdout by **log-loss** (smoother and less overfit-prone than accuracy on ~450 samples).

# %%
members = {}
for n, _, _ in member_specs:
    z = np.load(OUT / f"member_{n}" / "probs.npz")
    members[n] = {"ho": z["holdout"], "te": z["test"]}
    hist = json.load(open(OUT / f"member_{n}" / "train_log.json"))["history"]
    display(pd.DataFrame(hist).assign(member=n))

y_ho = np.array([on.LETTERS.index(r["answer"]) for r in holdout_rows])
def nll(lp):
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    return float(-lp[np.arange(len(y_ho)), y_ho].mean())
acc = lambda lp: float((lp.argmax(1) == y_ho).mean())

rows_ = [{"setting": "text-only prior (TF-IDF + LR)", "holdout_acc": acc(prior_ho)}]
for n, m in members.items():
    V = m["ho"].shape[1]
    rows_.append({"setting": f"member {n} · 1 view (no TTA)", "holdout_acc": acc(m["ho"][:, 0])})
    if V >= 3: rows_.append({"setting": f"member {n} · 3-view TTA", "holdout_acc": acc(m["ho"][:, :3].mean(1))})
    rows_.append({"setting": f"member {n} · {V}-view TTA", "holdout_acc": acc(m["ho"].mean(1))})

names = list(members)
V_te = min(m["te"].shape[1] for m in members.values())       # use the same #views on holdout as achieved on test
ho_mean = {n: members[n]["ho"][:, :V_te].mean(1) for n in names}
te_mean = {n: members[n]["te"][:, :V_te].mean(1) for n in names}
best = (np.inf, None)
grid_w = np.round(np.arange(0, 1.01, 0.1), 2) if len(names) == 2 else [1.0]
for w in grid_w:
    ws = {names[0]: w, names[-1]: 1 - w} if len(names) == 2 else {names[0]: 1.0}
    base = sum(ws[n] * ho_mean[n] for n in names)
    for a in [0.0, 0.05, 0.1, 0.2, 0.3]:
        s = base + a * prior_ho
        score = nll(s)
        if score < best[0]:
            best = (score, (ws, a))
ws, alpha = best[1]
if TRAIN_ON_FULL:          # holdout was seen in training -> fall back to an un-tuned blend
    ws, alpha = {n: 1 / len(names) for n in names}, 0.0
ens_ho = sum(ws[n] * ho_mean[n] for n in names) + alpha * prior_ho
rows_.append({"setting": f"equal-weight ensemble · {V_te}-view TTA", "holdout_acc": acc(sum(ho_mean.values()) / len(names))})
rows_.append({"setting": f"tuned blend w={ws} α={alpha}", "holdout_acc": acc(ens_ho)})
ablation = pd.DataFrame(rows_); ablation.to_csv(OUT / "ablation_holdout.csv", index=False); display(ablation)

# %%
ho_df = frame(holdout_rows).assign(pred=[on.LETTERS[i] for i in ens_ho.argmax(1)])
ho_df["correct"] = ho_df.pred == ho_df.answer
per_type = ho_df.groupby("qtype").correct.agg(["mean", "count"]).sort_values("count", ascending=False)
display(per_type.rename(columns={"mean": "holdout_acc"}))
p = np.exp(ens_ho - np.log(np.exp(ens_ho).sum(1, keepdims=True)))
conf = p.max(1); bins = np.linspace(0.2, 1, 9); idx = np.digitize(conf, bins)
calib = pd.DataFrame({"bin": idx, "conf": conf, "correct": ho_df.correct.values}).groupby("bin").agg(conf=("conf", "mean"), acc=("correct", "mean"), n=("conf", "size"))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].plot(calib.conf, calib.acc, "o-"); ax[0].set_title("Reliability (holdout)"); ax[0].set_xlabel("confidence"); ax[0].set_ylabel("accuracy")
pd.crosstab(ho_df.answer, ho_df.pred).plot.bar(ax=ax[1], title="Confusion: true letter vs predicted")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 11 · Submission
# The tuned blend is applied to the test probabilities. The file is validated (all IDs, sample-submission order, letters A–E). Raw per-member, per-view test log-probabilities are saved (`probs_test_members.npz`) so teammates' runs can be **ensembled across notebooks** later.

# %%
ens_te = sum(ws[n] * te_mean[n] for n in names) + alpha * prior_te
pred = {r["id"]: on.LETTERS[i] for r, i in zip(test_rows_run, ens_te.argmax(1))}
np.savez_compressed(OUT / "probs_test_members.npz", ids=np.array([r["id"] for r in test_rows_run]),
                    prior=prior_te, **{f"member_{n}": members[n]["te"] for n in names})
if not SMOKE_TEST:
    sub = pd.DataFrame({"id": submission_ids, "answer": [pred[i] for i in submission_ids]})
    assert len(sub) == len(test_rows) and sub.answer.isin(list(on.LETTERS)).all() and sub.id.tolist() == submission_ids
    sub.to_csv(OUT / "submission.csv", index=False)
    print(sub.answer.value_counts(normalize=True).sort_index().round(3).to_dict())
    display(sub.head())
else:
    print("SMOKE_TEST finished: the pipeline works end to end. Set SMOKE_TEST = False and run the full version.")
print(f"Total runtime {(time.time()-NOTEBOOK_T0)/3600:.2f} h")

# %% [markdown]
# ## 12 · Notes for the paper / onsite final
# * **Why letter-logit scoring?** One forward pass per view, deterministic, and it gives probabilities for ensembling and calibration. Training uses exactly the same 5-way objective, so train and test conditions match.
# * **Why permutation augmentation + cyclic TTA?** VLMs have measurable answer-position bias. Training on random option orders and averaging over 5 cyclic orders (each option visits every slot once) cancels it.
# * **Hidden test (≤10k samples, 12 h, offline):** reuse `onneshon.py` with the saved `member_*/adapter` folders and the base checkpoint attached as Kaggle inputs. The time guard in `predict_views` adapts the number of TTA views to the budget.
# * **Possible extensions (documented evolution):** a second model family (e.g., Gemma 4 12B, Apache-2.0) as an extra member, refitting on 100% of train (`TRAIN_ON_FULL=True`), higher image resolution for OCR-heavy questions, an offline RAG cultural glossary.
#
# ### References
# * Qwen Team, *Qwen3.5* (Apache-2.0), https://huggingface.co/Qwen/Qwen3.5-9B
# * Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021. Dettmers et al., *QLoRA*, 2023.
# * Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019.
# * Zheng et al., *Large Language Models Are Not Robust Multiple Choice Selectors* (option-position bias), ICLR 2024.
# * Libraries: PyTorch, Hugging Face Transformers / PEFT / Accelerate, bitsandbytes, scikit-learn, pandas, matplotlib.
# * Competition data © RUET CSE Fest 2K27 organizers, used only for this competition.
