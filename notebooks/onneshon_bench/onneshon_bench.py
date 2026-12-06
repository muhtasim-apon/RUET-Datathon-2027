# %% [markdown]
# # Onneshon: model speed and zero-shot benchmark (Qwen3.5-9B vs Qwen3-VL-8B, 4-bit, T4)
# Both models run in parallel, one per T4. Measures zero-shot holdout accuracy, inference s/sample and QLoRA train s/sample.

# %%
import subprocess, sys, os, json, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.13.0", "peft", "bitsandbytes", "accelerate"], check=True)
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
LIB = r'''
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
open("onneshon.py", "w", encoding="utf-8").write(LIB)

# %%
from pathlib import Path
import numpy as np, random
from huggingface_hub import snapshot_download
DATA = [p.parent for p in Path("/kaggle/input").rglob("sample_submission.csv") if (p.parent / "train.jsonl").is_file()][0]
MODELS = ["Qwen/Qwen3.5-9B", "Qwen/Qwen3-VL-8B-Instruct"]
for m in MODELS:
    for a in range(8):
        try:
            snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]); break
        except Exception as e:
            print("retry", m, str(e)[:120]); time.sleep(30 * (a + 1))
print("downloaded")

WORKER = r"""
import json, sys, time, gc, os
import numpy as np, torch
import onneshon as on
mid, data, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows = on.load_jsonl(os.path.join(data, "train.jsonl"))
rng = np.random.default_rng(0); idx = rng.permutation(len(rows))
ho = [rows[i] for i in idx[:300]]; tr = [rows[i] for i in idx[300:340]]
res = {"model": mid}
t = time.time(); vlm = on.VLM(mid); res["load_s"] = time.time() - t
print("loaded", mid, res["load_s"], torch.cuda.memory_allocated() / 2**30, flush=True)
for side in [560]:
    t = time.time()
    lp = on.predict_views(vlm, ho, data, side, n_views=1, batch_size=4)[:, 0]
    res[f"zs_acc_{side}"] = on.accuracy(ho, lp); res[f"infer_s_per_sample_{side}"] = (time.time() - t) / len(ho)
    print(res, flush=True)
res["peak_mem_infer_gb"] = torch.cuda.max_memory_allocated() / 2**30
vlm = on.add_lora(vlm, 16, 32, 0.05)
hp = dict(lr=1e-4, label_smoothing=0.05, epochs=1, batch_size=1, grad_accum=8, warmup_frac=0.05, weight_decay=0.0, max_grad_norm=1.0, max_side=560)
torch.cuda.reset_peak_memory_stats(); t = time.time()
on.train_lora(vlm, tr, data, hp, val_rows=None, save_dir=None)
res["train_s_per_sample"] = (time.time() - t) / len(tr); res["peak_mem_train_gb"] = torch.cuda.max_memory_allocated() / 2**30
print("RESULT", json.dumps(res), flush=True)
json.dump(res, open(out, "w"))
"""
open("bench_worker.py", "w").write(WORKER)
procs = []
for g, m in enumerate(MODELS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
    procs.append(subprocess.Popen([sys.executable, "bench_worker.py", m, str(DATA), f"bench_{g}.json"], env=env,
                                  stdout=open(f"bench_log_{g}.txt", "w"), stderr=subprocess.STDOUT))
for p in procs: p.wait()
for g in range(len(MODELS)):
    print(open(f"bench_log_{g}.txt").read()[-3000:])
