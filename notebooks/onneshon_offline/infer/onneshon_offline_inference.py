# %% [markdown]
# # অন্বেষণ (Onneshon) · Offline inference
# ### RUET CSE Fest 2K27 AI Datathon: the complete prediction pipeline in one session, internet **off**
#
# | Step | Model | Licence |
# |---|---|---|
# | 1 | `google/gemma-4-31B-it`, 4-bit NF4, + our LoRA adapter | Apache-2.0 |
# | 2 | `Qwen/Qwen3.5-9B`, fp16, + our three LoRA adapters, one after another | Apache-2.0 |
# | 3 | Text prior: character TF-IDF + logistic regression, trained on our fit rows | scikit-learn, BSD-3 |
# | 4 | Frozen blend: a₁·log p(Gemma) + a₂·log p(mean of the three Qwen runs) + α·log p(text prior) | – |
#
# Every model only reads the question, the five options and the image. No sample IDs, no saved predictions and no network are used. Nothing is trained here.
#
# **Inputs:** competition data · Kaggle Model `google/gemma-4` (31b-it) · notebook outputs `onneshon-package-1` and `onneshon-package-2` (weights, adapters, wheels, blend; every file is listed with its SHA-256 and source in the manifests).
#
# **Settings:** GPU T4 x2, Internet off. Expected time: about 10 h for the 3,947 test questions.
#
# **Built with:** PyTorch, transformers, peft, bitsandbytes, accelerate, scikit-learn, NumPy, pandas, Pillow. LoRA: Hu et al. 2021. QLoRA / NF4: Dettmers et al. 2023.

# %%
import time
T0 = time.time()
SMOKE_TEST = True       # True: first 40 questions only (about 25 min), no submission.csv. False: the real run.
SMOKE_N = 40
SESSION_END_H = 11.6    # a model pass that would end after this is skipped, so the session always finishes within 12 h

import json, os, subprocess, sys
from pathlib import Path
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

def one(pattern, what):
    hits = [p for p in INPUT.rglob(pattern)]
    assert hits, f"Missing input: {what}. Use Add Input to attach it."
    return min(hits, key=lambda p: len(str(p)))
PKG1 = one("manifest_part1.json", "output of onneshon-package-1").parent
PKG2 = one("manifest_part2.json", "output of onneshon-package-2").parent
DATA = one("test.jsonl", "competition data").parent
GEMMA = next((p.parent for p in sorted(INPUT.rglob("config.json"), key=lambda p: len(str(p))) if "gemma-4-31b-it" in str(p).lower()), None)
assert GEMMA, "Missing input: Kaggle Model google/gemma-4, variation gemma-4-31b-it"
print("data", DATA, "| gemma", GEMMA, "| packages", PKG1, PKG2)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(PKG2 / "wheels"),
                "transformers==5.13.0", "peft==0.22.0", "bitsandbytes"], check=True)

# the Qwen weights are stored in two packages: join them in one folder with links (no copy)
QWEN = Path("/tmp/qwen35_9b"); QWEN.mkdir(exist_ok=True)
for part in (PKG1, PKG2):
    for f in (part / "qwen35_9b").iterdir():
        if f.is_file() and not (QWEN / f.name).exists():
            (QWEN / f.name).symlink_to(f)
need = set(json.load(open(QWEN / "model.safetensors.index.json"))["weight_map"].values())
assert need <= {f.name for f in QWEN.iterdir()}, f"Qwen weights incomplete: {need - {f.name for f in QWEN.iterdir()}}"
for m in (PKG1 / "manifest_part1.json", PKG2 / "manifest_part2.json"):     # sizes of every packaged file must match the manifest
    for name, meta in json.load(open(m))["files"].items():
        assert (m.parent / name).stat().st_size == meta["bytes"], f"damaged file: {name}"
print(f"setup done at {(time.time() - T0) / 60:.1f} min")

# %% [markdown]
# ## Scoring worker
# The same prompt, image handling, letter scoring and batch size as in the four training notebooks. Each base model runs in its own process, so its GPU memory is fully released before the next one starts. Progress is saved every 100 questions and a restarted worker continues from there.

# %%
WORKER = r'''
import gc, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageOps
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

job = json.load(open(sys.argv[1])); DATA, WORK = job["data"], Path(job["work"])
LETTERS, MAX_SIDE, DTYPE = "ABCDE", 1280, torch.float16
recs = [json.loads(l) for l in open(f"{DATA}/test.jsonl", encoding="utf-8") if l.strip()][: job["limit"]]
ids = [r["id"] for r in recs]

def load_image(rel):
    im = Image.open(os.path.join(DATA, rel))
    try: im.seek(0)              # gif -> first frame
    except Exception: pass
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max(im.size) > MAX_SIDE:
        s = MAX_SIDE / max(im.size); im = im.resize((round(im.width*s), round(im.height*s)), Image.BICUBIC)
    if min(im.size) < 56:        # some processors reject tiny images
        s = 56 / min(im.size); im = im.resize((round(im.width*s), round(im.height*s)), Image.BICUBIC)
    return im

def make_prompt(q, opts):
    lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
    return ("You are an expert on Bangladesh: its culture, history, places, food, festivals, people, "
            "politics and the Bangla language. Look at the image carefully. If the question is about "
            "written text, read the Bangla text in the image exactly.\n\n"
            f"প্রশ্ন: {q}\n\nবিকল্পসমূহ:\n{lines}\n\n"
            "Answer with only the letter (A, B, C, D or E) of the correct option.")

def letter_token_ids(tok):
    out = []
    for L in LETTERS:
        c = set()
        for s in (L, " " + L):
            t = tok.encode(s, add_special_tokens=False)
            if len(t) == 1: c.add(t[0])
        assert c, f"no single-token id for {L}"
        out.append(sorted(c))
    return out

def fix_tied_embeddings(model):
    emb, head = model.get_input_embeddings(), model.get_output_embeddings()
    if emb is None or head is None or getattr(head, "weight", None) is None: return
    if head.weight.data_ptr() != emb.weight.data_ptr(): return
    hook = getattr(emb, "_hf_hook", None)
    target = torch.device(getattr(hook, "execution_device", None) or "cuda:0")
    if emb.weight.device == target: return
    from accelerate.hooks import remove_hook_from_module, add_hook_to_module, AlignDevicesHook
    remove_hook_from_module(head); head.to(target); emb.to(target)
    add_hook_to_module(head, AlignDevicesHook(execution_device=target, io_same_device=True))
    print("tied embeddings moved to", target)

def encode_batch(proc, chunk):
    texts, images = [], []
    for r in chunk:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": make_prompt(r["question_bn"], r["options_bn"])}]}]
        try:
            t = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except Exception:
            t = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        texts.append(t); images.append([load_image(r["image"])])
    bos = proc.tokenizer.bos_token
    add_special = not (bos and texts[0].startswith(bos))   # avoid double <bos> (Gemma)
    return proc(text=texts, images=images, padding=True, return_tensors="pt", add_special_tokens=add_special)

def letter_scores(model, inputs, let_ids):
    dev = next(model.parameters()).device
    inputs = {k: (v.to(dev, dtype=DTYPE) if torch.is_tensor(v) and v.is_floating_point() else
                  v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
    try:    out = model(**inputs, logits_to_keep=1, use_cache=False)
    except TypeError: out = model(**inputs)
    logits = out.logits[:, -1].float()                       # left padding -> last position is real
    s = torch.stack([torch.logsumexp(logits[:, i], dim=1) for i in let_ids], dim=1)
    return torch.log_softmax(s, dim=1)

t0 = time.time()
proc = AutoProcessor.from_pretrained(job["base"]); proc.tokenizer.padding_side = "left"
if proc.tokenizer.pad_token is None: proc.tokenizer.pad_token = proc.tokenizer.eos_token
kw = dict(device_map="auto", max_memory={int(k): v for k, v in job["max_memory"].items()}, dtype=DTYPE)
if job["quant4"]:
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=DTYPE, llm_int8_skip_modules=["visual", "vision_tower", "vision_model", "multi_modal_projector",
                                                             "embed_vision", "mm_projector", "audio", "lm_head"])
model = AutoModelForImageTextToText.from_pretrained(job["base"], **kw)
fix_tied_embeddings(model)
model.config.use_cache = False
let_ids = letter_token_ids(proc.tokenizer)
for k, (tag, path) in enumerate(job["adapters"].items()):
    if k == 0: model = PeftModel.from_pretrained(model, path, adapter_name=tag)
    else:      model.load_adapter(path, adapter_name=tag)
n_lora = 0
for n, p in model.named_parameters():
    p.requires_grad_(False)
    if "lora_" in n: p.data = p.data.to(DTYPE); n_lora += 1        # fp16 adapters, as in the original runs
model.eval(); assert model.dtype == DTYPE and n_lora
print(f"loaded {job['name']} + {list(job['adapters'])} in {time.time()-t0:.0f} s | GiB",
      [round(torch.cuda.memory_allocated(i)/2**30, 1) for i in range(torch.cuda.device_count())], flush=True)

spq = job["s_per_question"]
for tag in job["adapters"]:
    f = WORK / f"scores_{tag}.npz"; lp, i, n_bad, spent, bs = np.zeros((len(recs), 5)), 0, 0, 0.0, 2
    if f.exists():
        z = np.load(f)
        if [str(x) for x in z["ids"]] == ids: lp, i, n_bad, spent = z["lp"], int(z["i"]), int(z["n_bad"]), float(z["seconds"])
        if i: print(f"  {tag}: continue from {i}/{len(recs)}")
    if i < len(recs) and time.time() + spq * (len(recs) - i) > job["deadline"]:
        print(f"SKIPPED {tag}: a full pass would not end before the time limit", flush=True); continue
    model.set_adapter(tag)
    for n, p in model.named_parameters(): p.requires_grad_(False)
    t1, i0, spent0 = time.time(), i, spent
    with torch.no_grad():
        while i < len(recs):
            chunk = recs[i:i+bs]
            try:
                s = letter_scores(model, encode_batch(proc, chunk), let_ids).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                gc.collect(); torch.cuda.empty_cache()
                if bs == 1: raise
                bs = 1; print("OOM -> batch 1"); continue
            if not np.isfinite(s).all():
                n_bad += 1; print("WARNING: non-finite scores at", i); s = np.nan_to_num(s, nan=-math.log(5), neginf=-math.log(5), posinf=-math.log(5))
            lp[i:i+len(chunk)] = s; j = i; i += len(chunk)
            if i // 100 > j // 100 or i == len(recs):
                spent = spent0 + time.time() - t1
                np.savez(WORK / "tmp.npz", lp=lp, i=i, ids=np.array(ids), n_bad=n_bad, seconds=spent); os.replace(WORK / "tmp.npz", f)
                print(f"  {tag} {i}/{len(recs)}  {spent/60:.1f} min  (~{(time.time()-t1)/(i-i0)*(len(recs)-i)/60:.0f} min left)", flush=True)
    if i > i0: spq = (time.time() - t1) / (i - i0)
print("peak GiB", [round(torch.cuda.max_memory_allocated(i)/2**30, 1) for i in range(torch.cuda.device_count())])
print("WORKER DONE", flush=True)
'''
Path("/tmp/worker.py").write_text(WORKER, encoding="utf-8")

def run(name, base, quant4, max_memory, tags, s_per_question, attempts=2):
    job = dict(name=name, base=str(base), quant4=quant4, max_memory=max_memory, data=str(DATA), work=str(WORK), s_per_question=s_per_question,
               adapters={t: str(PKG2 / "adapters" / t) for t in tags}, limit=SMOKE_N if SMOKE_TEST else None, deadline=T0 + SESSION_END_H * 3600)
    json.dump(job, open(f"/tmp/{name}.json", "w"))
    for a in range(attempts):
        done = False
        p = subprocess.Popen([sys.executable, "-u", "/tmp/worker.py", f"/tmp/{name}.json"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            if "Loading weights" not in line:
                print(line, end="", flush=True)
            done |= "WORKER DONE" in line
        if p.wait() == 0 and done:
            print(f"== {name} finished at {(time.time() - T0) / 3600:.2f} h"); return
        print(f"== {name} attempt {a + 1} failed (exit code {p.returncode})")
    raise RuntimeError(f"{name} failed {attempts} times: see the log above")

# %% [markdown]
# ## 1 · Gemma-4-31B + LoRA

# %%
run("gemma", GEMMA, True, {0: "8GiB", 1: "12GiB"}, ["gemma4_31b_lora"], 2.75)

# %% [markdown]
# ## 2 · Qwen3.5-9B + three LoRA adapters

# %%
run("qwen", QWEN, False, {0: "9GiB", 1: "11GiB"}, ["qwen35_9b_lora", "qwen35_9b_lora_v2", "qwen35_9b_lora_s11r32"], 1.98)

# %% [markdown]
# ## 3 · Text prior, frozen blend and submission

# %%
import csv, joblib, numpy as np, pandas as pd
from scipy.sparse import hstack
LETTERS = "ABCDE"
def lsm(s):
    s = s - s.max(-1, keepdims=True)
    return s - np.log(np.exp(s).sum(-1, keepdims=True))

recs = [json.loads(l) for l in open(DATA / "test.jsonl", encoding="utf-8") if l.strip()]
if SMOKE_TEST: recs = recs[:SMOKE_N]
ids = [r["id"] for r in recs]

prior = joblib.load(PKG2 / "blend" / "text_prior.joblib")
q, o = [r["question_bn"] for r in recs for _ in range(5)], [x for r in recs for x in r["options_bn"]]
X = hstack([prior["vec_o"].transform(o), prior["vec_qo"].transform([a + " || " + b for a, b in zip(q, o)])]).tocsr()
lp_prior = lsm(prior["clf"].decision_function(X).reshape(-1, 5))

W = json.load(open(PKG2 / "blend" / "ensemble_weights.json"))
score, skipped = W["alpha_text_prior"] * lp_prior, []
for name, m in W["members"].items():
    runs = []
    for n in m["info"].get("seeds", [name]):
        tag = n.split("/")[-1][len("probs_"):]
        f = WORK / f"scores_{tag}.npz"
        z = np.load(f) if f.exists() else None
        if z is None or int(z["i"]) < len(ids):
            skipped.append(tag); continue
        assert [str(x) for x in z["ids"]] == ids and np.isfinite(z["lp"]).all()
        runs.append(lsm(z["lp"])); print(f"{tag}: {float(z['seconds'])/len(ids):.2f} s/question, non-finite batches {int(z['n_bad'])}")
    if runs:
        score = score + m["a"] * lsm(np.mean(runs, 0))
answers = dict(zip(ids, (LETTERS[k] for k in score.argmax(1))))
np.savez_compressed(WORK / "blend_scores.npz", score=lsm(score), prior=lp_prior, ids=np.array(ids))

hours = (time.time() - T0) / 3600
if SMOKE_TEST:
    print(f"SMOKE TEST finished at {hours:.2f} h: {len(ids)} questions, no submission.csv. Set SMOKE_TEST = False for the real run.")
else:
    with open(DATA / "sample_submission.csv", newline="", encoding="utf-8-sig") as fh:
        order = [r["id"] for r in csv.DictReader(fh)]
    sub = pd.DataFrame({"id": order, "answer": [answers[i] for i in order]})
    assert len(sub) == len(recs) and sub.id.is_unique and sub.answer.isin(list(LETTERS)).all()
    sub.to_csv(WORK / "submission.csv", index=False)
    print("wrote submission.csv |", sub.answer.value_counts(normalize=True).sort_index().round(3).to_dict())
    print("FULL BLEND: all four model runs used" if not skipped else f"NOT THE FULL BLEND: skipped for time: {skipped}")
    print(f"complete pipeline: {hours:.2f} h in one session (limit 12 h), internet off")
