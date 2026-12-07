# %% [markdown]
# # অন্বেষণ (Onneshon) · Frozen package, part 2 of 2
# **Setup notebook (CPU, internet on).** It collects everything the offline inference notebook needs, so that notebook can run with the internet **off**. Nothing is trained or predicted here.
#
# | Part | Content |
# |---|---|
# | 1 | Official `Qwen/Qwen3.5-9B` files (Hugging Face, fixed revision, SHA-256 checked): config, tokenizer and first half of the weights |
# | 2 | Second half of the weights · Python wheels · our four LoRA adapters · the frozen blend weights and text prior |
#
# `google/gemma-4-31B-it` is attached to the inference notebook directly as a Kaggle Model.
#
# **Licences:** Qwen3.5-9B Apache-2.0 · Gemma 4 Apache-2.0 · transformers, peft, accelerate, tokenizers, huggingface_hub, safetensors Apache-2.0 · bitsandbytes MIT.

# %%
PART = 2
REPO, REVISION = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"   # revision used by our training runs
PINS = ["transformers==5.13.0", "peft==0.22.0", "bitsandbytes"]                  # same install line as the training notebooks
ADAPTERS = {"gemma4_31b_lora": "siam180/03-gemma31b-lora", "qwen35_9b_lora": "parthokumarmondal/02-lora-fine-tuning",
            "qwen35_9b_lora_v2": "parthokumarmondal/02-v2-lora-fine-tuning-of-qwen3-5-9b",
            "qwen35_9b_lora_s11r32": "muhtasimsyed001/onneshon-9b-lora-s11"}

import hashlib, json, shutil, subprocess, sys
from pathlib import Path
OUT = Path("/kaggle/working")
manifest = {"part": PART, "python": sys.version.split()[0], "files": {}}

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()

def add(p, source):
    manifest["files"][str(Path(p).relative_to(OUT))] = {"sha256": sha256(p), "bytes": Path(p).stat().st_size, "source": source}

# %% [markdown]
# ## Official Qwen3.5-9B files

# %%
from huggingface_hub import HfApi, hf_hub_download
info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
files = {s.rfilename: s for s in info.siblings}
shards = sorted(f for f in files if f.endswith(".safetensors"))
small = sorted(f for f in files if not f.endswith(".safetensors") and f != ".gitattributes" and "/" not in f)
print(REPO, info.sha, [t for t in info.tags if t.startswith("license")], "| weights", round(sum(files[f].size for f in shards) / 1e9, 2), "GB in", len(shards), "files")
half = (len(shards) + 1) // 2
take = small + shards[:half] if PART == 1 else shards[half:]
for f in take:
    p = hf_hub_download(REPO, f, revision=REVISION, local_dir=OUT / "qwen35_9b")
    add(p, f"hf:{REPO}@{REVISION}")
    if files[f].lfs:
        assert manifest["files"][f"qwen35_9b/{f}"]["sha256"] == files[f].lfs.sha256, f"checksum mismatch: {f}"
    print("ok", f, round(files[f].size / 1e9, 3), "GB", "(sha256 matches Hugging Face)" if files[f].lfs else "")
shutil.rmtree(OUT / "qwen35_9b" / ".cache", ignore_errors=True)

# %% [markdown]
# ## Python wheels (all dependencies except PyTorch and NumPy, which are part of the Kaggle image)

# %%
if PART == 2:
    subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed", "-q", "--report", "/tmp/report.json", *PINS], check=True)
    SKIP = ("torch", "nvidia", "cuda", "triton", "numpy", "setuptools", "sympy", "networkx", "mpmath")
    picked = [(i["metadata"]["name"], i["metadata"]["version"]) for i in json.load(open("/tmp/report.json"))["install"]]
    picked = [(n, v) for n, v in picked if not n.lower().startswith(SKIP)]
    (OUT / "wheels").mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary=:all:", "-d", str(OUT / "wheels"), *[f"{n}=={v}" for n, v in picked]], check=True)
    for w in sorted((OUT / "wheels").iterdir()):
        add(w, "PyPI")
    print(len(picked), "wheels:", ", ".join(f"{n} {v}" for n, v in picked))

# %% [markdown]
# ## Our trained LoRA adapters and the frozen blend
# The adapters are copied from the outputs of the four training notebooks. The blend weights and the text prior come from `onneshon-weighted-ensemble`.

# %%
if PART == 2:
    INPUT = Path("/kaggle/input")
    for tag, nb in ADAPTERS.items():
        hits = [p.parent for p in INPUT.rglob("adapter_config.json") if p.parent.name == f"lora_adapter_{tag}"]
        assert len(hits) == 1, f"{tag}: expected one adapter folder from {nb}, found {hits}"
        dst = OUT / "adapters" / tag; dst.mkdir(parents=True, exist_ok=True)
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy(hits[0] / f, dst / f); add(dst / f, f"kaggle:{nb}")
        print(tag, round((dst / "adapter_model.safetensors").stat().st_size / 1e6, 1), "MB from", nb)
    (OUT / "blend").mkdir(exist_ok=True)
    for f in ("ensemble_weights.json", "text_prior.joblib"):
        hits = list(INPUT.rglob(f)); assert len(hits) == 1, (f, hits)
        shutil.copy(hits[0], OUT / "blend" / f); add(OUT / "blend" / f, "kaggle:muhtasimsyed001/onneshon-weighted-ensemble")
    w = json.load(open(OUT / "blend" / "ensemble_weights.json"))
    print({n: round(m["a"], 4) for n, m in w["members"].items()}, "| alpha", round(w["alpha_text_prior"], 4), "| orders", w["orders"], "| CV", w["cv"]["acc"])

# %%
json.dump(manifest, open(OUT / f"manifest_part{PART}.json", "w"), indent=1)
print("total", round(sum(v["bytes"] for v in manifest["files"].values()) / 1e9, 2), "GB in", len(manifest["files"]), "files")
