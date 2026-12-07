# %% [markdown]
# # অন্বেষণ (Onneshon) · Weighted Ensemble
# ### RUET CSE Fest 2K27 AI Datathon: combining every model (ours and teammates') with cross-validated weights
#
# **Inputs.** The outputs of member notebooks attached under *Add Input → Notebook output*. Any folder that contains a `probs.npz` following the **ensemble contract** joins:
# `holdout (N_ho, V, 5)` and `test (N_te, V, 5)` log-probs in the original option order, plus `holdout_ids` and `test_ids`, all on the **shared holdout** (P300: 300 rows, seed 42).
#
# | # | Step | Detail |
# |---|---|---|
# | 1 | Load and validate | Ids must match the shared holdout and the full test set. Members trained on the holdout (`train_on_full`) are rejected, because their holdout scores leak |
# | 2 | Text prior | Char n-gram TF-IDF + LR on the *fit* rows (same as the main notebook): a cheap, image-free feature |
# | 2b | View choice | Per member, CV picks view 0 alone or the mean of the first k cyclic views (TTA hurt the 9B members in v1) |
# | 3 | Weighted blend | Score = Σₘ aₘ·log pₘ + α·log p_text, with aₘ, α ≥ 0. The scale of aₘ also acts as a temperature. Fitted by **holdout log-loss** (L-BFGS-B, several starts) |
# | 3b | Shrinkage + seed groups | Weights shrunk toward uniform (λ by the 1-SE rule); seed members of one recipe averaged into one member |
# | 4 | Honest estimate | **Repeated 5-fold CV (5×5)** on the holdout. Only 300 rows means in-sample numbers are optimistic |
# | 5 | Member pruning | Greedy backward elimination on CV log-loss. Fewer members means a faster hidden-test run |
# | 6 | Safety check | If the blend does not beat the best single member in CV, ship the best single member |
# | 7 | Output | `submission.csv` (validated), `ensemble_weights.json` (for the frozen inference notebook), ablation table |
# | 8 | 12 h rule | Sums the measured inference time of every model in the final blend and stops if the test set would not fit in one session |
#
# Runs on CPU in a few minutes. Internet is not needed. **Run it on Kaggle**: the text prior and the weights are trained here, and all training must run in Kaggle Notebooks.

# %%
import os, json, csv, glob, collections, time, random
from pathlib import Path
import joblib, numpy as np, pandas as pd
from IPython.display import display
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack

SEED, N_VAL = 42, 300       # TEAM SPLIT (P300): sorted ids, random.Random(42).shuffle, first 300 = holdout
LETTERS = "ABCDE"
USE_TEXT_PRIOR = True
CV_SPLITS, CV_REPEATS = 5, 5
PRUNE_TOL = 0.002           # drop a member if CV log-loss worsens by less than this without it
SHRINK_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]   # w = lam*w_fit + (1-lam)*uniform ("forecast combination puzzle": shrink toward equal)
# RULE (rulebook section 4): the complete inference pipeline must finish in ONE 12 h session on 2x T4. LoRA runs scored
# every question in 2 option orders; 3 runs x 2 orders + Gemma-31B needs ~15.5 h, so only the first order is used.
ORDERS = ["id"]             # option orders used from the per-order checkpoints of the LoRA runs (holdout AND test)
EXCLUDE = ["member_gemma4_31b"]   # zero-shot Gemma-31B: replaced by its fine-tuned version (CV also drops it when both are offered)
# the blend needs exactly these runs: file tag -> Kaggle notebook whose output must be attached
REQUIRED = {"gemma4_31b_lora": "siam180/03-gemma31b-lora", "qwen35_9b_lora": "parthokumarmondal/02-lora-fine-tuning",
            "qwen35_9b_lora_v2": "parthokumarmondal/02-v2-lora-fine-tuning-of-qwen3-5-9b",
            "qwen35_9b_lora_s11r32": "muhtasimsyed001/onneshon-9b-lora-s11"}
SESSION_H, LOAD_H = 12.0, 0.2            # session limit; load time allowed per member (measured: Gemma-31B 0.09 h)
SEC_PER_Q = {"gemma": 2.71, "qwen": 1.98}   # measured s/question/order on 2x T4 (slowest run of each family)
INPUT = Path(os.environ.get("ONNESHON_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("ONNESHON_OUT", "/kaggle/working")); OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1 · Data and the team holdout P300 (sorted ids, random.Random(42).shuffle, first 300; same as the teammate LoRA notebook)

# %%
def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

roots = [p.parent for p in INPUT.rglob("sample_submission.csv") if (p.parent / "train.jsonl").is_file()]
assert roots, "Attach the competition data."
DATA = roots[0]
train_rows, test_rows = load_jsonl(DATA / "train.jsonl"), load_jsonl(DATA / "test.jsonl")
with open(DATA / "sample_submission.csv", newline="", encoding="utf-8-sig") as fh:
    submission_ids = [r["id"] for r in csv.DictReader(fh)]
test_by_id = {r["id"]: r for r in test_rows}

QTYPES = [("কীভাবে", "how"), ("কিভাবে", "how"), ("কেন", "why"), ("কখন", "when"), ("কোথায়", "where"),
          ("কত", "how-many/much"), ("কোন", "which"), ("কারা", "who"), ("কে ", "who"), ("কী", "what"), ("কি", "what")]
def qtype(q):
    q = q + " "
    for kw, name in QTYPES:
        if kw in q:
            return name
    return "other"

_ids = sorted(r["id"] for r in train_rows)
random.Random(SEED).shuffle(_ids)
_ho_set = set(_ids[:N_VAL])
fit_rows = [r for r in train_rows if r["id"] not in _ho_set]
holdout_rows = [r for r in train_rows if r["id"] in _ho_set]
ho_ids = [r["id"] for r in holdout_rows]
y = np.array([LETTERS.index(r["answer"]) for r in holdout_rows])
test_run = [test_by_id[i] for i in submission_ids]
print(f"fit {len(fit_rows)} | holdout {len(holdout_rows)} | test {len(test_run)}")

# %% [markdown]
# ## 2 · Load members
# Each member is reordered by id onto the canonical holdout and test order. Members with mismatched ids (a different split or a smoke-test run) are skipped with a message, never silently.

# %%
def lsm(s):
    s = s - s.max(-1, keepdims=True)
    return s - np.log(np.exp(s).sum(-1, keepdims=True))

members, rejected = {}, []
def read_member(f):
    """Our contract (probs.npz: holdout/test (N,V,5) + ids + member.json) or the teammate format
    (probs_<TAG>.npz: val_ids/val_logp (N,5), test_ids/test_logp (N,5), perm-averaged, original option order)."""
    z = np.load(f, allow_pickle=False)
    if {"holdout", "test", "holdout_ids", "test_ids"} <= set(z.files):
        info = json.load(open(f.parent / "member.json")) if (f.parent / "member.json").is_file() else {}
        return z["holdout"], z["test"], z["holdout_ids"], z["test_ids"], info, f"{f.parent.parent.name}/{f.parent.name}"
    if {"val_ids", "val_logp", "test_ids", "test_logp"} <= set(z.files):
        info = {"model": str(z["model_id"]) if "model_id" in z.files else "?", "format": "teammate",
                "perms": [str(x) for x in z["perms"]] if "perms" in z.files else []}
        info["group"] = info["model"].rstrip("/").split("/")[-1] + "-lora" if info["model"] != "?" else None   # one weight per model family
        fam = next((k for k in SEC_PER_Q if k in info["model"].lower()), None)
        assert fam, f"no measured speed for {info['model']}: add it to SEC_PER_Q"
        info["s_per_question"] = SEC_PER_Q[fam] * len(ORDERS)
        if len(z["val_ids"]) == 0:
            info["train_on_full"] = True                      # TRAIN_ON_ALL run: no holdout scores
        return (z["val_logp"][:, None, :], z["test_logp"][:, None, :], z["val_ids"], z["test_ids"], info,
                f"{f.parent.name}/{f.stem}")
    return None

def one_order(f, info, H, T, hid, tid):
    """Replace order-averaged scores by the mean over ORDERS, from ckpt_<TAG>_<val|test>_<order>.npz next to the file."""
    if info.get("format") != "teammate" or info["perms"] == ORDERS:
        return H, T
    tag, out = f.stem[len("probs_"):], []
    for split, ids in (("val", hid), ("test", tid)):
        lps = []
        for o in ORDERS:
            c = np.load(f.parent / f"ckpt_{tag}_{split}_{o}.npz", allow_pickle=False)
            assert int(c["i"]) >= len(ids) and [str(x) for x in c["ids"]] == [str(x) for x in ids], f"{tag} {split} {o}: incomplete or other ids"
            lps.append(c["lp"])
        assert np.isfinite(lps).all()
        out.append(np.mean(lps, 0)[:, None, :])
    info["perms_used"] = ORDERS
    return out

for f in sorted(set(INPUT.rglob("probs.npz")) | set(INPUT.rglob("probs_*.npz"))):
    got = read_member(f)
    if got is None:
        rejected.append((str(f), "missing arrays")); continue
    zH, zT, zhid, ztid, info, name = got
    if any(x in name for x in EXCLUDE):
        rejected.append((name, "in EXCLUDE")); continue
    z = {"holdout": zH, "test": zT, "holdout_ids": zhid, "test_ids": ztid}
    if info.get("train_on_full"):
        rejected.append((name, "trained on the holdout (train_on_full)")); continue
    z["holdout"], z["test"] = one_order(f, info, zH, zT, zhid, ztid)
    hid, tid = [str(i) for i in z["holdout_ids"]], [str(i) for i in z["test_ids"]]
    if set(hid) != set(ho_ids):
        rejected.append((name, f"holdout ids differ from the shared split ({len(set(hid) & set(ho_ids))}/{len(ho_ids)} overlap)")); continue
    if set(tid) != set(submission_ids):
        rejected.append((name, f"test ids incomplete ({len(tid)}/{len(submission_ids)})")); continue
    hpos, tpos = {i: k for k, i in enumerate(hid)}, {i: k for k, i in enumerate(tid)}
    H, T = z["holdout"][[hpos[i] for i in ho_ids]], z["test"][[tpos[i] for i in submission_ids]]
    V = min(H.shape[1], T.shape[1])          # only view settings available on BOTH holdout and test are allowed
    members[name] = {"H": H[:, :V], "T": T[:, :V], "ho": lsm(H[:, :V].mean(1)), "te": lsm(T[:, :V].mean(1)), "views": V,
                     "info": info, "ho_1view": lsm(H[:, 0])}
for n, why in rejected:
    print("REJECTED", n, "->", why)
print("members:", {n: m["views"] for n, m in members.items()})
found = sorted(n.split("/")[-1][len("probs_"):] for n in members)
missing = [nb for tag, nb in REQUIRED.items() if tag not in found]
assert not missing, f"Missing inputs. Add Input -> Notebooks -> add the output of: {missing}"
assert found == sorted(REQUIRED), f"Unexpected or duplicate inputs: {found}"

# %% [markdown]
# ## 3 · Text-only prior (fit rows only, so it never sees the holdout)

# %%
def pair_texts(rows):
    return [r["question_bn"] for r in rows for _ in range(5)], [o for r in rows for o in r["options_bn"]]
q_tr, o_tr = pair_texts(fit_rows)
y_pairs = np.array([int(LETTERS[k] == r["answer"]) for r in fit_rows for k in range(5)])
vec_o = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200000).fit(o_tr)
vec_qo = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True, max_features=200000).fit(
    [a + " || " + b for a, b in zip(q_tr, o_tr)])
def pair_feats(rows):
    q, o = pair_texts(rows)
    return hstack([vec_o.transform(o), vec_qo.transform([a + " || " + b for a, b in zip(q, o)])]).tocsr()
text_clf = LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced").fit(pair_feats(fit_rows), y_pairs)
prior_ho = lsm(text_clf.decision_function(pair_feats(holdout_rows)).reshape(-1, 5))
prior_te = lsm(text_clf.decision_function(pair_feats(test_run)).reshape(-1, 5))
print(f"text prior holdout acc {np.mean(prior_ho.argmax(1) == y):.4f}")

# %% [markdown]
# ## 4 · Weighted blend with cross-validation
# Parameters θ = (a₁…a_M, α) with box bounds [0, 10] and [0, 5]. The objective is mean negative log-likelihood plus a tiny L2 term for stability. Every reported number below is **out-of-fold**.

# %%
def blend_scores(theta, LP, prior):
    s = np.tensordot(theta[:LP.shape[0]], LP, axes=1)
    if prior is not None:
        s = s + theta[-1] * prior
    return lsm(s)

def fit_blend(LP, prior, idx):
    M = LP.shape[0]; k = M + (prior is not None)
    def obj(t):
        s = blend_scores(t, LP[:, idx], None if prior is None else prior[idx])
        return -s[np.arange(len(idx)), y[idx]].mean() + 1e-4 * np.sum(t ** 2)
    bounds = [(0, 10)] * M + ([(0, 5)] if prior is not None else [])
    best = None
    for x0 in [np.r_[np.ones(M) / M, [0.1] * (k - M)], np.r_[np.ones(M), [0.0] * (k - M)],
               np.r_[np.random.default_rng(0).uniform(0.2, 2, M), [0.3] * (k - M)]]:
        r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return best.x

def shrink(theta, M, lam):
    """Shrink member scales toward their mean (equal weights, same overall temperature); the prior weight is kept."""
    a = np.asarray(theta[:M], float)
    return np.r_[lam * a + (1 - lam) * a.mean(), theta[M:]]

def cv_eval(names, use_prior, lam=1.0):
    """Repeated stratified K-fold on the holdout: fit on 4/5, score the 5th. Returns (acc, acc_se, nll, nll_se)."""
    LP = np.stack([members[n]["ho"] for n in names]); prior = prior_ho if use_prior else None
    accs, nlls = [], []
    for tr, va in RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=SEED).split(np.zeros(len(y)), y):
        th = shrink(fit_blend(LP, prior, tr), len(names), lam)
        s = blend_scores(th, LP[:, va], None if prior is None else prior[va])
        accs.append(np.mean(s.argmax(1) == y[va])); nlls.append(-s[np.arange(len(va)), y[va]].mean())
    k = np.sqrt(len(accs))
    return float(np.mean(accs)), float(np.std(accs) / k), float(np.mean(nlls)), float(np.std(nlls) / k)

# Per-member view choice. v1 logs: 5-view cyclic TTA was WORSE than view 0 for both 9B members, so the number of
# views k (view 0 alone, or the mean of the first k cyclic views) is chosen per member by CV log-loss of that member
# alone (temperature + prior refit in every fold). Only k <= views available on test is considered.
view_choice = {}
for n, m in members.items():
    opts = {}
    for k in range(1, m["views"] + 1):
        members[n]["ho"] = lsm(m["H"][:, :k].mean(1))
        opts[k] = cv_eval([n], USE_TEXT_PRIOR)
    k_best = min(opts, key=lambda k: (opts[k][2], k))          # lowest CV log-loss; ties -> fewer views (faster)
    members[n]["ho"], members[n]["te"] = lsm(m["H"][:, :k_best].mean(1)), lsm(m["T"][:, :k_best].mean(1))
    members[n]["views"] = k_best
    view_choice[n] = {"k": k_best, **{f"k{k}_cv_acc": round(v[0], 4) for k, v in opts.items()},
                      **{f"k{k}_cv_nll": round(v[2], 4) for k, v in opts.items()}}
display(pd.DataFrame(view_choice).T)

# Seed groups: members sharing info["group"] (same recipe, different seed) are averaged into ONE member before
# blending, so the blend fits one weight per model family instead of one per seed (fewer parameters, less holdout overfit).
groups = collections.defaultdict(list)
for n, m in members.items():
    if m["info"].get("group"):
        groups[m["info"]["group"]].append(n)
for g, ns in groups.items():
    if len(ns) < 2:
        continue
    members[f"group:{g}"] = {"ho": lsm(np.mean([members[n]["ho"] for n in ns], 0)), "te": lsm(np.mean([members[n]["te"] for n in ns], 0)),
                             "ho_1view": lsm(np.mean([members[n]["ho_1view"] for n in ns], 0)),
                             "views": min(members[n]["views"] for n in ns),
                             "info": {"group": g, "seeds": ns, "s_per_question": sum(members[n]["info"]["s_per_question"] for n in ns)}}
    for n in ns:
        members.pop(n)
    print(f"seed group {g}: averaged {ns}")

rows = [{"setting": "text prior alone", "cv_acc": float(np.mean(prior_ho.argmax(1) == y)), "insample": True}]
single = {}
for n, m in members.items():
    rows.append({"setting": f"{n} · 1 view (raw)", "cv_acc": float(np.mean(m["ho_1view"].argmax(1) == y)), "insample": True})
    rows.append({"setting": f"{n} · {m['views']}-view chosen (raw)", "cv_acc": float(np.mean(m["ho"].argmax(1) == y)), "insample": True})
    single[n] = cv_eval([n], USE_TEXT_PRIOR)
    rows.append({"setting": f"{n} · calibrated (+prior)", "cv_acc": single[n][0], "cv_se": single[n][1], "cv_nll": single[n][2]})
if len(members) > 1:
    eq = lsm(sum(m["ho"] for m in members.values()) / len(members))
    rows.append({"setting": "equal-weight average (raw)", "cv_acc": float(np.mean(eq.argmax(1) == y)), "insample": True})

# greedy backward elimination on CV log-loss (unshrunk weights)
names = list(members)
cur = cv_eval(names, USE_TEXT_PRIOR)
rows.append({"setting": f"weighted blend · all {len(names)}", "cv_acc": cur[0], "cv_se": cur[1], "cv_nll": cur[2]})
while len(names) > 1:
    trials = {n: cv_eval([x for x in names if x != n], USE_TEXT_PRIOR) for n in names}
    drop, res = min(trials.items(), key=lambda kv: kv[1][2])
    if res[2] <= cur[2] + PRUNE_TOL:
        names.remove(drop); cur = res
        rows.append({"setting": f"weighted blend · without {drop}", "cv_acc": cur[0], "cv_se": cur[1], "cv_nll": cur[2]})
    else:
        break
# Shrinkage toward uniform weights, chosen with the 1-SE rule: the most uniform lam whose CV log-loss is within one
# standard error of the best lam (prefer the simpler, more robust blend when the data cannot tell them apart).
LAM = 1.0
if len(names) > 1:
    by_lam = {lam: cv_eval(names, USE_TEXT_PRIOR, lam) for lam in SHRINK_GRID}
    best_lam = min(by_lam, key=lambda l: by_lam[l][2])
    LAM = min(l for l in SHRINK_GRID if by_lam[l][2] <= by_lam[best_lam][2] + by_lam[best_lam][3])
    for lam, r in by_lam.items():
        rows.append({"setting": f"blend shrink lam={lam}" + (" <- chosen (1-SE)" if lam == LAM else ""),
                     "cv_acc": r[0], "cv_se": r[1], "cv_nll": r[2]})
    cur = by_lam[LAM]
best_single = max(single, key=lambda n: (single[n][0], -single[n][2]))
if len(names) > 1 and cur[0] < single[best_single][0]:
    print(f"blend CV acc {cur[0]:.4f} < best single {best_single} {single[best_single][0]:.4f} -> shipping the single member")
    names, cur = [best_single], single[best_single]
ablation = pd.DataFrame(rows)
ablation.to_csv(OUT / "ensemble_ablation.csv", index=False)
display(ablation.round(4))
print("final members:", names, f"| shrink lam {LAM} | CV acc %.4f ± %.4f | CV nll %.4f" % cur[:3])

# %% [markdown]
# ## 5 · Final fit, per-type check and submission
# The final weights are refit on the whole holdout and applied to the test set. They are saved to `ensemble_weights.json` so the frozen hidden-test notebook applies exactly the same blend.

# %%
LP_ho = np.stack([members[n]["ho"] for n in names]); LP_te = np.stack([members[n]["te"] for n in names])
theta = shrink(fit_blend(LP_ho, prior_ho if USE_TEXT_PRIOR else None, np.arange(len(y))), len(names), LAM)
s_ho = blend_scores(theta, LP_ho, prior_ho if USE_TEXT_PRIOR else None)
s_te = blend_scores(theta, LP_te, prior_te if USE_TEXT_PRIOR else None)
a = theta[:len(names)]
weights = {n: {"a": float(a[i]), "w_norm": float(a[i] / max(a.sum(), 1e-9)), "views": members[n]["views"],
               "info": members[n]["info"]} for i, n in enumerate(names)}
alpha = float(theta[-1]) if USE_TEXT_PRIOR else 0.0
display(pd.DataFrame({n: {"a": v["a"], "w_norm": v["w_norm"], "views": v["views"]} for n, v in weights.items()}).T.round(4))
print(f"text-prior α = {alpha:.4f} | in-sample holdout acc {np.mean(s_ho.argmax(1) == y):.4f} (optimistic; CV acc {cur[0]:.4f})")

qt = pd.Series([qtype(r["question_bn"]) for r in holdout_rows])
display(pd.DataFrame({"blend": pd.Series(s_ho.argmax(1) == y).groupby(qt).mean(),
                      **{n: pd.Series(members[n]["ho"].argmax(1) == y).groupby(qt).mean() for n in names},
                      "n": qt.value_counts()}).round(3))

def pipeline_hours(n_q):
    """Time to run every model of the final blend one after another in one 2x T4 session."""
    h = 0.0
    for n in names:
        i = members[n]["info"]
        h += LOAD_H * len(i.get("seeds", [n])) + n_q * (i["s_per_question"] if "s_per_question" in i else i["s_per_sample_view"] * members[n]["views"]) / 3600
    return h
budget = {"test_questions": len(test_run), "test_hours": pipeline_hours(len(test_run)), "hidden_10k_hours": pipeline_hours(10000)}
print("12 h rule:", {k: round(v, 2) for k, v in budget.items()}, "| the frozen hidden-test package needs a smaller blend" if budget["hidden_10k_hours"] > SESSION_H else "")
assert budget["test_hours"] <= SESSION_H - 0.5, f"blend needs {budget['test_hours']:.1f} h for the test set: use EXCLUDE or fewer ORDERS"

pred = [LETTERS[i] for i in s_te.argmax(1)]
sub = pd.DataFrame({"id": submission_ids, "answer": pred})
assert len(sub) == len(test_rows) and sub.id.tolist() == submission_ids and sub.answer.isin(list(LETTERS)).all()
sub.to_csv(OUT / "submission.csv", index=False)
json.dump({"members": weights, "alpha_text_prior": alpha, "use_text_prior": USE_TEXT_PRIOR, "view_choice": view_choice,
           "cv": {"acc": cur[0], "se": cur[1], "nll": cur[2], "splits": CV_SPLITS, "repeats": CV_REPEATS}, "shrink_lambda": LAM,
           "rejected": rejected, "budget": budget, "orders": ORDERS, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(OUT / "ensemble_weights.json", "w"), indent=1, default=str)
joblib.dump({"vec_o": vec_o, "vec_qo": vec_qo, "clf": text_clf}, OUT / "text_prior.joblib", compress=3)   # frozen prior for the offline notebook
np.savez_compressed(OUT / "ensemble_scores.npz", holdout=s_ho, test=s_te, holdout_ids=np.array(ho_ids), test_ids=np.array(submission_ids))
print("wrote submission.csv |", sub.answer.value_counts(normalize=True).sort_index().round(3).to_dict())

# %% [markdown]
# ## Notes
# * Adding a teammate's model only requires attaching its notebook output (see the `teammate-notebook-intake` skill) and re-running this notebook.
# * The weights are fitted on the holdout, never on test labels. CV accuracy is the number to compare with the public LB, to spot overfitting.
# * References: scikit-learn (TF-IDF, LR, CV), SciPy (L-BFGS-B), NumPy and pandas.
