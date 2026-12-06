---
name: kaggle-runner
description: Push, monitor, fetch logs/outputs and submit Kaggle notebooks for the RUET datathon via the kaggle CLI. Use when asked to run a notebook on Kaggle, check "the log", "status", "how much time left", pull outputs, or submit.
---

# Kaggle runner

Competition slug: `ruet-cse-fest-2-k-27-datathon`. Main account kernels: `muhtasimsyed001/<slug>`. The CLI is `kaggle` (v2.x).

## Build and push
1. Edit the `.py` file in `notebooks/<name>/`, then convert it with `python tools/py2nb.py <file.py>`, which writes the `.ipynb` next to it.
2. `kernel-metadata.json`: `is_private: true`, `enable_gpu: true` (T4×2), `competition_sources: ["ruet-cse-fest-2-k-27-datathon"]`. Set internet on only for setup or training notebooks. Attach weights and other outputs through `model_sources` / `kernel_sources` / `dataset_sources`.
3. **Always run a smoke test first** (`SMOKE_TEST = True`, about 10–15 min), then the full run.
4. `kaggle kernels push -p notebooks/<name>`

## Monitor
- `kaggle kernels status <user>/<slug>` gives QUEUED / RUNNING / COMPLETE / ERROR.
- The log is **only available after the run finishes**. Do not promise live logs.
- To estimate time left: elapsed = now (UTC) − `lastRunTime` from `kaggle kernels list --mine --sort-by dateRun`. Compare it with the plan built from the measured s/sample (training about 2.7 s/sample for a 9B model with QLoRA; inference about 0.64 s/sample/view at 560 px on one T4; about 2× that for models split across two GPUs).
- Never poll in a tight loop. Check every 20–30 min at most.

## Fetch
```bash
D=<scratchpad>/<slug>_out; mkdir -p "$D"
kaggle kernels output <user>/<slug> -p "$D"
python -c "import json,sys;[print(e.get('data','').rstrip()) for e in json.load(open(sys.argv[1],encoding='utf-8'))]" "$D/<slug>.log" | tail -80
```
Also grep any `*_log*.txt` worker logs for `RESULT`, `EPOCH`, `Error`, `Traceback`, `OutOfMemory`.

## Submit
`kaggle competitions submit -c ruet-cse-fest-2-k-27-datathon -f submission.csv -m "<members> | holdout acc X.XXX | TTA V"`, then `kaggle competitions submissions -c ruet-cse-fest-2-k-27-datathon`.
Submit only when the holdout estimate beats the current best (public 0.6788 as of 2026-12-06), or when it is a deliberate ablation.

## GPU ledger
Each account gets about 30 GPU-h a week. Keep `members/gpu_ledger.csv` (account, kernel, start, hours). Spread large-model runs across teammates' accounts. Teammates' notebooks stay private within the team. Never share notebooks with other teams.
