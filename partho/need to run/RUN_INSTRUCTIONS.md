# অন্বেষণ Datathon: run instructions

Two tasks, run at the same time from two different Kaggle accounts (each uses its own GPU quota).

| Task | Notebook file | Runs on | Time |
|---|---|---|---|
| **Task 1**: combine the two finished models (v1 + v2) | `03_ensemble_submit.ipynb` | CPU | ~5 min |
| **Task 2**: fine-tune a second model family (Qwen3-VL-8B) | `02_qlora_finetune.ipynb` | GPU T4 x2 | ~20 min check + ~9 h unattended |

**Rules that apply to both:**
- You must be a member of our Kaggle team (competition page → **Team** tab).
- Keep every notebook **Private**. Share code only with team members.
- Everything runs inside Kaggle notebooks. Do not use Colab or a personal computer for training or prediction.
- Only Task 1's owner submits to the competition. Task 2 does **not** submit anything.

---

## Task 1: ensemble v1 + v2 (`03_ensemble_submit.ipynb`)

Current scores: v1 = 0.7553, v2 = 0.7644 (public leaderboard). Expected for the equal-weight ensemble: about 0.765–0.775.

1. Kaggle → **Create** → **New Notebook** → **File** → **Import Notebook** → upload `03_ensemble_submit.ipynb`.
2. Right panel → **Accelerator: None** (CPU is enough). Internet is not needed.
3. **Add Input** → **Competitions** → **অন্বেষণ | RUET CSE Fest 2k27 Datathon** → Add.
4. **Add Input** → **Your Work** → **Notebooks** → add both finished fine-tuning notebooks:
   - `অন্বেষণ — 02 LoRA fine-tuning` (v1)
   - `অন্বেষণ — 02 (V2) LoRA fine-tuning` (v2)

   *If they don't appear:* **Upload** → **New Dataset** (set it **Private**) → upload the two files
   `probs_qwen35_9b_lora.npz` and `probs_qwen35_9b_lora_v2.npz`.
5. Leave the CONFIG cell unchanged:
   ```python
   INCLUDE = None
   EXCLUDE = ["qwen35_9b"]
   WEIGHTS = "equal"
   ```
6. **Run All**. Check the output:
   - Both models are listed: `qwen35_9b_lora  val=300 test=3947` and `qwen35_9b_lora_v2  val=300 test=3947`
   - `final weights {'qwen35_9b_lora': 1.0, 'qwen35_9b_lora_v2': 1.0}`
   - `wrote /kaggle/working/submission.csv {...}`
7. **Save Version** → **Save & Run All (Commit)** → name it `ensemble v1+v2` → Save. This keeps a permanent record of how the file was made.
8. Open the committed version → **Output** tab → `submission.csv` → **Submit**.
   Description: `ensemble v1+v2 equal weights`.
9. Note the public score.

**Later**, when Task 2 (and any other run) has finished: open this same notebook, **Add Input** → the new run's output
(or upload its `probs_*.npz`), **Run All** again. It picks up every `probs_*.npz` automatically and averages them all.

---

## Task 2: fine-tune Qwen3-VL-8B (`02_qlora_finetune.ipynb`)

### Part A: 20-minute trial run (smoke test)

1. Kaggle → **Create** → **New Notebook** → **File** → **Import Notebook** → upload `02_qlora_finetune.ipynb`.
2. **Add Input** → **Competitions** → **অন্বেষণ | RUET CSE Fest 2k27 Datathon** → Add.
3. Right panel → **Accelerator** → **GPU T4 x2**.
4. Right panel → **Internet** → **On** (needed to download the model).
5. In the **CONFIG** cell (the one with `# ==== CONFIG ====`), change exactly these three lines and nothing else:
   ```python
   MODEL_ID   = "Qwen/Qwen3-VL-8B-Instruct"
   TAG        = "qwen3vl8b_lora"
   SMOKE_TEST = True
   ```
6. Click **Run All**.
   - Warnings about `HF_TOKEN`, "fast path", `torchao` or `lr_scheduler.step()` are normal. Ignore them.
   - Wait until the **last cell** stops with `AssertionError: SMOKE_TEST run finished`. **This error is expected and means success.**
7. Take a screenshot showing these lines and send it to the team:
   - `trainable params: …`
   - `GPU0: … GiB used` and `GPU1: … GiB used`
   - `SMOKE: … s per training question -> full epoch ≈ … h`
   - `training done; … | OOM-skipped: …`

   **Stop and wait for an OK before Part B.**

   Signs of a problem: `OOM-skipped` above 0, `OOM on …` lines, `loss nan`, or `SMOKE:` above ~10 s per question.

### Part B: the real run (after the OK)

8. In the CONFIG cell, set `SMOKE_TEST = False`. Change nothing else.
9. Top right: **Save Version** → **Save & Run All (Commit)** → name it `qwen3vl lora` → **Save**.
10. Stop the interactive session: click the power icon **⏻** in the toolbar → **Stop session**.
    The commit keeps running on Kaggle's servers; stopping the session only saves GPU quota.
11. Chrome and the computer can now be closed. The run takes about 9 hours, plus any waiting time in Kaggle's queue.
    Progress: **Your Work** → the notebook → the running version → **Logs** (a `step … loss … ~X h left` line every few minutes).

### Part C: when it finishes

12. Open the version → **Logs** → scroll to the end. Send the team:
    - the line `zero-shot baseline 68.33% -> fine-tuned XX%`
    - whether the status is **Complete** or **Error**.
      An **Error** with `AssertionError … MIN_VAL_ACC` means validation was below 73%: the run skipped the
      4-hour test step on purpose. That is fine; no action needed.
13. If **Complete**: give the Task 1 owner access to the result, either way:
    - **Share** (top right of the notebook) → add the Task 1 owner, **or**
    - **Output** tab → download `probs_qwen3vl8b_lora.npz` and send the file.
14. Do **not** submit to the competition.

---

## Quick reference

| Term | Meaning |
|---|---|
| Smoke test | Short trial (32 training questions, 40 validation questions) to check speed and memory before the long run |
| Commit | "Save & Run All": runs on Kaggle's servers with nothing open; results are saved permanently with the version |
| `probs_*.npz` | Each model's per-option probabilities; the ensemble notebook averages these |
| Validation | 300 labelled training questions the models never train on; used to estimate the score |
| GPU quota | 30 GPU hours per account per week; a commit uses quota only while it runs, not while queued |
