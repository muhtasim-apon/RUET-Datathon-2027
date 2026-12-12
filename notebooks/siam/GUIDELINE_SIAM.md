# Guideline for Siam (updated 12 Dec, 08:00 BDT)

*Important news: on the forum the host answered (8 h ago) that **"the inference notebook should be able to produce results by max one kaggle 12 hour session."** Our selected submission (0.880445) was blended from several notebooks. To be safe, our final pick should be a `submission.csv` written by **one** notebook in **one** session. Your backup run below is one of the two runs that can give us that. Partho runs the other. Please start it **now**: it must start by **11:30 BDT** to finish before 23:59.*

## Job 1, now: start the backup of the full offline run (about 11.3 GPU h of your 30)
**Link:** https://www.kaggle.com/code/muhtasimsyed001/onneshon-offline-v4

**What it does:** the whole frozen pipeline (2 Gemma passes + Qwen + text prior) in one 12 h offline session, the same way the organizers will run it. Partho runs the same notebook. Two runs, so one failure can't leave us without a result.

1. Open the link. The title must be **Onneshon Offline v4** (not "...Test"). The first code cell must show `SMOKE_TEST = False`.
2. **Copy & Edit**. Check on the right: **GPU T4 x2**, **Internet Off**. The inputs are already attached (`onneshon-package-1/2/3`, Gemma 4 model, competition data). **Change nothing in the code.**
3. **Save Version → Save & Run All (Commit)**.
4. **Straight away**, share your copy with `muhtasimsyed001` ("Can view"), so Apon can watch its log. Then you can close the tab.
5. Don't submit anything yourself.

## Job 2, until the run ends: keep the current selection
If you have not done it yet: Kaggle → competition → **Submissions** → row **0.880445** (description "Kaggle blend C5 (onneshon-blend v6)…") → tick **"Select this submission to be scored for your final leaderboard score"** → **Save**. This is the safe choice until a single-session result exists.

## Job 3, this evening (about 19:30–23:00 BDT): switch the selection
When a run finishes, Apon checks that it is COMPLETE, under 12 h and gives (almost) the same answers. With the team's OK, he submits its `submission.csv`. Its description will start with **"Single-session offline v4"**.

Then please:
1. Untick the 0.880445 row and tick the new **"Single-session offline v4"** row → **Save**.
2. **Do this before 23:30 BDT.** Only you (team leader) can, and the competition closes at 23:59.

If no single-session row appears by 23:00, keep 0.880445 selected.
