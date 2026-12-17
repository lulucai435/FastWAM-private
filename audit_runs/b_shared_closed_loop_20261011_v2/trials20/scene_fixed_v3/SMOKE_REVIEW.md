# Real corrected-scene smoke review

SCO pt-0lu509xg SUCCEEDED on2026-10-12 at13:50:21+08, after starting13:16:51+08. Actual worker reported H10080GB and PyTorch2.7.1+cu128. Six real episodes completed; scene manifest7db4e3f24d1be1b0af529ed836a54d47e69dad2f98d018a6ee1b1016d386234d. The gate independently checked revision, nonempty runtime, selector lifecycle and canonical pairing for every episode.

|Task / randomized|Canonical seed|Full|B_shared_50 (keep60)|B_shared_25 (keep30)|
|---|---:|---|---|---|
|dump_bin_bigbin|4300000|success,276steps/12plans|success,291steps/13plans|success,286steps/12plans|
|put_bottles_dustbin|4300002|success,839steps/35plans|failure,1700steps/71plans|failure,1700steps/71plans|

These are a six-episode implementation smoke, not the full benchmark SR. Both pruning budgets remain fixed and all tasks continue regardless of these outcomes.

## Expert-admission exception reviewed

The Full put_bottles log includes IndexError at put_bottles_dustbin.play_once line116, called by eval_policy.py line301 during native expert admission. The native exception branch closes the candidate environment, increments now_seed and continues before accepted-seed counting, canonical writing or policy inference. Admission RNG artifacts exist for4300000,4300001,4300002. The accepted canonical and all three completed policy records use4300002. The log does not identify which earlier candidate raised this particular exception; do not assign it to a specific rejected seed without additional evidence.

Thus the traceback belongs to a rejected expert-admission candidate, not an exception inside the completed policy episode. It is not counted as SR failure or successful policy episode. The original benchmark filtering logic is preserved. The completed Full record is backed by35 policy replans and839 environment steps; both pruned records completed71 replans/1700steps on the same accepted initial scene.

## Continuation

Six disjoint formal shards are recorded in FORMAL_JOBS.json. Each method covers50 tasks×2conditions×20episodes=2000; allmethods6000. Existing valid536Full+380B50+380B25 records are resumed. Scene smoke records remain excluded from formal SR. Eachshard uses the checked resume_artifacts_v1 wrapper and a unique attempt archive; no duplicate output writers or cross-worker flock.
