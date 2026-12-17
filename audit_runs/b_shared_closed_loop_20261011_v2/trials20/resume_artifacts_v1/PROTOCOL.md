# Attempt-level trace provenance

Frozen runtime inference and selectors remain unchanged. The runtime appends planning rows to a trace file and resets only its in-memory list at episode start. An interrupted episode can therefore leave a partial trace that would be appended again on retry.

Before a retry, query SCO and confirm the previous writer for the exact stage/method/shard is terminal. Do not run the preparation concurrently with a live writer. `robotwin_worker.sh METHOD SHARD UNIQUE_ATTEMPT` is the formal scene-fixed RoboTwin wrapper. It requires the real six-episode scene gate and checked helper manifest, checks all completed traces in its disjoint25-task shard, and copies/hash-verifies unfinished traces to a unique attempt archive before removing their old working copies. The original frozen scene worker then runs unchanged. All completed episode JSON and trace files remain untouched. Raw incomplete bytes and their hashes remain in the archive, including malformed last lines from interruption.

Deferred LIBERO20 uses the same utility within its stage/method launcher, before native manager startup. No LIBERO GPU is launched by these checks. An archive is not a task outcome and is never included in SR.

The sole documented historical exception is byte-pinned in KNOWN_ATTEMPTS.json: LIBERO Full/spatial task4/episode15. Its first8 trace rows form a prior attempt; its last13 match the completed journal exactly, with plan IDs restarting at0. No raw file is edited. Completed runtime statistics use the13 journal rows. Any different hash, missing fields, changed identity, altered final segment, or unregistered trace mismatch is rejected. The known concurrent RoboTwin click_bell trace conflict is not granted this exception and remains excluded for rerun.

The reporting revision explicitly begins traversal at each benchmark directory, including symlinked adopted LIBERO data and the separateLIBERO90 stage. New CPU checks cover synthetic failure cases and audit real stored metadata; they do not establish new GPU rollout or full SR.

Future formal submission command (unique attempt names, one writer per shard):

`timeout --signal=TERM --kill-after=60s 29400 bash /data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2/trials20/resume_artifacts_v1/robotwin_worker.sh Full 0 SCENE_FULL_S0_A1`

Use the corresponding method and shard for all six jobs, after actual scene smoke completion. This wrapper is not for the currently pending initial smoke job.
