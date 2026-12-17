# B_shared closed-loop evaluation — preparation

Status: integration prepared; GPU preflight, smoke and full evaluation NOT yet complete.

The complete acceptance scope is USER_REQUIREMENTS.md. Existing selector, mot.py and fastwam.py are byte-identical to the validated per-benchmark pilot. Only policy integration, lifecycle/telemetry, episode journaling, pairing, output routing and recovery are added in isolated copies. Compilation remains disabled. No recalibration or training.

RoboTwin prototype SHA in the handoff has 63 characters; the original artifact and metadata agree on the full SHA ending f2e, recorded in PROTOTYPE_MANIFEST.json. No replacement bank.

LIBERO smoke: spatial task0 (seen), task3 (unseen), libero90 task0 (extension compatibility), one episode each for all three methods. RoboTwin smoke: adjust_bottle (seen), click_bell (unseen), both native conditions, one episode each for all three methods. Smoke outputs are separate from complete evaluations and never determine budgets.

Pairing preserves native LIBERO reset/set_init_state, recording and replaying initialization RNG and checking initial observation hashes. RoboTwin Full records native expert-admitted scene seeds, setup RNG, instruction, actor poses and initial RGB/proprio hashes; other methods recreate those exact scenes and fail on mismatch. Policy uses the original fixed seed42 per planning call. Resume reads only matching-provenance immutable episode records; missing episodes remain missing, never counted as failures.

Dataset block indices are not official RoboTwin task-list indices. CALIBRATION_TASK_MAPPING.json records the explicit mapping from all12 cohort tasks to official descriptions. Full RoboTwin tasks come from the native50-task YAML in original order.

Each worker uses one GPU and one concurrent model process. All real-model tests, environment rollouts, unit tests and result aggregation execute on SCO. Local work is source editing, syntax inspection and metadata hashing only.

Remaining: execute real model controls, validate simulator pairing and recovery, run smoke, then complete native managers for all methods/conditions including compatible LIBERO90. Produce complete SR/paired-task bootstrap/seen-unseen/runtime reports; never mark completion from integration or smoke alone.
