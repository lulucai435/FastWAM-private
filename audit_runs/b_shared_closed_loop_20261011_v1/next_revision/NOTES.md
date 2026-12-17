# Required next revision / acceptance work

These drafts are NOT loaded by active v1 jobs. Preserve active manifest/source.

Static review found a recovery gap: RoboTwin per-episode JSON is immutable, but native eval_policy rewrites the task-level _result_{clean,random}.txt timestamp after rereading completed episodes. Before full production evaluation, add completed_robotwin_task guard BEFORE model construction, verify all provenance/episode IDs/canonical scenes, and return an existing matching task result without changing its bytes. If episodes are all complete but result file absent, create only the missing final file from audited successes. Do not skip incomplete or mismatched tasks. This preserves task-level resumability and avoids repeatedly loading weights for already finished tasks.

Run smoke twice (in the corrected isolated revision), compare hashes+mtimes of immutable per-episode/task result files and count inference trace lines before/after; require no additional planning calls on complete episodes. Save RESUME_VERIFIED.json with code_sha and precise evidence for both benchmarks. On a partially completed task, confirm recovery runs only missing episode IDs and preserves the canonical Full scene/initialization plan.

Move LIBERO episode success journaling after required video writes, or separately record missing videos; currently a Spot interruption between journaling and video write can leave a completed episode without its expected video. Never rerun a completed episode solely for optional video without explicit accounting.

Strengthen final aggregate pairing audit to inspect saved canonical scene/initial-state evidence, not just equal seed/instruction columns. Per-episode success booleans, plan counts, code/checkpoint/prototype/protocol hashes, all planned task-condition coverage and numerical preflight evidence remain mandatory. Reporting tests v1 run separately on SCO CPU; no synthetic checks count as real SR.

Do not apply drafts to active jobs. First obtain actual preflight/smoke diagnostics, then consolidate necessary changes in a separate version with new immutable code manifest and isolated attempt outputs.

Draft implementation now present (AST checked only):
- completed_robotwin_task.py: validates complete episode provenance and planning traces; preserve_task_result atomically creates only absent native SR text, otherwise checks existing instruction/SR and preserves bytes/mtime.
- eval_policy.py: isolated copy with completed-task guard before model construction and immutable task result finalization. Intended future destination robotwin_source/third_party/RoboTwin/script/eval_policy.py; helper belongs in common/.
- eval_libero_single.py: isolated copy moves completed episode journal after successful rollout video write and records exact video_path. Intended future destination libero_source/experiments/libero/eval_libero_single.py.
- verify_resume.py: SCO-only executable audit reruns a completed native-manager smoke command, hashes protected episode/task/video/plan/canonical-pair artifacts before and after, and requires identical hashes, sizes and mtimes. Saves exact command and observed return code; failure evidence is retained. This verifies full completed-task replay; it does not claim to simulate partial interruption.

These drafts are NOT integrated into active v1 source, not unit-tested or real-GPU-tested, and are not evidence of passing resume. Consolidate into the next isolated runtime version after real GPU diagnostics, then rerun the same numerical/environment gates and actual resume audit. Reporting resume gate must inspect the detailed real before/after evidence instead of trusting only a passed marker.
