# Scene generation repair amendment v3

Continue the full B_shared closed-loop objective with the user's later20-trial amendment and RoboTwin priority. All50 native tasks, clean/randomized conditions, Full/B_shared_50/B_shared_25, H32/N10/E24 and keep120/60/30 remain fixed. LIBERO default40 and separate90 extension remain in the overall objective, currently deferred.

Frozen policy, backbone, checkpoint, stats, prototypes, selector, masks, attention implementation and normalization are unchanged. The isolated RoboTwin overlay copies clutter bounds at entry to get_cluttered_table, preventing mutable-default drift. This corrects a scene-generation bug confirmed in GPU diagnostic pt-ldvsbux3; it deliberately supersedes corrupted scene initialization for affected conditions, with provenance explicit.

Adopt only previously completed records passing trace, provenance, pairing and video-existence checks. Exclude all old randomized records/canonical initialization for dump_bin_bigbin and put_bottles_dustbin; regenerate those conditions from seed42 using the corrected native admission logic for all methods. Exclude the known duplicate-trace Full click_bell/randomized episode4, preserve its canonical initialization, and rerun it. Preserve all original artifacts and hashes in the old output; the new report must not count excluded historical rows. New records carry scene_fix_sha and language_candidate_budget. Reused records preserve their original base/replay provenance.

Language candidate count remains100 only for identical canonical scenes adopted from the original100-trial parent; new scenes use20. Sampling equality, original initial camera/proprio hashes, actor poses and stability checks remain strict. No outcome-based sample selection.

SCO CPU tests execute the real patched clutter function's mutation/early-return path for repeated calls and caller-supplied lists; adoption runs only on SCO. Then six real closed-loop smoke episodes (both affected tasks × three methods, randomized) must pass source, selection lifecycle, exact canonical pairing and finite-action checks. Smoke outcomes cannot choose pruning budgets. Complete benchmark execution requires this scene-fix gate plus all original real model controls.

Full and both B methods use two fixed task-index shards [0::2]/[1::2], each25 tasks ×2 conditions ×20=1000episodes. There is no cross-pool overlapping task output or dependence on unreliable AFS flock. B waits for the corresponding Full canonical initialization. Formal attempts are bounded at8hours to reduce repeated checkpoint loading, keep durable episode recovery, and must be replaced only after authoritative terminal status.

This folder is incomplete until all required counts and final real SR/seen-unseen/paired/task-bootstrap/latency/integrity reports are generated. CPU checks and six smoke episodes alone do not fulfill the objective.
