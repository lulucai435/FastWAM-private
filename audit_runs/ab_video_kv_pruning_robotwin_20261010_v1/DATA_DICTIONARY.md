# RoboTwin output field notes

- `task`: cohort task_index (0–11); the original RoboTwin task_block and per-state instruction are in INPUTS.json.
- `episode`: actual dataset episode_index. `episode_rank`: ordinal among the three selected episodes for that task; rank0 calibrates, ranks1/2 confirm.
- `state_id`: original frozen-cohort state ID, unchanged.
- `plan_index`: legacy CSV column name reused from the LIBERO harness; **on RoboTwin this stores frame_index**, not a policy replanning index. The original field is explicit in INPUTS.json.
- `keep`: requested number of Video keys retained by each pruned method. Full always retains all120; `selection_count` is120 for Full and60/30 for pruned methods.
- `mask_hash`: SHA256 of the ordered per-layer selected Video index tensors, including shape and dtype. Original attention mask intersection and preservation of Action KV are verified separately on every replay.
- `h32_rmse`: normalized action-output RMSE over32 positions and14 dimensions, against same-state plain full eager inference.
- `e10_*` / `e24_*`: metrics over the first10/24 positions. E24 corresponds to the existing RoboTwin replan_steps setting; no simulator execution occurs in this experiment.
- Gripper dimensions are6 (left) and13 (right). Combined gripper max_abs takes the maximum across both grippers and all positions in the named prefix. Arm RMSE excludes gripper coordinates.
- Range counts refer to normalized model outputs, not physical actuator saturation. They are also logged for Full.
- Summary intervals resample12 task groups, conditional on this reused cohort; they are not IID-state intervals or new-task validation.
