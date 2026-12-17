# Action–Video head audit protocol

This is an exploratory audit of the original current-observation Action-DiT path.
There is no head-semantic labeling, pruning, environment execution, training, or
future-video attention. The original request is preserved in REQUEST.md.

## Inputs and coverage

Use the existing frozen H32/N10 LIBERO states from all 12 tasks / 36 episodes in
BASELINE_REPLAY_INPUTS.json. Choose first, floor(plan_count/2), and last plan in
each episode, before observing attention: 108 states, retaining failed episodes.
Preserve the saved action noise, normalized proprioception, images, instruction,
flow state, timestep schedule and deltas. Verify file hashes and the exact
source snapshot, checkpoint and pretrained assets. No environment reruns.

Runtime obtains layer count, head count and head dimension from the loaded MoT,
action hidden dimension from Action-DiT, and video token grid from actual video
prepare output. Reject multiple video frames, future keys or non-H32 queries.
Camera order follows the production image processor (image then wrist_image),
with horizontal/vertical concatenation and camera count taken from runtime.
Grid regions describe token locations, not exclusive camera receptive fields:
VAE/video mixing can cross the seam. Text/proprio cross-attention is unprofiled.

## Diagnostic implementation and numerical controls

No edits to production sources. Run the frozen compiled model uninstrumented,
then a separate eager replay. A scoped wrapper around the eager action denoiser
intercepts only MoT mixed self-attention during the action step. It obtains
post-normalization and post-RoPE Q and K, computes FP32 softmax(QK^T/sqrt(d))
with the same attention mask, and returns the unchanged original SDPA result.
It restores all wrapped functions even on exceptions. Never compile a hook.

Each state runs compiled twice, plain eager, and eager with observer. Record
H32 RMSE, maximum absolute difference, first-4 RMSE for compiled repeat,
eager-vs-compiled, observer-vs-eager, and compiled-vs-saved. Stop if the observer
changes eager actions. Keep eager findings distinct from compiled numerics;
large eager/compiled drift limits any production-level interpretation. Compiled
warmup uses three ordinary calls. No inference-speed claims are made.

Store descriptors at every step/layer/head/action-position, plus query-averaged
conditional spatial maps. Features: video/action mass, normalized joint and
conditional-video entropy, conditional peak, per-camera unconditional mass and
conditional fraction, conditional camera x/y center and squared dispersion,
and camera-quadrant unconditional masses. Conditional values are zero for zero
mass; consult the corresponding masses. Coordinates use token centers in [0,1].

## Stability and exploratory selection

Report within-head condition variance against between-head mean variance,
both across all (layer,head) pairs and within each layer. Report separately
across task means, episode means, planning states, denoising steps, and all
state-step conditions. Report leave-one-condition-out Spearman head-rank
stability within layers; undefined constant ranks remain undefined.
Provide every head's mean descriptor, by-step/by-action-position summaries,
spatial maps, and state-level raw descriptors for inspection. State-level
pooled summaries weight states equally; episode selection gives each episode
three states. Repeated states/steps are not treated as IID significance samples.

Prespecified exploratory gates, not inferential significance tests:
On episode0, select at most one within-layer high/low pair per feature from
video_mass, camera0_fraction and video_entropy. Require range >=0.15,
within-head variance / inter-head variance <=0.25, and each extreme head
remaining in its corresponding quartile in >=80% of state-step observations.
Choose the largest-gap eligible layer for each feature. Confirm the same three
gates for those exact heads in episodes1/2; never replace failures with runners-up.
This gives at most six unique heads. No semantic group names are inferred.
Full raw descriptors remain available if this conservative gate misses other
patterns. Failure of the gate does not establish universal absence of function.

## Conditional intervention

Only confirmed pairs proceed. Use first/last sampled plans in episode2 for
all 12 tasks (24 states). For each selected head independently at all ten
steps: sham isolated-head SDPA with all keys, block all video keys, block
camera0 keys, block camera1 keys. Always retain action keys and the original
mask on retained keys. Other heads use the exact original attention result.
Selected heads recompute SDPA on only retained KV; no value-zeroing shortcut.
The sham quantifies head-isolation kernel differences. Compare each result to
both full eager inference and compiled inference in normalized seven-channel
H32 action units: H32 RMSE, max absolute difference, first-4 RMSE. Preserve
full action arrays. Inspect task consistency and paired high-vs-low contrasts,
not just whether either head's removal changes an action. A change common to
all groups is evidence of dependence, not distinct functional specialization.

## Run and completion

One single-GPU SPOT worker, four-hour process timeout plus30s kill grace,
zero automatic retries. Output is a unique directory inside this workspace.
At most10110 action denoiser evaluations: 3 warmups +432 profile calls +576
conditional intervention calls, ten steps each. No paid resource is submitted
until the concrete resource request is authorized under the cluster skill.

CPU tests validate attention math, masks, camera indexing, intervention
isolation, hook restoration and selection/variance logic. They do not prove
real-model dimensions, GPU correctness or any scientific finding.

The runner produces REPORT_DRAFT.md, never an automatic scientific verdict.
After it completes, independently verify all108 states, every layer/head/step,
controls, group confirmation, intervention coverage, and the source hashes.
Inspect actual representative head patterns and cross-task action-effect
contrasts; create a short REPORT.md with the seven requested items and
**Stable functional head specialization: YES / PARTIAL / NO**. Clarify limited
scope if the evidence does not support a global verdict. Do not mark the goal
complete until that report is supported by actual GPU artifacts.
