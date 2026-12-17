# Fast-WAM Action–Video Head Functional Audit

## Goal

Explore whether different Action-DiT attention heads have stable functional
specialization when retrieving information from current observation KV.

This is exploratory.

Do NOT connect it to reuse / Dynamic-N / future-KV yet.
Do NOT assume semantic labels such as "object head" or "static head".

Main question:

Do different (layer, head) pairs exhibit stable and distinct Action->Video
attention behaviors across tasks, states and denoising steps?

---

## Setup

Use original/current-KV Fast-WAM action path:

Q_action -> [KV_video_current, KV_action]

Action does NOT attend future1/future2.

Prefer existing frozen LIBERO planning states; avoid environment reruns initially.

Inspect actual model dimensions/head counts from runtime; do not hardcode them.

---

## Phase 1: Head behavior profiling

For each Action-DiT layer/head, characterize attention over:

1. video tokens vs action tokens
2. different camera/spatial regions within video
3. action-token position in the 32-step chunk
4. denoising step 1..10
5. task / episode / planning state

Useful statistics:

- video attention mass
- action-self attention mass
- per-camera attention mass
- attention entropy / concentration
- spatial center / dispersion if useful

Produce a descriptor per (layer, head), e.g.

z_lh = [
  video_mass,
  action_mass,
  camera_masses,
  entropy,
  ...
]

Do not assign semantic names yet.

---

## Phase 2: Stability

Check whether the same head keeps similar behavior across:

- tasks
- episodes
- planning states
- denoising steps

Report:

- intra-head variation
- inter-head variation
- head-ranking stability
- clustering / PCA only if useful

We want to know whether:

intra-head variation << inter-head variation

as in the Forcing-KV style hypothesis.

---

## Phase 3: Light functional intervention

Only if stable head groups appear.

For selected heads, run diagnostic ablations such as:

- block video KV for this head, keep action KV
- mask one camera / spatial region for this head

Then compare against full inference:

- action RMSE
- max action difference
- optionally first-k action RMSE

No closed-loop rollout required initially.

Attention visualization alone is NOT enough to claim function;
intervention is needed for functional evidence.

---

## Important implementation constraint

Profiling must not silently change production inference behavior.

FlashAttention may not expose attention maps directly.

Prefer a separate diagnostic path that recomputes attention weights from Q/K
for saved states, rather than modifying the production compiled graph.

If instrumentation changes outputs, quantify it and keep the diagnostic result
separate from production numerics.

---

## Output

Short report:

1. exact profiling implementation
2. actual layer/head dimensions
3. representative head behavior patterns
4. stability across task/state/denoising step
5. whether clear stable head specialization exists
6. selected intervention results
7. verdict:

Stable functional head specialization:
YES / PARTIAL / NO

Do not propose pruning yet unless the evidence clearly supports it.