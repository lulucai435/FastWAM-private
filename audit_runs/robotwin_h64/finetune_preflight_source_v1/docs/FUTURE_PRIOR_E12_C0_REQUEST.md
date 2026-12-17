# Fast-WAM Previous-Action Prior

## Experiment C0 — E12 Causal Partial-Future Reliability Audit

## 1. Current direction

We are no longer pursuing dynamic-\(N\) as the main research direction.

The current goal is to use the previous action tail

$$
p_t
$$

as either:

1. the action itself;
2. a lightly-noised action prior followed by small refinement;
3. or fall back to full Fast-WAM regeneration when the prior is stale.

The intended final policy structure is:

$$
\boxed{
R_t
\rightarrow
\begin{cases}
\text{directly reuse }p_t,\\
\text{lightly perturb }p_t\text{ and refine},\\
\text{discard }p_t\text{ and fully regenerate}.
\end{cases}
}
$$

Here \(R_t\) is a runtime estimate of whether the previous world prediction remained consistent with the realized world.

Do not implement these interventions yet.

The immediate experiment only asks whether a **causal reliability signal is available at replanning time**.

---

# 2. Existing evidence

## Previous-action redundancy

Released Fast-WAM:

$$
H=32,\qquad E=10.
$$

After executing the first 10 actions:

$$
p_{t+10}=A_t[10:32].
$$

The previous E10 redundancy audit used:

* 12 tasks;
* 37 episodes;
* 545 consecutive replanning transitions.

For the first 4 aligned actions:

$$
e^{K4}
=
\operatorname{RMSE}
\left(
A_t[10:14],
A_{t+10}[0:4]
\right).
$$

Results:

* mean = 0.0671;
* median = 0.0319;
* 89.5% of transitions have \(e^{K4}<0.1\);
* all 12 tasks have median \(e^{K4}<0.1\).

Therefore:

$$
\boxed{
\text{previous action tails contain substantial near-future redundancy}
}
$$

but stale states exist.

---

## Previous-action warm-start evidence

Previous experiments already tested:

$$
x_{\sigma}
=
(1-\sigma)p_t+\sigma\epsilon
$$

with:

$$
\sigma=0.75.
$$

At low NFE, using the previous-action prior improved approximation to standard Full Fast-WAM output.

However:

* zero-prior initialization at lower \(\sigma\) already explained part of the gain;
* true \(p_t\) was not uniformly better across all tasks;
* stale priors could cause severe degradation.

Therefore:

$$
\boxed{
p_t\text{ should be conditional, not unconditional}
}
$$

and the key missing problem is **prior trust / staleness detection**.

---

## E16 future-residual audit

A separate E16 observational audit established that one-shot Video-DiT future prediction residual contains information about action-tail reliability.

At planning time:

$$
o_t\rightarrow KV_t.
$$

Reuse \(KV_t\) and insert pure noise into the first future Video-DiT latent slot at:

$$
\sigma=1.
$$

Using the verified flow parameterization:

$$
x_\sigma=(1-\sigma)z+\sigma\epsilon,
$$

$$
v=\epsilon-z,
$$

the one-shot future prediction is:

$$
\hat z_1=\epsilon-\hat v_1.
$$

The first future latent slot corresponds to the causal-VAE encoding of:

$$
o_{t+4},\quad
o_{t+8},\quad
o_{t+12},\quad
o_{t+16}.
$$

Therefore a complete native latent ground truth:

$$
z_1^{GT}
$$

requires rollout to \(t+16\).

E16 result for primary \(R_{L2}\):

$$
\rho_{\text{pooled}}=0.470561,
$$

$$
\rho_{\text{task-demeaned}}=0.400126,
$$

$$
\mathrm{AUROC}=0.748277.
$$

Correct predicted/realized future pairing was important; mismatching futures reduced correlation close to zero.

This supports:

$$
\boxed{
\text{future prediction mismatch contains state-dependent information about }p_t\text{ staleness}
}
$$

but E16 is not the desired online control point.

Matched 36-episode success:

$$
E10: 35/36,
$$

$$
E16: 33/36.
$$

The problem is conceptual:

$$
\boxed{
\text{waiting until }t+16\text{ means blindly executing six extra actions before deciding whether }p_t\text{ was trustworthy}
}
$$

Therefore E16 should remain a proof-of-principle measurement.

---

# 3. Why E12

Video-DiT's native sampled future RGB times are:

$$
t+4,\quad t+8,\quad t+12,\quad t+16.
$$

E10 is awkward because the latest native predicted frame available before replanning is \(t+8\).

Instead test:

$$
\boxed{E=12}.
$$

Now the controller replans exactly at a native predicted future timestamp:

$$
t+12.
$$

The experiment can therefore compare the realized future trajectory up to the exact replanning point:

$$
o_{t+4},\quad o_{t+8},\quad o_{t+12}
$$

against the corresponding one-shot Video-DiT prediction.

The scientific question is:

$$
\boxed{
\textbf{Does future consistency available exactly at }t+12
\textbf{ reveal whether }p_{t+12}\textbf{ remains trustworthy?}
}
$$

---

# 4. Fixed Fast-WAM protocol

Keep normal action generation unchanged:

$$
H=32,
$$

$$
N=10,
$$

released sigma shift \(=5\),

same Action-DiT sampler,

same RNG conventions,

same gripper behavior,

same observation preprocessing,

same model checkpoint.

Change only:

$$
\boxed{E=12}.
$$

Each control cycle:

$$
o_t
\rightarrow
A_t=[a_t^1,\ldots,a_t^{32}]
$$

execute:

$$
a_t^{1:12},
$$

then replan from:

$$
o_{t+12}.
$$

Residuals must never alter executed actions.

This is observational only.

---

# 5. Normal inference path

At planning state \(t\):

$$
o_t
\rightarrow
z_0
\rightarrow
\text{Video-DiT prefill}
\rightarrow
KV_t.
$$

Action DiT normally consumes:

$$
KV_t+\text{text}+\text{action noise}
$$

and generates:

$$
A_t.
$$

Do not change normal action generation.

The probe must:

* reuse already-computed \(KV_t\);
* not repeat observation prefill;
* not call Action DiT;
* not modify action RNG state.

---

# 6. One-shot future probe

Use the exact probe path already validated in the E16 experiment.

Insert a pure Gaussian future latent at the native first-future-slot position:

$$
x_{\sigma=1}^{future}=\epsilon_p.
$$

Run one Video-DiT future forward:

$$
(KV_t,\epsilon_p,\sigma=1)
\rightarrow
\hat v_1.
$$

Using the verified parameterization:

$$
\boxed{
\hat z_1=\epsilon_p-\hat v_1
}
$$

This represents the one-shot prediction for the first future latent block covering the future sampled RGB sequence:

$$
t+4,\ t+8,\ t+12,\ t+16.
$$

Reuse the existing E16 implementation rather than introducing a new probe definition.

---

# 7. Decode the predicted future

Feed:

$$
[z_0,\hat z_1]
$$

through the existing causal Video-VAE decoder.

Verify the exact decoder indexing in code/runtime before analysis.

The expected decoded temporal sequence conceptually corresponds to:

$$
\hat o_t,
\hat o_{t+4},
\hat o_{t+8},
\hat o_{t+12},
\hat o_{t+16}.
$$

For the E12 online signal, only use:

$$
\boxed{
\hat o_{t+4},
\hat o_{t+8},
\hat o_{t+12}
}
$$

No quantity depending on \(t+16\) may enter the primary analysis.

---

# 8. Real rollout

Execute the actual action prefix:

$$
a_t^{1:12}.
$$

Save lossless observations at:

$$
\boxed{
o_t,\quad
o_{t+4},\quad
o_{t+8},\quad
o_{t+12}
}
$$

using the same camera streams as Fast-WAM.

At:

$$
t+12
$$

perform normal Full Fast-WAM replanning and obtain:

$$
A_{t+12}.
$$

Verify:

* env-step difference exactly 12;
* previous rollout endpoint equals next planning observation;
* probe does not alter environment;
* probe does not alter action output;
* no \(t+16\) information is used.

---

# 9. Previous-action prior at E12

After executing 12 actions:

$$
\boxed{
p_{t+12}=A_t[12:32]
}
$$

which contains 20 unexecuted old actions.

Primary action-prior reliability target:

$$
\boxed{
e_{12}^{K4}
=
\operatorname{RMSE}
\left(
A_t[12:16],
A_{t+12}[0:4]
\right)
}
$$

in the same normalized action space used previously.

Also log:

$$
\boxed{
e_{12}^{full20}
=
\operatorname{RMSE}
\left(
A_t[12:32],
A_{t+12}[0:20]
\right)
}
$$

Keep the existing descriptive reliability threshold:

$$
e_{12}^{K4}<0.1.
$$

Do not tune it.

---

# 10. Partial-future reliability signal

Do not require a complete \(z_1^{GT}\).

At \(t+12\), compare only prediction timestamps that have actually occurred.

Define:

$$
R_4
=
d(
\hat o_{t+4},
o_{t+4}
),
$$

$$
R_8
=
d(
\hat o_{t+8},
o_{t+8}
),
$$

$$
\boxed{
R_{12}
=
d(
\hat o_{t+12},
o_{t+12}
)
}
$$

and accumulated prefix residual:

$$
\boxed{
R_{4:12}
=
\frac{
R_4+R_8+R_{12}
}{3}.
}
$$

The main quantities are:

$$
R_{12}
$$

and:

$$
R_{4:12},
$$

because both are fully causal and available exactly at replanning time.

---

# 11. Residual representations

Do not rely only on raw pixel L2.

At minimum evaluate:

## RGB-space

Fixed image-space RMSE / normalized L2 between aligned predicted and realized RGB frames.

Do not perform registration, fitting, or learned correction.

## Frozen policy-relevant feature space

Prefer an already-existing frozen representation inside the Fast-WAM stack.

The feature extractor must:

* be frozen;
* receive predicted and realized RGB identically;
* use no future information beyond the evaluated timestamp;
* require no training;
* not add a new large external backbone unless unavoidable.

Document exactly what representation is used.

If there is no clean existing feature-space path, complete RGB-space analysis first instead of inventing a new model.

---

# 12. Probe seeds

Reuse fixed probe seeds:

$$
0,1,2,3
$$

for direct comparability with E16.

Keep per-seed residuals.

Primary multi-seed result may average the four scalar residuals.

Also report seed0 alone.

Measure:

* pairwise seed Spearman;
* seed0 vs four-seed mean;
* per-seed correlation with \(e_{12}\).

Do not select a best seed.

---

# 13. Evaluation dataset

Use the same matched evaluation structure:

* LIBERO-10 task0/1/2;
* LIBERO-Goal task0/1/2;
* LIBERO-Object task0/1/2;
* LIBERO-Spatial task0/1/2;
* initial states / episode IDs 0,1,2.

Total:

$$
12\times3=36\text{ episodes}.
$$

Retain failed episodes.

Do not replace failures.

Record E12 success rate, but this experiment is not an E-sweep study.

---

# 14. Primary statistics

For each signal:

$$
R_4,\quad R_8,\quad R_{12},\quad R_{4:12}
$$

evaluate against:

$$
e_{12}^{K4}.
$$

Report:

* pooled Spearman;
* per-task Spearman;
* task-demeaned Spearman.

For reliability classification:

$$
Y=\mathbf 1[e_{12}^{K4}<0.1].
$$

Use:

$$
-R
$$

as the reliability score.

Report:

* AUROC;
* AP;
* reliable-class fraction.

Do not train a classifier.

---

# 15. Important temporal analysis

Explicitly compare:

$$
R_4\leftrightarrow e_{12},
$$

$$
R_8\leftrightarrow e_{12},
$$

$$
R_{12}\leftrightarrow e_{12},
$$

$$
R_{4:12}\leftrightarrow e_{12}.
$$

This answers whether reliability information becomes stronger as the realized trajectory approaches the replanning point.

A plausible but non-required pattern is:

$$
R_4
<
R_8
<
R_{12}
$$

in predictive usefulness.

Do not tune the experiment to enforce this ordering.

---

# 16. Controls

## Observation-drift baseline

Measure simple realized-state change, using the same style of drift baseline from E16 where possible.

Compare:

$$
\text{actual visual drift}
$$

against:

$$
e_{12}.
$$

We want to know whether prediction error matters beyond merely observing that the scene changed.

---

## Wrong-future pairing

Recompute residuals after mismatching:

$$
\hat o_i
$$

with realized frames from another transition:

$$
o_j,\qquad i\neq j.
$$

Do:

* global derangements;
* within-task derangements.

Keep:

$$
e_i
$$

attached to source transition \(i\).

Correct predictive pairing should substantially outperform mismatched pairing if the signal is genuinely prediction-specific.

---

## Task controls

Report:

* pooled;
* per-task;
* task-demeaned.

Do not rely only on aggregate LIBERO-10-heavy results.

---

# 17. Strict causality rule

At \(t+12\), the score may use only:

$$
o_{t+4},\quad
o_{t+8},\quad
o_{t+12}.
$$

It must not use:

$$
o_{t+16}
$$

or any complete future latent requiring \(t+16\).

Any \(t+16\) quantity may only be recorded as an offline diagnostic and must not enter the primary E12 signal.

---

# 18. What NOT to do

Do not implement:

* direct \(p_t\) reuse;
* \(p_t\)-conditioned action execution;
* lightly-noised action initialization;
* adaptive \(\sigma_{\text{start}}\);
* dynamic \(N\);
* learned reliability prediction;
* trained thresholds;
* action modification based on \(R\);
* speedup claims.

This experiment is purely about whether the online causal signal exists.

---

# 19. Scientific interpretation

The experiment should answer:

$$
\boxed{
\textbf{Can already-realized future prediction consistency at the exact replanning point identify whether the unexecuted old action tail remains valid?}
}
$$

If successful, the next project stage is no longer an \(N^*\) predictor.

The next method experiment becomes:

$$
\boxed{
R_t
\rightarrow
\begin{cases}
\text{reuse }p_t,\\
\text{lightly-noised }p_t\text{ + refinement},\\
\text{full regeneration}.
\end{cases}
}
$$

The intended interpretation is:

$$
R_t\text{ small}
\Rightarrow
\text{world evolved as predicted}
\Rightarrow
p_t\text{ likely trustworthy}.
$$

$$
R_t\text{ large}
\Rightarrow
\text{world deviated from prediction}
\Rightarrow
p_t\text{ likely stale}.
$$

---

# 20. Required outputs

Produce:

1. exact E12 rollout protocol;
2. verification of decoder temporal indexing;
3. matched 36-episode success summary;
4. per-transition:

   * \(e_{12}^{K4}\);
   * \(e_{12}^{full20}\);
5. per-seed residuals:

   * \(R_4\);
   * \(R_8\);
   * \(R_{12}\);
   * \(R_{4:12}\);
6. pooled/per-task/task-demeaned Spearman;
7. AUROC/AP using fixed \(e<0.1\);
8. probe-seed stability;
9. observation-drift baseline;
10. global and within-task wrong-future pairing controls;
11. plots for:

* \(R_4\) vs \(e_{12}\);
* \(R_8\) vs \(e_{12}\);
* \(R_{12}\) vs \(e_{12}\);
* \(R_{4:12}\) vs \(e_{12}\);
* per-task primary residual;

12. explicit confirmation that no adaptive prior/\(\sigma\)/N intervention was used.

Preserve Experiment B artifacts unchanged.

---

# 21. Decision after this experiment

If E12 produces a stable causal reliability signal, stop doing further residual-only audits.

Proceed to the actual previous-action method:

$$
\boxed{
\text{world-consistency signal}
\rightarrow
\text{how much of }p_t\text{ to trust}
}
$$

with the target action behavior:

$$
\boxed{
\text{direct reuse}
\leftrightarrow
\text{light refinement}
\leftrightarrow
\text{full regeneration}.
}
$$

Dynamic \(N\) is not the research target in this branch.
