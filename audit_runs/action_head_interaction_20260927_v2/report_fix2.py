"""Render the completed, independently reviewed v2 evidence."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path

def read(root,name):return json.loads((root/name).read_text())
def fmt(x,d=4):return 'undefined' if x is None else f'{x:.{d}f}'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('result',type=Path);a=ap.parse_args();r=a.result
 raw=read(r,'RAW_COMPLETE.json');ctrl=read(r,'numerical_controls.json');st=read(r,'stability_summary.json')
 noise=read(r,'noise_probe.json');review=read(r,'INDEPENDENT_REVIEW.json');sel=read(r,'selection.json');run=read(r,'runtime.json')
 matrices=read(r,'matrix_comparison.json')
 assert review['status']=='pass' and raw['diagnostic_calls']==144
 assert all(ctrl[k] for k in ('all_main_actions_equal_eager','all_main_rng_unchanged',
   'all_probe_actions_equal_eager','all_probe_rng_unchanged'))
 lines=['# FastWAM Action-DiT head information-interaction audit v2','',
  '**Status: complete; descriptive audit.** 108 frozen states and 36 fixed-observation noise probes, '
  'all 30×24 heads, 10 steps and 32 action positions. No rollout, training, ablation or production compiled edit.','',
  'The observer returned the original SDPA output. All 108 main actions equaled saved plain eager actions bitwise; '
  'all 36 probe actions equaled their newly saved plain eager references. CPU and CUDA RNG states were unchanged.','',
  '## Numeric controls','',
  '| Check | Maximum error |','|---|---:|']
 for k,v in ctrl['gates'].items():lines.append(f'| {k} | {v:.7g} |')
 lines+=['',f"Independent NumPy replay: {review['snapshots']} actual Q/K/V snapshots ×32 queries. "
         f"The saved FP32 probability matches independent FP32 arithmetic within {review['max_probability_error']:.7g}; "
         f"the maximum FP32 descriptor difference is {review['max_descriptor_error']:.7g}. "
         f"A separate FP64 reconstruction differs from saved FP32 probability by at most "
         f"{review['max_fp64_vs_saved_probability_error']:.7g}, within the input-specific score-roundoff bound; "
         f"key descriptor difference is at most {review['max_fp64_descriptor_difference']:.7g}. "
         'The original frozen reviewer stopped on a direct FP64-versus-FP32 5e-6 comparison; '
         'the post-collection correction distinguishes the two arithmetic precisions and preserves that failure log. '
         'FP32 explicit attention and BF16 SDPA are recorded separately; equality was not assumed.','',
         '## Source allocation and output combination','',
         'Video/action mass is a normalized attention allocation. The projected video norm share measures the '
         'size of the separately projected weighted-V component before downstream block operations. Neither '
         'is a causal action-effect share. The table gives state-equal means over discovery and validation.','',
         '| Head | Video mass discovery / validation | Projected share discovery / validation | Source cosine validation | Cancellation validation |',
         '|---|---:|---:|---:|---:|']
 for x in st['selected_heads']:
  def pair(name):return f"{fmt(x[name]['discovery']['mean'])} / {fmt(x[name]['validation']['mean'])}"
  lines.append(f"| L{x['layer']}/H{x['head']} | {pair('video_mass')} | {pair('projected_video_norm_share')} | "
   f"{fmt(x['source_cosine']['validation']['mean'])} | {fmt(x['cancellation_ratio']['validation']['mean'])} |")
 video_variation=sorted(st['selected_heads'],key=lambda x:x['video_mass']['validation']['sd'] if x['video_mass']['validation']['sd'] is not None else -1)
 most_stable=video_variation[0];most_variable=video_variation[-1]
 lines+=['',f"Among selected heads, the smallest validation state SD of video mass is L{most_stable['layer']}/H{most_stable['head']} "
  f"({fmt(most_stable['video_mass']['validation']['sd'])}); the largest is L{most_variable['layer']}/H{most_variable['head']} "
  f"({fmt(most_variable['video_mass']['validation']['sd'])}). These extremes are descriptive, not a head taxonomy."]
 projected=[x for x in st['selected_heads'] if x['projected_video_norm_share']['validation']['mean'] is not None]
 if projected:
  separation=max(projected,key=lambda x:abs(x['projected_video_norm_share']['validation']['mean']-x['video_mass']['validation']['mean']))
  lines.append(f"The largest selected-head validation difference between mean projected share and mean raw mass is "
   f"L{separation['layer']}/H{separation['head']}: "
   f"{fmt(separation['projected_video_norm_share']['validation']['mean']-separation['video_mass']['validation']['mean'])}.")
 cancelled=[x for x in st['selected_heads'] if x['cancellation_ratio']['validation']['mean'] is not None]
 if cancelled:
  most_cancelled=min(cancelled,key=lambda x:x['cancellation_ratio']['validation']['mean'])
  lines.append(f"The smallest selected-head validation mean cancellation ratio is L{most_cancelled['layer']}/H{most_cancelled['head']} "
   f"({fmt(most_cancelled['cancellation_ratio']['validation']['mean'])}), with mean source cosine "
   f"{fmt(most_cancelled['source_cosine']['validation']['mean'])}. Values refer to projected source vectors, "
   'not final action changes.')
 lines+=['','Action-query position dependence for selected heads (all-state mean video mass range across 32 positions):','',
  '| Head | Minimum | Maximum | Range |','|---|---:|---:|---:|']
 for x in st['selected_heads']:
  p=[y for y in x['query_position_profiles']['video_mass'] if y is not None]
  lines.append(f"| L{x['layer']}/H{x['head']} | {fmt(min(p))} | {fmt(max(p))} | {fmt(max(p)-min(p))} |")
 lines+=['','These are summaries; per-state, step and query values and the original joint P are archived. '
  'Invalid low-mass conditional rows and near-zero vector ratios are excluded with saved validity masks.','',
  'Threshold sensitivity (valid video mass and projected share):','',
  '| Video-mass cutoff | Mean state coverage | Mean raw mass | Mean projected share |','|---:|---:|---:|---:|']
 for x in ctrl['thresholds']:
  lines.append(f"| {x['threshold']:.0e} | {fmt(x['coverage']['mean'])} | {fmt(x['video_mass']['mean'])} | {fmt(x['projected_share']['mean'])} |")
 lines+=['','## Within-source connections and held-out validation','',
  'The action→action matrix retains all 32 query and key positions. Self, non-wrapping distance-1/2 neighbor, '
  'earlier/later, index distance and incoming-column top1 are separate. Video matrices retain every 32×98 '
  'query/key value, including per-camera local 7×7 coordinates. The camera boundary follows actual '
  'crop/resize, horizontal concatenation and row-major patch flattening; token locations are not semantic labels '
  'or exclusive camera receptive fields.','']
 lines+=['| Head | Action self+near validation | Incoming top1 validation | Video query JS validation |',
  '|---|---:|---:|---:|']
 for x in st['selected_heads']:
  lines.append(f"| L{x['layer']}/H{x['head']} | {fmt(x['self_plus_near']['validation']['mean'])} | "
   f"{fmt(x['incoming_top1_mass']['validation']['mean'])} | {fmt(x['video_query_js']['validation']['mean'])} |")
 low=sorted(st['selected_heads'],key=lambda x:x['video_mass']['validation']['mean'])[:3]
 labels=', '.join(f"L{x['layer']}/H{x['head']} ({fmt(x['video_mass']['validation']['mean'])})" for x in low)
 lines+=['',f'The three lowest video-mass selected heads, ranked within this displayed subset, are {labels}. '
  'Their self/near and incoming-column statistics above describe chunk-internal reading; complete matrices '
  'distinguish a shared column from query-local structure. Earlier/later refer only to positions within the '
  'predicted chunk. This ranking is not a head category.']
 for x in st['selection_validation']:
  if 'winner' in x and x['winner'] is None:
   lines.append(f"- {x['metric']}: no eligible discovery pair. {x['reason']}");continue
  if x['phase']=='validation':
   lines.append(f"- {x['metric']}: L{x['layer']} H{x['low']}→H{x['high']}, validation "
    f"mean gap {fmt(x['gap']['mean'])}; direction retained in {x['positive_states']}/{x['state_count']} "
    f"states and {x['positive_tasks']}/{x['task_count']} tasks. "
    f"Counterexample states: {[z['state_id'] for z in x['counterexamples']] }.")
 lines+=['','The selection was made only on episode 0, with fixed coverage rules; episodes 1–2 were held out. '
  'A stable matrix entropy does not imply stable top1 column index. Representative full matrices and top1 '
  'indices are in `representative_matrices/`, including individual discovery and validation states.','',
  '| Head | Validation state | Video matrix JS | Action matrix JS | Changed incoming-column steps / 10 |',
  '|---|---:|---:|---:|---:|']
 for x in matrices['records']:
  lines.append(f"| L{x['layer']}/H{x['head']} | {x['validation_state']} | "
   f"{fmt(x['video']['mean_js']['mean'])} | {fmt(x['action']['mean_js']['mean'])} | "
   f"{x['top1_action_column_changed_steps']} |")
 lines+=['','These matrix comparisons retain each action query. A nonzero JS or changed incoming column is a '
  'counterexample to a claim that the complete connection pattern is fixed, even if mean mass or entropy is stable.']
 lines+=['','## Stability and fixed-observation noise','',
  'Variance was partitioned along the balanced task→episode→state→step nesting per head; the between-head '
  'comparison is computed within each layer. Query positions remain separate, and no IID p-values are used.','',
  '| Metric | Task var | Episode var | State var | Step var |','|---|---:|---:|---:|---:|']
 for name,x in st['variance_partition'].items():
  c=x['mean_within_head'];lines.append(f"| {name} | "+' | '.join(fmt(y['mean'],6) for y in c)+' |')
 lines+=['',f"Noise probes: {len(noise['tasks'])} fixed-observation task states × 3 independent noise seeds. "
  f"The largest selected-head absolute change in step-mean video mass was "
  f"{max(x['max_abs_noise_delta_video_mass'] for x in noise['heads']):.4f}. "
  'This is stochastic sensitivity, not observation-effect identification.','',
  '## Figures and raw evidence','',
  '- `figures/*_source.png`: state-equal step profiles and individual-state step×query maps.','',
  '- `figures/*_connections.png`: individual-state full matrices and true preprocessed RGB with camera-local overlays.','',
  '- `figures/stability_and_noise.png`: state and fixed-observation noise variation.','',
  'Every recorded P matrix and descriptor is in `per_state_descriptors/`; original Q/K/V snapshots are '
  'in `verification_tensors/`. The exact selection and all coverage fields are in `selection.json`. '
  'All-head per-task/per-layer/per-head means and variance terms are in `stability_summary.npz`; '
  'full matrix divergence and top1-index comparisons are in `matrix_comparison.json`. '
  'Code, input, checkpoint and source hashes are in `manifest.json` and the frozen harness manifest.','',
  '## Scope and limitations','',
  'The observed matrices are attention weights, and the vector split is an exact decomposition of the '
  'pre-block output projection using explicit FP32 P. Neither establishes semantic head roles, action '
  'causality, closed-loop performance or equality with compiled production inference. The same-state noise '
  'probes do not isolate visual features. The frozen v1 compiled/eager numerical gap remains background '
  'context; this v2 audit performs no new interventions.','',
  f"Execution: {run['diagnostic_calls']} diagnostic N10 calls, {run['plain_probe_reference_calls']} matched probe references; "
  f"peak GPU allocation {run['peak_allocated_bytes']/2**30:.2f} GiB. Actual wall time "
  f"{(run['end_time']-run['start_time'])/3600:.2f} hours. All indices zero-based.",'']
 lines+= [f"On 36 matched probe states, the observer call minus plain-eager call wall time averaged "
  f"{fmt(ctrl['paired_probe_observer_wall_overhead_seconds']['mean'],3)} seconds "
  f"(range {fmt(ctrl['paired_probe_observer_wall_overhead_seconds']['min'],3)} to "
  f"{fmt(ctrl['paired_probe_observer_wall_overhead_seconds']['max'],3)}). "
  'These are diagnostic overhead measurements, not an inference speedup claim.']
 lines+=['','The exact worker command is in `../SUBMISSION_PLAN_fix1.json`; the worker stdout/stderr log is '
  '`../WORKER.log` and test results are `../TEST_RESULTS.xml`. The original worker terminated at the '
  'FP64-versus-FP32 reviewer mismatch after complete raw collection. The independent corrected reviewer '
  '(`../independent_review_fix2.py`, `../REVIEW_FIX2.log`), analysis, and report ran offline on those unchanged archives. '
  'No states, steps, heads, or probes were skipped.']
 lines+=['','Offline postprocessing commands (from the repository root):','',
  '`OPENBLAS_NUM_THREADS=8 .venv/bin/python audit_runs/action_head_interaction_20260927_v2/independent_review_fix2.py audit_runs/action_head_interaction_20260927_v2/results_v2`','',
  '`OPENBLAS_NUM_THREADS=8 MPLCONFIGDIR=/tmp/head-v2-mpl .venv/bin/python audit_runs/action_head_interaction_20260927_v2/frozen_v2_fix1/analyze.py audit_runs/action_head_interaction_20260927_v2/results_v2`','',
  '`.venv/bin/python audit_runs/action_head_interaction_20260927_v2/report_fix2.py audit_runs/action_head_interaction_20260927_v2/results_v2`.']
 (r/'REPORT.md').write_text('\n'.join(lines))
 print('REPORT_COMPLETE',r/'REPORT.md')
if __name__=='__main__':main()
