"""Fail closed if the worker has not produced every required v2 deliverable."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path

def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('result',type=Path);a=ap.parse_args();root=a.result
 here=Path(__file__).resolve().parent
 harness=read(here/'MANIFEST.json')
 assert all(sha(here/x['path'])==x['sha256'] for x in harness['files'])
 required=('PROTOCOL.md','manifest.json','selection.json','stability_summary.json',
  'stability_summary.npz','noise_probe.json','numerical_controls.json','INDEPENDENT_REVIEW.json',
  'matrix_comparison.json','ANALYSIS_COMPLETE.json','RAW_COMPLETE.json','REPORT.md')
 assert all((root/x).is_file() and (root/x).stat().st_size>0 for x in required)
 manifest=read(root/'manifest.json');assert manifest['harness_sha256']==sha(here/'MANIFEST.json')
 assert manifest['input_sha256']==sha(here/'INPUTS.json')
 raw=read(root/'RAW_COMPLETE.json');review=read(root/'INDEPENDENT_REVIEW.json')
 analysis=read(root/'ANALYSIS_COMPLETE.json');sel=read(root/'selection.json')
 controls=read(root/'numerical_controls.json')
 assert raw['main_states']==108 and raw['noise_calls']==36 and raw['diagnostic_calls']==144
 assert raw['snapshot_tensors']==144 and review['status']=='pass' and review['snapshots']==144
 assert review['full_coverage']['records']==144 and review['full_coverage']['selection_rule']=='pass'
 assert all(controls[k] for k in ('all_main_actions_equal_eager','all_main_rng_unchanged',
  'all_probe_actions_equal_eager','all_probe_rng_unchanged'))
 assert len(list((root/'per_state_descriptors').glob('*.npz')))==144
 assert len(list((root/'verification_tensors').glob('*.npz')))==144
 n=len(sel['all_selected']);assert 6<=n<=12
 assert len(list((root/'representative_matrices').glob('*.npz')))==3*n
 figures=list((root/'figures').glob('*.png'))
 assert len(figures)>=2*n+1 and analysis['representative_heads']==n
 assert len(list((root/'rgb').glob('*.npy')))==108
 report=(root/'REPORT.md').read_text()
 assert len(report)>3000 and '## Scope and limitations' in report and '## Numeric controls' in report
 result=dict(status='complete',main_states=108,noise_probes=36,diagnostic_calls=144,
  independent_qkv_snapshots=144,selected_heads=n,representative_matrices=3*n,
  figures=len(figures),report_sha256=sha(root/'REPORT.md'),harness_sha256=sha(here/'MANIFEST.json'))
 (root/'COMPLETION.json').write_text(json.dumps(result,indent=2)+'\n')
 print('V2_COMPLETION_PASS',json.dumps(result))
if __name__=='__main__':main()
