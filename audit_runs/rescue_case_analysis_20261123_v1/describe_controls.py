"""Descriptive actual-action contrasts only. No model/threshold fitting."""
import json,importlib.util
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('geometry',R.parent/'all_rescue_mechanisms_20261120_v1/action_geometry.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
rows=json.loads((R/'ALL_INTERVENTIONS.json').read_text());out=[];excluded=[]
for r in rows:
 if len(r['plans1'])!=1:continue
 i=r['plans1'][0]-1;lo=g.read(r['low_path']);hi=g.read(r['high_path']);a=lo['plans'][i];b=hi['plans'][i]
 if not all(k in a for k in ['action','proprio','input_sha256']) or not all(k in b for k in ['action','input_sha256']):excluded.append(dict(scene=r['scene_key'],window=r['plans1'],reason='missing_saved_action_or_input'));continue
 assert a['input_sha256']==b['input_sha256'];m=g.metrics(a,b)
 out.append(dict(scene_key=r['scene_key'],task=r['task'],scene=r['scene'],plan1=i+1,outcome=r['outcome'],joint_rms_deg=m['joint_rms_deg'],left_gripper_delta_pp=m['sides']['left']['gripper_max_delta_percentage_points'],right_gripper_delta_pp=m['sides']['right']['gripper_max_delta_percentage_points'],close_crossing_changed=any(m['sides'][s]['close_crossing_action_number1_low8']!=m['sides'][s]['close_crossing_action_number1_high8'] for s in ['left','right'])))
summary={}
for label in ['rescued','unchanged','regressed']:
 q=[r for r in out if r['outcome']==label];v=[r['joint_rms_deg'] for r in q]
 summary[label]=dict(interventions=len(q),scenes=len(set(r['scene_key'] for r in q)),joint_rms_deg_median=float(np.median(v)),joint_rms_deg_min=float(min(v)),joint_rms_deg_max=float(max(v)),close_crossing_changed=sum(r['close_crossing_changed'] for r in q))
(R/'DESCRIPTIVE_CONTROLS.json').write_text(json.dumps(dict(protocol='Actual saved paired actions, all available single upgrades from declared historical corpus. Repeated windows per scene are dependent; descriptive not population inference. No fitting, thresholds, AUC or model selection.',summary=summary,excluded=excluded,rows=out),indent=2)+'\n')
print(json.dumps(summary,indent=2));print('excluded',len(excluded))
