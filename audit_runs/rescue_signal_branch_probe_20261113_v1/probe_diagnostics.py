"""After-feature diagnostics: does a cheap probe describe actual budget changes?

Complete candidate actions are oracle diagnostics only. This file never writes
them into the online feature pool or claims action agreement is control value.
"""
import numpy as np
from rescue_common import ROOT,read,write


def cosine(a,b):
    a=np.asarray(a,float).reshape(-1);b=np.asarray(b,float).reshape(-1)
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))


def main():
    keys=['temporal_action_tokens','denoise_action_tokens','budget_refresh_action_tokens',
          'budget_schedule_delta_action_tokens','budget_schedule_structural_action_tokens',
          'budget_world_action_tokens', 'branch_clean_delta_tokens', 'branch_latent_update_delta_tokens',
          'branch_world_contrast_tokens', 'branch_refresh97_tokens', 'branch_refresh165_tokens']
    rows=[];states={r['state_id']:r for r in read(ROOT/'STATES.json')['rows']}
    for row in read(ROOT/'LABELS.json')['rows']:
        folder=ROOT/'features'/row['state_id']
        with np.load(folder/'FEATURES.npz') as f,np.load(folder/'DIAGNOSTIC.npz') as d:
            delta=d['action165'][:8]-d['action97'][:8]
            scores={}
            for key in keys:
                if key.startswith('temporal') and states[row['state_id']]['previous'] is None:continue
                v=f[key].reshape(-1,14)[:8]
                scores[key]=dict(cosine=cosine(v,delta),grip_cosine=cosine(v[:,[6,13]],delta[:,[6,13]]),
                                rms=float(np.sqrt(np.mean(v**2))), rms_ratio=float(np.sqrt(np.mean(v**2))/max(float(np.sqrt(np.mean(delta**2))),1e-12)))
            rows.append(dict(state_id=row['state_id'],task=row['task'],delta_sr=row['delta_sr'],scores=scores,
                             actual_budget_delta_rms=float(np.sqrt(np.mean(delta**2)))))
    summary={}
    for key in keys:
        data=[r['scores'][key] for r in rows if key in r['scores']]
        summary[key]=dict(n=len(data),mean_cos=float(np.mean([x['cosine'] for x in data])),
                         median_cos=float(np.median([x['cosine'] for x in data])),
                         positive_cos_fraction=float(np.mean([x['cosine']>0 for x in data])),
                         median_rms_ratio=float(np.median([x['rms_ratio'] for x in data])))
    write(ROOT/'results/probe_direction_diagnostics.json',dict(summary=summary,rows=rows,
          caveat='Comparison to full candidate output is an offline diagnostic. Better cosine is not evidence of success benefit.'))
    print('PROBE_DIRECTION_DIAGNOSTICS',summary)


if __name__=='__main__':main()
