"""Verify tensor manifests, compute distances from tensors, analyze all candidates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analysis import distances,summarize,csv_write,render
from extract import verify_trace,tensor_sha
from prepare import sha,save

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.output
    torch.set_num_threads(8)
    catalog=json.loads((HERE/'INPUTS.json').read_text())
    complete=json.loads((root/'EXTRACTION_COMPLETE.json').read_text())
    assert sha(root/'runtime.json')==complete['runtime_sha256']
    runtime=json.loads((root/'runtime.json').read_text())
    assert runtime['inputs_sha256']==sha(HERE/'INPUTS.json') and runtime['harness_sha256']==sha(HERE/'MANIFEST.json')
    assert runtime['compiled'] and runtime['emulate_precision_casts'] is False and runtime['environment_steps']==0
    rows={};calls=0;bundles=0
    expected_noise={s:tensor_sha(torch.randn((1,48,2,14,28),
        generator=torch.Generator().manual_seed(s)).to(torch.bfloat16)) for s in catalog['seeds']}
    for record in complete['states']:
        assert Path(record['file']).name==record['file'] and sha(root/record['file'])==record['sha256']
        row=json.loads((root/record['file']).read_text());state=catalog['states'][row['id']]
        assert row['id'] not in rows and row['key']==state['key'] and row['source_sha256']==state['sha256']
        seeds=catalog['seeds'] if state['has_next'] else [71]
        assert [c['seed'] for c in row['calls']]==seeds
        assert [f['seed'] for f in row['future']]==(seeds if state['has_next'] else [])
        assert (row['current'] is not None)==state['has_previous']
        for c in row['calls']:
            verify_trace(c['trace'])
            assert c['compile_graphs_delta']==0 and all(c[k] is True for k in
                ('global_cpu_rng_unchanged','global_cuda_rng_unchanged','current_kv_equal_seed71','action_equal_seed71','latent_equal_original'))
            assert c['noise_sha256']==expected_noise[c['seed']]
        calls+=len(seeds)
        for item in row['future']+([row['current']] if row['current'] else []):
            assert Path(item['file']).name==item['file']
            assert sha(root/'kv'/item['file'])==item['sha256']
            assert item['identity']==state['key']
            bundles+=1
        rows[row['id']]=row
    assert set(rows)==set(range(408)) and calls==1524 and bundles==1860

    def tensor(item,kind,seed):
        assert item['kind']==kind and item['seed']==seed
        saved=torch.load(root/'kv'/item['file'],map_location='cpu',weights_only=True)
        assert saved['identity']==item['identity'] and saved['kind']==kind and saved['seed']==seed
        assert saved['kv'].shape==(30,2,98,3072) and saved['kv'].dtype==torch.bfloat16
        return saved['kv'].double().numpy()

    scores=[]
    for i,t in enumerate(catalog['transitions']):
        previous,current=rows[t['previous_state']],rows[t['current_state']]
        target=tensor(current['current'],'current',71)
        scores.append(np.stack([distances(tensor(item,'future1',seed),target)
            for item,seed in zip(previous['future'],catalog['seeds'])]))
        if i%20==0: print('DISTANCES_COMPLETE',i+1,flush=True)
    scores=np.stack(scores)
    np.savez_compressed(root/'scores.npz',scores=scores,
        transition_keys=np.array([str(t['key']) for t in catalog['transitions']]))
    result=summarize(catalog,scores)
    save(root/'SUMMARY.json',result)
    csv_write(root/'metrics.csv',result['table']);csv_write(root/'per_task.csv',result['per_task'])
    (root/'RESULTS.md').write_text(render(result))
    save(root/'ANALYSIS_COMPLETE.json',dict(states=408,transitions=372,bundles=bundles,
        measured_joint_prefills=calls,measured_action_nfe=calls*10,scientific_review_complete=False,
        artifacts={name:sha(root/name) for name in ('scores.npz','SUMMARY.json','metrics.csv','per_task.csv','RESULTS.md')}))
    print('ANALYSIS_COMPLETE',result['best'],flush=True)


if __name__=='__main__':
    main()
