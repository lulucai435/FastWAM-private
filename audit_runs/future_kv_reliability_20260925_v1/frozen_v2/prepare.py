"""Verify and inventory saved E16 plans; no model or environment calls."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = Path('/data/ckpt/FastWAM/audits/20260919_future_prior_e16_full_v1')
AUDITS = Path('/data/code/FastWAM/audit_runs')
OLD = AUDITS / 'future_prior_e16_pilot_20260919_v1/source'
SOURCE = AUDITS / 'one_pass_future_kv_20260924_v1/source_v1'
SEEDS = [71, 72, 73, 74]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def load_tail_errors():
    spec = importlib.util.spec_from_file_location('original_tail', OLD/'experiments/libero/audit_future_prior_inputs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.tail_errors


def main():
    tail_errors = load_tail_errors()
    manifest_path = RAW/'residuals/RESIDUALS_COMPLETE.json'
    manifest = json.loads(manifest_path.read_text())
    for root, filename, expected in ((SOURCE, 'SOURCE_MANIFEST.json',
        'ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3'),):
        m = json.loads((root/filename).read_text())
        assert hashlib.sha256(json.dumps(m['files'], sort_keys=True).encode()).hexdigest() == expected
        for item in m['files']:
            assert sha(root/item['path']) == item['sha256']
    table = RAW/'residuals/transitions_by_seed.csv'
    assert sha(table) == manifest['table_sha256']
    reference = {}
    for row in csv.DictReader(table.open()):
        key = (row['suite'],int(row['task']),int(row['episode']),int(row['transition_idx']))
        reference.setdefault(key, []).append(row)
    states, transitions, episodes = [], [], []
    expected_keys = {(s,t,e) for s in ('libero_10','libero_goal','libero_object','libero_spatial')
                     for t in range(3) for e in range(3)}
    seen = set()
    for path in sorted((RAW/'collection/future_prior_e16').glob('*/task*/episode*/episode.json')):
        assert sha(path) == manifest['sources'][str(path)]
        ep = json.loads(path.read_text())
        key = ep['suite'],ep['task'],ep['episode']
        assert key in expected_keys and key not in seen
        seen.add(key)
        assert ep['complete'] and ep['schema']=='future-prior-e16-v1'
        assert (ep['H'],ep['E'],ep['K'],ep['action_nfe'],ep['seed']) == (32,16,4,10,42)
        assert ep['transitions']==len(ep['plans'])-1
        previous = None
        for index, record in enumerate(ep['plans']):
            assert record['index']==index and record['action_nfe']==10 and record['start_sigma']==1
            assert record['has_next_replan']==(index<len(ep['plans'])-1)
            file = path.parent/record['file']
            assert file.parent.resolve()==path.parent.resolve()
            assert sha(file)==record['sha256']==manifest['sources'][str(file)]
            with np.load(file, allow_pickle=False) as data:
                action = data['normalized_action'].copy()
                assert action.shape==(32,7) and action.dtype==np.float32 and np.isfinite(action).all()
                n=record['num_actions_executed']
                assert 0<n<=16 and (not record['has_next_replan'] or n==16)
                assert np.array_equal(data['executed_actions'],data['execution_action'][:n])
                assert data['normalized_proprio'].shape==(1,8) and np.isfinite(data['normalized_proprio']).all()
                assert data['frame_offsets'].tolist()==list(range(0,n+1,4))
                frames={c:data['frames_'+c].copy() for c in ('image','wrist_image')}
                for f in frames.values():
                    assert f.shape==(len(data['frame_offsets']),256,256,3) and f.dtype==np.uint8
                if previous is not None:
                    old, oldrecord, oldframes, oldid=previous
                    assert record['env_step']-oldrecord['env_step']==16
                    assert all(np.array_equal(oldframes[c][-1],frames[c][0]) for c in frames)
                    k4,full=tail_errors(old,action,16)
                    refs=reference.pop((*key,index))
                    assert len(refs)==4 and {int(r['probe_seed']) for r in refs}==set(range(4))
                    for r in refs:
                        assert k4==float(r['action_tail_rmse_K4'])
                        assert full==float(r['action_tail_rmse_full_overlap'])
                        assert int(k4<.1)==int(r['reliable_lt_0p1'])
                    transitions.append(dict(key=[*key,index], previous_state=oldid,current_state=len(states),
                        k4_rmse=k4,full16_rmse=full,reliable=k4<.1,episode_success=ep['success']))
                previous=action,record,frames,len(states)
            states.append(dict(id=len(states),key=[*key,index],instruction=ep['instruction'],
                file=str(file),sha256=record['sha256'],env_step=record['env_step'],
                has_previous=index>0,has_next=record['has_next_replan']))
        episodes.append(dict(key=list(key),success=ep['success'],plans=len(ep['plans']),
                             file=str(path),sha256=sha(path)))
    assert seen==expected_keys and not reference
    assert len(states)==408 and len(transitions)==372
    reliable=sum(r['reliable'] for r in transitions)
    assert reliable==298
    result=dict(schema='future-kv-reliability-inputs-v1',source=str(RAW),
        source_manifest_sha256=sha(manifest_path),production_source=str(SOURCE),
        production_source_sha256=expected,tail_definition_file=str(OLD/'experiments/libero/audit_future_prior_inputs.py'),
        tail_definition_sha256=sha(OLD/'experiments/libero/audit_future_prior_inputs.py'),
        seeds=SEEDS,episodes=episodes,states=states,transitions=transitions,
        reliable= reliable,stale=len(transitions)-reliable,environment_steps=0)
    save(HERE/'INPUTS.json',result)
    print(json.dumps(dict(episodes=len(episodes),states=len(states),transitions=len(transitions),
        reliable=reliable,stale=len(transitions)-reliable,inputs_sha256=sha(HERE/'INPUTS.json'))))


if __name__=='__main__':
    main()
