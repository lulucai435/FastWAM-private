"""Immutable per-episode records and hash-checked recovery."""
import json
import os
from pathlib import Path
from ab_runtime import atomic_json, tensor_hash

class EpisodeJournal:
    def __init__(self,output,benchmark,suite,task_name,task_id,condition,cfg,runtime):
        self.runtime=runtime; self.cfg=cfg
        manifest=json.loads(Path(os.environ['AB_EXECUTION_MANIFEST']).read_text())
        seen=manifest['calibration_tasks'][benchmark]
        task_key=f'{suite}/{task_id}' if benchmark=='libero' else task_name
        self.identity={'benchmark':benchmark,'suite':suite,'task_name':task_name,'task_id':task_id,
            'condition':condition,'method':runtime.method,'keep':runtime.keep,
            'task_seen_by_calibration':task_key in seen,'policy_seed':42,
            'checkpoint_sha':manifest['assets'][benchmark]['checkpoint_sha'],
            'prototype_sha':runtime.prototype_sha,'code_sha':manifest['code_sha'],
            'protocol_sha':manifest['protocol_sha']}
        assert cfg.get('seed',42)==42
        self.path=Path(output)/'episodes'/suite/str(task_id)/condition
        self.path.mkdir(parents=True,exist_ok=True)

    def load(self,episode_id):
        path=self.path/f'{episode_id:04d}.json'
        if not path.exists(): return None
        row=json.loads(path.read_text())
        for k,v in self.identity.items():
            assert row[k]==v, f'Episode provenance mismatch {path}: {k}'
        assert row['episode_id']==episode_id and isinstance(row['success'],bool)
        assert row['num_replans']>0 and row['episode_steps']>0
        return row

    def begin(self,episode_id):
        self.runtime.begin_episode(self.path/f'{episode_id:04d}.plans.jsonl')

    def save(self,episode_id,success,steps,initial,**extra):
        row={**self.identity,'episode_id':episode_id,'initial_state_or_scene_seed':initial,
             'success':bool(success),'episode_steps':int(steps),'num_replans':len(self.runtime.episode_plans),
             'failure_reason':'' if success else 'max_steps','runtime':self.runtime.episode_plans,**extra}
        assert row['num_replans']>0
        atomic_json(self.path/f'{episode_id:04d}.json',row)
        return row

def capture_rng():
    import random, numpy as np, torch
    state=np.random.get_state()
    return {'python':random.getstate(),'numpy':[state[0],state[1].tolist(),state[2],state[3],state[4]],
            'torch':torch.get_rng_state().tolist()}

def restore_rng(state):
    import random, numpy as np, torch
    def tuples(x): return tuple(tuples(v) for v in x) if isinstance(x,(list,tuple)) else x
    random.setstate(tuples(state['python']))
    n=state['numpy'];np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(torch.tensor(state['torch'],dtype=torch.uint8))

def pair_libero(cfg, runtime, episode_id, initial_hash):
    path=Path(os.environ['AB_PAIR_ROOT'])/'libero'/str(cfg.EVALUATION.task_suite_name)/str(cfg.EVALUATION.task_id)/f'{episode_id:04d}.rng.json'
    if path.exists():
        data=json.loads(path.read_text()); assert data['initial_state_sha']==initial_hash
        restore_rng(data['rng'])
    else:
        assert runtime.method=='Full', 'Missing canonical Full initialization RNG'
        atomic_json(path,{'initial_state_sha':initial_hash,'rng':capture_rng()})

def verify_libero_observation(cfg,runtime,episode_id,obs):
    import numpy as np
    hashes={k:tensor_hash(np.asarray(v)) for k,v in obs.items() if isinstance(v,(np.ndarray,int,float))}
    path=Path(os.environ['AB_PAIR_ROOT'])/'libero'/str(cfg.EVALUATION.task_suite_name)/str(cfg.EVALUATION.task_id)/f'{episode_id:04d}.obs.json'
    if not path.exists(): assert runtime.method=='Full'
    atomic_json(path,hashes)
