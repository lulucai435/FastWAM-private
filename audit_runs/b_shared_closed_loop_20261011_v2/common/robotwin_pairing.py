"""Replay the Full evaluator's admitted scenes, instructions and initialization RNG."""
import json
import os
from pathlib import Path
from ab_runtime import atomic_json, tensor_hash
from episode_journal import capture_rng, restore_rng

class ScenePairs:
    def __init__(self,task,condition,method):
        self.root=Path(os.environ['AB_PAIR_ROOT'])/'robotwin'/task/condition
        self.method=method

    def load(self,episode):
        p=self.root/f'{episode:04d}.json'
        if p.exists(): return json.loads(p.read_text())
        assert self.method=='Full', f'Missing canonical admitted scene: {p}'
        return None

    def admission_rng(self,seed):
        p=self.root/'admission_rng'/f'{seed}.json'
        if p.exists(): restore_rng(json.loads(p.read_text()))
        else: atomic_json(p,capture_rng())

    def observation(self,episode,seed,instruction,info,setup_rng,env,obs,existing):
        hashes={name:tensor_hash(obs['observation'][name]['rgb']) for name in ('head_camera','left_camera','right_camera')}
        hashes['joint_state']=tensor_hash(obs['joint_action']['vector'])
        scene=[]
        for ent in env.scene.get_all_actors():
            pose=ent.get_pose()
            scene.append({'name':ent.get_name(),'p':pose.p.tolist(),'q':pose.q.tolist()})
        record={'episode_id':episode,'scene_seed':seed,'instruction':instruction,
                'episode_info':info,'setup_rng':setup_rng,'observation_hashes':hashes,'actors':scene}
        if existing is not None:
            assert existing['observation_hashes']==hashes, 'Initial scene RGB/proprio mismatch'
            assert existing['actors']==scene, 'Initial actor pose mismatch'
        else: atomic_json(self.root/f'{episode:04d}.json',record)
        return record
