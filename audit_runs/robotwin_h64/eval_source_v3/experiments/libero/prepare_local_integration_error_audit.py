"""Freeze 72 existing observations, without selecting on scores/oracle labels."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def file_hash(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def array_hash(array):
    a=np.ascontiguousarray(array);h=hashlib.sha256()
    h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes());return h.hexdigest()


def validate_frozen_inputs(payload, output=None, expected_states=72):
    """Revalidate every external input immediately before GPU collection."""
    samples=payload['samples']
    assert len(samples)==expected_states==len({sample['state_id'] for sample in samples})
    checkpoint_hashes=payload['checkpoint_sha256']
    checkpoints={sample['checkpoint'] for sample in samples}
    assert checkpoints==set(checkpoint_hashes)
    verified_checkpoints={path:file_hash(path) for path in sorted(checkpoints)}
    assert verified_checkpoints==checkpoint_hashes
    for sample in samples:
        observation=Path(sample['observation_file'])
        assert file_hash(observation)==sample['observation_sha256']
        with np.load(observation,allow_pickle=False) as arrays:
            assert array_hash(arrays['normalized_proprio'])==sample['normalized_proprio_hash']
            assert array_hash(arrays['raw_proprio'])==sample['raw_proprio_hash']
            images={name:array_hash(arrays[name]) for name in arrays.files if name.startswith('image_')}
            assert images==sample['image_hashes']
        noise=torch.randn((1,sample['action_horizon'],sample['action_dim']),
                          generator=torch.Generator().manual_seed(sample['seed']),dtype=torch.float32)[0].numpy()
        assert array_hash(noise)==sample['noise_hash']
    report={'states':len(samples),'state_ids_unique':True,'observations_verified':len(samples),
            'checkpoints_verified':verified_checkpoints,'noise_verified':len(samples),
            'normalized_proprio_verified':len(samples),'raw_proprio_verified':len(samples),
            'image_sets_verified':len(samples)}
    if output is not None:
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        (output/'INPUTS_VERIFIED.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    return report


def prepare(inventory_path,output):
    if output.exists():raise FileExistsError(f'Refusing to overwrite {output}')
    # Whitelist drops N* and any feature before sample selection.
    allowed=('state_id','suite','task_id','episode_id','chunk','episode_file','episode_sha256',
             'observation_file','observation_sha256','noise_hash','seed')
    inventory=[{k:r[k] for k in allowed} for r in json.loads(inventory_path.read_text())]
    episodes=defaultdict(list)
    for r in inventory:episodes[r['suite'],r['task_id'],r['episode_id']].append(r)
    assert len(episodes)==36 and len(inventory)==550
    samples=[];checkpoints={};ep_cache={}
    for key,rows in sorted(episodes.items()):
        rows.sort(key=lambda r:r['chunk']);assert len(rows)>=2
        for index in (0,len(rows)//2):
            row=rows[index];ep_path=Path(row['episode_file'])
            if ep_path not in ep_cache:
                assert file_hash(ep_path)==row['episode_sha256'];ep_cache[ep_path]=json.loads(ep_path.read_text())
            ep=ep_cache[ep_path]
            assert file_hash(row['observation_file'])==row['observation_sha256']
            noise=torch.randn((1,ep['action_horizon'],ep['action_dim']),generator=torch.Generator().manual_seed(row['seed']),dtype=torch.float32)[0].numpy()
            assert array_hash(noise)==row['noise_hash']
            with np.load(row['observation_file'],allow_pickle=False) as arrays:
                proprio_hash=array_hash(arrays['normalized_proprio'])
                raw_proprio_hash=array_hash(arrays['raw_proprio'])
                image_hashes={name:array_hash(arrays[name]) for name in arrays.files if name.startswith('image_')}
            samples.append(row|{'task_description':ep['task_description'],'checkpoint':ep['policy_checkpoint'],
                           'action_horizon':ep['action_horizon'],'action_dim':ep['action_dim'],
                           'sigma_shift':ep['evaluation_settings']['sigma_shift'],
                           'normalized_proprio_hash':proprio_hash,'raw_proprio_hash':raw_proprio_hash,'image_hashes':image_hashes})
            checkpoints[ep['policy_checkpoint']]=None
    for checkpoint in checkpoints:
        print(f'Hashing fixed checkpoint {checkpoint}',flush=True)
        checkpoints[checkpoint]=file_hash(checkpoint)
    assert len(samples)==len({r['state_id'] for r in samples})==72
    payload={'source_inventory':str(inventory_path),'source_inventory_sha256':file_hash(inventory_path),
             'selection':'first and middle-index saved control state per rollout; no score/difficulty/oracle label selection',
             'states':72,'tasks':12,'episodes':36,'suites':4,'samples':samples,'checkpoint_sha256':checkpoints,
             'configuration':{'atol':.001,'rtol':.01,'ratios':[.5,1,2,4,8],'jump_to_end':True,
             'reference_steps':[50,100,200],'reference_grid':'uniform actual sigma, offline reference only',
             'anchor_grid':'released proper10 float32 sigma schedule, shift5; anchor k=1..9',
             'model_weights_precision':'unchanged bfloat16','integrator_accumulation':'float32',
             'reference_resolution_rule':'100vs200 WRMS difference <=10% candidate error; unresolved cases separately reported',
             'estimator_extra_action_forwards':0,'no_d29':True,'no_nstar_labels':True,'no_training':True,
             'no_closed_loop':True,'no_adaptive_controller':True}}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'manifest':str(output),'states':72,'tasks':12,'episodes':36,'checkpoint_sha256':checkpoints},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inventory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();prepare(args.inventory,args.output)
