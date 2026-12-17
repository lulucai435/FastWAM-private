"""Validate completed native RoboTwin tasks before skipping policy inference."""
import json
import math
import os
import tempfile
from pathlib import Path


def completed_robotwin_task(save_dir,usr_args):
    """Return existing complete task counts only after checking every episode.

    Does not instantiate the policy, overwrite any existing task output or trust
    a lone task-level floating-point result. False means resume episode journal.
    """
    manifest=json.loads(Path(os.environ['AB_EXECUTION_MANIFEST']).read_text())
    task=str(usr_args['task_name']);condition=str(usr_args['task_config']);n=int(usr_args['eval_num_episodes'])
    mode=str(usr_args['ab_mode']);keep=usr_args.get('ab_keep')
    if isinstance(keep,str) and keep.lower() in ('none','null',''):keep=None
    if keep is not None:keep=int(keep)
    assert mode in ('full','B_shared') and ((mode=='full' and keep is None) or (mode=='B_shared' and keep in (60,30)))
    method='Full' if mode=='full' else ('B_shared_50' if keep==60 else 'B_shared_25')
    directory=Path(save_dir)/'episodes'/'robotwin'/task/condition
    existing={int(p.stem):p for p in directory.glob('*.json') if p.stem.isdigit()}
    assert set(existing)<=set(range(n)), 'Unexpected extra episodes in task output'
    if len(existing)!=n:return None
    successes=0
    for i in range(n):
        row=json.loads(existing[i].read_text())
        expected={'benchmark':'robotwin','suite':'robotwin','task_id':task,'task_name':task,'condition':condition,
            'method':method,'episode_id':i,'keep':keep,'code_sha':manifest['code_sha'],
            'protocol_sha':manifest['protocol_sha'],'checkpoint_sha':manifest['assets']['robotwin']['checkpoint_sha'],
            'prototype_sha':manifest['assets']['robotwin']['prototype_sha'],'policy_seed':int(usr_args['seed'])}
        for key,value in expected.items():assert row[key]==value,(existing[i],key)
        assert isinstance(row['success'],bool) and row['episode_steps']>0
        assert row['num_replans']==len(row['runtime'])>0
        for plan in row['runtime']:
            assert plan['method']==method and plan['layer_calls']==[10]*30
            assert plan['selector_prepare_calls']==(0 if method=='Full' else 1)
            assert all(math.isfinite(float(plan[k])) and float(plan[k])>=0
                       for k in ('inference_ms','action_dit_ms','selector_ms','policy_inference_ms'))
        paired=Path(os.environ['AB_PAIR_ROOT'])/'robotwin'/task/condition/f'{i:04d}.json'
        pair=json.loads(paired.read_text())
        assert pair['scene_seed']==row['initial_state_or_scene_seed'] and pair['instruction']==row['instruction']
        assert set(pair['observation_hashes'])=={'head_camera','left_camera','right_camera','joint_state'}
        assert pair['actors'] and pair['setup_rng']
        successes+=row['success']
    return {'successes':successes,'episodes':n,'sr':successes/n}


def preserve_task_result(save_dir, usr_args, counts, timestamp):
    """Write only a missing result, preserving a matching completed file exactly."""
    suffix={'demo_clean':'clean','demo_randomized':'random'}[usr_args['task_config']]
    path=Path(save_dir)/f'_result_{suffix}.txt'
    instruction=str(usr_args['instruction_type'])
    def verify_existing():
        text=path.read_text()
        assert f'Instruction Type: {instruction}\n' in text, path
        assert math.isclose(float(text.strip().splitlines()[-1]), counts['sr'], abs_tol=1e-12, rel_tol=0), path
    if path.exists():
        verify_existing()
        return path
    content=f'Timestamp: {timestamp}\n\nInstruction Type: {instruction}\n\n{counts["sr"]}'
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix='.result-',delete=False) as stream:
        temporary=Path(stream.name)
        stream.write(content);stream.flush();os.fsync(stream.fileno())
    try:
        try:os.link(temporary,path)
        except FileExistsError:verify_existing()
    finally:temporary.unlink(missing_ok=True)
    return path
