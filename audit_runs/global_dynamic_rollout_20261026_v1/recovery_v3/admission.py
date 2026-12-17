"""Exact expert-only rejections; policy exceptions still fail the job."""
import linecache
import traceback

def expected_expert_rejection(error):
    if isinstance(error,AssertionError) and str(error)=='target_pose cannot be None for move action.':
        return any(f.filename.endswith('/envs/utils/action.py') and f.name=='__init__'
            for f in traceback.extract_tb(error.__traceback__))
    if not isinstance(error,IndexError) or str(error)!='list index out of range':return False
    frame=error.__traceback__
    while frame is not None:
        code=frame.tb_frame.f_code
        if code.co_filename.endswith('/envs/put_bottles_dustbin.py') and code.co_name=='play_once':
            local=frame.tb_frame.f_locals;env=local.get('self')
            # Native grasp_actor explicitly returns (None,[]) after planning fails.
            if getattr(env,'plan_success',None) is not False:return False
            source=linecache.getline(code.co_filename,frame.tb_lineno).strip()
            for name in ('left_action','right_action'):
                if source not in {f'{name}[1][0].target_pose[2] -= delta_dis',
                                  f'{name}[1][1].target_pose[2] -= delta_dis',
                                  f'{name}[1][0].target_pose[2] += delta_dis',
                                  f'{name}[1][1].target_pose[2] += delta_dis'}:continue
                value=local.get(name)
                return isinstance(value,tuple) and len(value)==2 and value[0] is None and value[1]==[]
        frame=frame.tb_next
    return False

def record_rejection(task,episode,seed,error):
    from run_common import ROOT,RECOVERY,sha
    import json
    p=ROOT/'pairs'/task/'admission_rejections.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:
        f.write(json.dumps(dict(phase='expert_scene_admission',task=task,episode_id=episode,
            scene_seed=seed,error=repr(error),policy_action_executed=False,
            recovery_manifest_sha256=sha(RECOVERY/'MANIFEST.json')))+'\n')
