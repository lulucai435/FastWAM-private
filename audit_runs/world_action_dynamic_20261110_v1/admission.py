"""Only a known native expert grasp-planning rejection is recoverable here."""
import traceback

def expected_expert_rejection(error):
    if not isinstance(error,AssertionError):return False
    if str(error)!='target_pose cannot be None for move action.':return False
    frames=traceback.extract_tb(error.__traceback__)
    return any(f.filename.endswith('/envs/utils/action.py') and f.name=='__init__' for f in frames)

def record_rejection(task,episode,seed,error):
    from run_common import ROOT,RECOVERY,sha
    import json
    p=ROOT/'pairs'/task/'admission_rejections.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:f.write(json.dumps(dict(phase='expert_scene_admission',task=task,
        episode_id=episode,scene_seed=seed,error=repr(error),policy_action_executed=False,
        recovery_manifest_sha256=sha(RECOVERY/'MANIFEST.json')))+'\n')
