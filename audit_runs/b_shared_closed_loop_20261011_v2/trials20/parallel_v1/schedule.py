"""Pure scheduling helpers; no changes to policy or scene admission."""
import json
from pathlib import Path
METHODS={'Full':None,'B_shared_50':60,'B_shared_25':30}
CONDITIONS=('demo_clean','demo_randomized')
def ready(pair_root,task):
    for condition in CONDITIONS:
        for episode in range(20):
            path=Path(pair_root)/'robotwin'/task/condition/f'{episode:04d}.json'
            if not path.exists():return False
            row=json.loads(path.read_text())
            assert row['episode_id']==episode
            assert {'head_camera','left_camera','right_camera','joint_state'}<=set(row['observation_hashes'])
            assert 'setup_rng' in row and 'actors' in row and 'instruction' in row and 'scene_seed' in row
    return True

def command(python,source,assets,output,method,task):
    keep=METHODS[method]
    return [python,str(Path(source)/'experiments/robotwin/run_robotwin_manager.py'),
        'task=robotwin_uncond_3cam_384_release_1e-4',f'ckpt={assets["checkpoint"]}',
        f'EVALUATION.dataset_stats_path={assets["stats"]}',f'EVALUATION.ab_prototype_path={assets["prototype"]}',
        'seed=42','EVALUATION.action_horizon=32','EVALUATION.num_inference_steps=10','EVALUATION.sigma_shift=5.0',
        'EVALUATION.compile_action_infer=false','MULTIRUN.num_gpus=1','EVALUATION.replan_steps=24',
        'MULTIRUN.max_tasks_per_gpu=1',f'EVALUATION.robotwin_root={source}/third_party/RoboTwin',
        'EVALUATION.eval_num_episodes=20','EVALUATION.instruction_type=unseen',
        f'EVALUATION.output_dir={output}',f'EVALUATION.ab_mode={"full" if keep is None else "B_shared"}',
        f'EVALUATION.ab_keep={"null" if keep is None else keep}',f'EVALUATION.task_name={task}']
