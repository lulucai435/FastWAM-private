"""20-trial native LIBERO manager configuration; no model/runtime edits."""
from pathlib import Path

BASE=Path('/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2')
OUTPUT=BASE/'trials20'
ROOT=OUTPUT/'libero20_v1'
SOURCE=BASE/'recovery_v1/libero_source'
METHODS={'Full':None,'B_shared_50':49,'B_shared_25':25}
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')

def tasks(stage):
    assert stage in ('standard','libero90')
    return [(s,t) for s in (('libero_90',) if stage=='libero90' else SUITES)
            for t in range(90 if s=='libero_90' else 10)]

def identities(stage):
    return {(s,t,e) for s,t in tasks(stage) for e in range(20)}

def command(python,assets,stage,method):
    assert method in METHODS
    suite_names=list(dict.fromkeys(s for s,_ in tasks(stage)))
    keep=METHODS[method]
    return [python,str(SOURCE/'experiments/libero/run_libero_manager.py'),
            'task=libero_uncond_2cam224_1e-4',f'ckpt={assets["checkpoint"]}',
            f'EVALUATION.dataset_stats_path={assets["stats"]}',
            f'EVALUATION.ab_prototype_path={assets["prototype"]}',
            'seed=42','EVALUATION.action_horizon=32','EVALUATION.num_inference_steps=10',
            'EVALUATION.sigma_shift=5.0','EVALUATION.compile_action_infer=false',
            'EVALUATION.replan_steps=10','EVALUATION.num_steps_wait=30',
            'EVALUATION.binarize_gripper=true','EVALUATION.use_action_ensembler=false',
            'EVALUATION.visualize_future_video=false','EVALUATION.num_trials=20','MULTIRUN.num_gpus=1',
            f'MULTIRUN.task_suite_names=[{",".join(suite_names)}]',
            f'EVALUATION.output_dir={OUTPUT}/runs/{stage}/libero/{method}',
            f'EVALUATION.ab_mode={"full" if keep is None else "B_shared"}',
            f'EVALUATION.ab_keep={"null" if keep is None else keep}']
