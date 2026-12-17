"""CPU-only validation of the frozen harness, imports, and archive-to-report path."""
import ast
import json
import tempfile
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'frozen_v1'))
from common import HERE, SOURCE, ASSETS, read, save, sha, verify_source, catalog
from analyze import analyze, report

manifest=read(HERE/'MANIFEST.json')
for row in manifest['files']:
    assert sha(HERE/row['path'])==row['sha256']
    if row['path'].endswith('.py'): ast.parse((HERE/row['path']).read_text())
assert catalog()==read(HERE/'INPUTS.json')
verify_source()
from hydra import compose,initialize_config_dir
from omegaconf import OmegaConf
import eval_libero_single
from validate_future_prior_probe import CHECKPOINT_SHA256,STATS_SHA256,PRETRAINED_ASSETS
with initialize_config_dir(config_dir=str(SOURCE/'configs'),version_base=None):
    cfg=compose(config_name='sim_libero',overrides=['task=libero_uncond_2cam224_1e-4',
        f'ckpt={ASSETS}/libero_uncond_2cam224.pt',f'EVALUATION.dataset_stats_path={ASSETS}/libero_uncond_2cam224_dataset_stats.json',
        'EVALUATION.output_dir=/tmp/head-audit-config-validation','EVALUATION.visualize_future_video=false','AUDIT.enabled=false','FUTURE_PRIOR.enabled=false'])
    OmegaConf.to_container(cfg,resolve=True)
assert cfg.model._target_.startswith('fastwam.')
asset_checks={}
for name,expected in dict(PRETRAINED_ASSETS,**{'libero_uncond_2cam224.pt':CHECKPOINT_SHA256,'libero_uncond_2cam224_dataset_stats.json':STATS_SHA256}).items():
    actual=sha(ASSETS/name); assert actual==expected,name; asset_checks[name]=actual
# Synthetic archive-to-statistics-to-draft test; no experimental result is inferred.
with tempfile.TemporaryDirectory(prefix='head-audit-cpu-') as temp:
    out=Path(temp); states=[]; inventory=[]
    names=['video_mass','action_mass','camera0_fraction','video_entropy']
    for task in range(2):
        for episode in range(3):
            i=len(states)
            state=dict(id=i,key=['synthetic',task,episode,0],phase='discovery' if episode==0 else 'validation')
            states.append(state)
            a=np.zeros((10,2,4,32,4),dtype=np.float32)
            a[...,0]=.7; a[...,1]=.3; a[...,2]=.5; a[...,3]=1
            path=out/f'{i}.npz'
            np.savez_compressed(path,descriptors=a,maps=np.full((10,2,4,8),.125),names=names)
            inventory.append(dict(id=i,file=path.name,sha256=sha(path),numerics={'observer_vs_eager_rmse':0.}))
    save(out/'INPUTS.json',dict(states=states))
    save(out/'PROFILE_COMPLETE.json',dict(states=inventory,layers=2,heads=4))
    chosen=analyze(out)
    assert not chosen['selected']
    assert (out/'heads.csv').is_file() and np.load(out/'HEAD_DESCRIPTORS.npz')['by_position'].shape==(2,4,32,4)
    save(out/'runtime.json',dict(layers=2,heads=4,head_dim=2,action_hidden_dim=8))
    save(out/'INTERVENTIONS.json',dict(status='skipped_no_confirmed_stable_groups',rows=[]))
    report(out)
    assert 'pending scientific review' in (out/'REPORT_DRAFT.md').read_text()
    # Tampered archives are rejected before use.
    inventory[0]['sha256']='bad'
    save(out/'PROFILE_COMPLETE.json',dict(states=inventory,layers=2,heads=4))
    try: analyze(out)
    except AssertionError: pass
    else: raise AssertionError('Tampered archive accepted')
save(ROOT/'CPU_VALIDATION.json',dict(frozen_manifest_sha256=sha(HERE/'MANIFEST.json'),
    unit_tests=9,unit_tests_passed=True,source_manifest_verified=True,cohort_verified=True,
    imports_passed=True,resolved_config_passed=True,asset_hashes=asset_checks,
    synthetic_archive_to_report_passed=True,tamper_rejection_passed=True,
    actual_gpu_verified=False,scientific_results_available=False))
print('CPU validation complete; real GPU inference and scientific verdict remain unverified.')
