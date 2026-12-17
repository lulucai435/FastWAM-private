"""Freeze known-good source, existing sequential inputs, protocol, and job plans."""
import ast
import shutil
import subprocess
from pathlib import Path
from job_support import ROOT, read, dump, sha

BASE = ROOT.parent/'action_residual_acs_20261019_v1'
VIDEO = ROOT.parent/'video_refresh_20261021_v1'
INPUT = VIDEO/'jobs/reuse/attempts/reuse_53d6a32e-f79d-4927-8c07-a8857de225ac/inputs'
SCHEDULE = BASE/'attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c/schedules'


def main():
    assert not any((ROOT/'jobs').glob('*/manifest.json')), 'Already sealed'
    dependencies = {}
    def pin(path, expected=None):
        actual = sha(path)
        assert expected is None or actual == expected, str(path)
        dependencies[str(path)] = actual
    for filename, base in [('manifest.json', VIDEO), ('source_manifest.json', BASE),
                           ('experiment_manifest.json', BASE)]:
        m = read(base/filename)
        pin(base/filename)
        for f,h in m['files'].items():
            pin(base/f, h)
        for f,h in m.get('base_files', {}).items():
            pin(BASE/f, h)
    receipt = read(INPUT/'COMPLETE.json')
    assert receipt['manifest_sha256'] == sha(VIDEO/'manifest.json')
    pin(INPUT/'COMPLETE.json')
    for f,h in receipt['files'].items():
        pin(INPUT/f,h)
    records = read(INPUT/'inputs.json')
    assert len(records)==409 and len({s['episode_index'] for s in records})==12
    assert len({s['task_index'] for s in records})==12
    for s in records:
        pin(Path(s['file']), s['observation_sha256'])
    dump(ROOT/'INPUTS.json', records)
    for percent in (25,50):
        path = SCHEDULE/f'global_{percent}.json'
        pin(path, read(SCHEDULE/'COMPLETE.json')['files'][path.name])
        shutil.copyfile(path, ROOT/f'global{percent}.json')
    pin(SCHEDULE/'COMPLETE.json')
    pin(VIDEO/'sequences.json')
    pin(BASE/'BASE_EXECUTION_MANIFEST.json')
    # Checkpoint/stats hashes are validated by load_model before inference.
    protocol = dict(experiment='FastWAM video/action factorial coupling', date='2026-10-24',
        action_modes=['full','global25','global50'], video_periods=[1,2,3,4],
        repetitions=3, states=409, tasks=12, episodes=12, stride=8,
        action_horizon=32, denoising_steps=10, sigma_shift=5.,
        precision='bfloat16', baseline='Compile+CUDA Graph action/video plus exact prompt cache',
        native_reference='Identical image/proprio/prompt/noise native eager Full, computed independently in all three jobs',
        error_scope='Raw action deviation from same-input Full, not ground truth. Primary first8, secondary all32.',
        video_policy='Hold last truly refreshed owned K/V; two initial fresh calls then index % period == 0. Reset at each episode.',
        video_scope='Skip video DiT prefill only; current VAE, explicit action proprio and text conditioning remain current',
        action_scope='Fixed previously calibrated whole-layer ACS masks; local residual cache resets every chunk',
        cache_copy_cost='Graph-owned video output cloned on refresh for periods > 1, included in measured wall',
        timing='3 repeats; per-state median then mean. Includes refresh/bootstrap, excludes compile/warmup, input decoding/H2D and diagnostics. Separate instrumented pass measures VAE, video prepare/prefill, action.',
        gates=['Pinned source/weights/data/schedules', 'H100 single GPU and cuDNN90701',
               'Same-schedule eager/compiled output tolerance RMSE32<=0.02 maxabs<=0.25 on 12 anchors',
               'Changed image/proprio/noise input freshness', 'Exact repeated inputs and exact refresh replay',
               'Exact text cache equivalence', 'No measured recompilation/new captures',
               'Exact cross-job native reference agreement'],
        analysis=dict(interaction='I = y(video stale,BAC) - y(video stale,Full) - y(video fresh,BAC) + y(video fresh,Full)',
            distinguish_error_alignment=True, paired_by='state and noise',
            uncertainty='5000 episode-level bootstrap resamples; descriptive 12 episodes, not 409 independent episodes',
            comparisons='12 static operating points, per-task errors, reuse-only interaction by cache age',
            features='24x20 pooled image L1 and current normalized proprio RMS against last refreshed state, diagnostic only'),
        limitations=['Offline recorded demonstration transitions, no SR',
                     'Tasks were used in previous calibration; only episodes held out',
                     'No selector fitted, no test-derived deployable thresholds, no JEPA training',
                     'Nonzero interaction is not proof that adaptive scheduling helps',
                     'Held K/V also contains old implicit proprio/context',
                     'Three independent same-spec GPU workers; same-job fresh-normalized latency supplements absolute cross-worker comparison'],
        next_gate='Use coupling magnitude, state variation and actual remaining video cost to decide whether to fit a joint selector on separate calibration episodes, then test SR')
    dump(ROOT/'PROTOCOL.json', protocol)
    for kind in protocol['action_modes']:
        plan = read(VIDEO/'jobs/reuse/plan.json')
        plan.update(name=f'fastwam-joint-{kind}-20261024-v1',
            command=f'timeout --signal=TERM --kill-after=60s 10800 bash {ROOT}/worker.sh {kind}',
            authorization='可以，做下一步实验', scope=f'{kind} action x video refresh periods 1/2/3/4')
        dump(ROOT/'jobs'/kind/'plan.json', plan)
    for path in ROOT.glob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
    subprocess.run(['bash','-n',str(ROOT/'worker.sh')],check=True)
    assert (ROOT/'LOCAL_VALIDATION.json').exists()
    for path in sorted(ROOT.glob('*')):
        if path.is_file():
            pin(path)
    for kind in protocol['action_modes']:
        pin(ROOT/'jobs'/kind/'plan.json')
    for kind in protocol['action_modes']:
        dump(ROOT/'jobs'/kind/'manifest.json',dict(files=dependencies,kind=kind))
    dump(ROOT/'STATE.json',dict(status='PREPARED', submitted=False, kinds=protocol['action_modes']))
    print('SEALED',len(dependencies),'files',flush=True)


if __name__=='__main__':
    main()
