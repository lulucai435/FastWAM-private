"""Read-only scheduler audit and append-only baseline recovery snapshot."""
import datetime
import json
import os
import subprocess
from run_common import ROOT, read, write, sha, load_episode, episode_path

SCO = '/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'


def main():
    assert not (ROOT/'MANIFEST.json').exists(), 'Recovery snapshot already sealed'
    env = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    related = []
    for prefix in ('fastwam-global60', 'fastwam-cache-repair'):
        result = subprocess.run([SCO,'--profile','loop','acp','jobs','list','--workspace-name',
            'share-space-01e','--display-name',prefix,'-o','json'], env=env,
            capture_output=True,text=True,timeout=60,check=True)
        related.extend(json.loads(result.stdout))
    active = {'RUNNING','STARTING','CREATING','QUEUEING','PENDING','SUSPENDING','STOPPING'}
    assert not any('fastwam-global60' in j['display_name'] and j['state'] in active for j in related)
    assert not any('20261030-v2' in j['display_name'] for j in related)
    states = {j['name']: j['state'] for j in related}
    assert states['pt-najk4vg5'] == 'FAILED'
    assert all(states[j]=='FAILED' for j in ('pt-5l3ddz56','pt-15tnu8iw','pt-p9j7bu9b'))
    baselines = {}
    for method in ('global50_cg','global60_cg'):
        rows = [load_episode('put_bottles_dustbin',method,i) for i in range(20)]
        records = {str(episode_path('put_bottles_dustbin',method,i)):
            sha(episode_path('put_bottles_dustbin',method,i)) for i,r in enumerate(rows) if r is not None}
        baselines[method] = dict(expected=20,completed=len(records),
            missing_episode_ids=[i for i,r in enumerate(rows) if r is None],preserve_records=records)
    previous = ROOT.parent/'cache_repair_rollout_20261029_v1'
    assert not list((previous/'runs').glob('*/*/episodes/[0-9][0-9][0-9][0-9].json'))
    write(ROOT/'RECOVERY_INVENTORY.json',dict(snapshot_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        previous=str(previous),previous_manifest_sha256=sha(previous/'MANIFEST.json'),repair_completed_episodes=0,
        failure='First warmup calls adapt_infer after infer_action becomes a plain function; old adapter requires bound method __func__',
        prior_states=[{k:j.get(k) for k in ('name','display_name','state','update_time')} for j in related],
        baselines=baselines,baseline_policy='Original Global50 pt-n2m3fisv continues; v2 only resumes failed Global60 baseline; no concurrent baseline writers',
        stop_rejected_by_auto_review=True,previous_sources_unchanged=True,
        failure_receipts={str(previous/f'jobs/{s}/FAILURE.json'):sha(previous/f'jobs/{s}/FAILURE.json') for s in range(3)}))
    print('RECOVERY_INVENTORY', {m:(b['completed'],b['missing_episode_ids']) for m,b in baselines.items()},flush=True)


if __name__=='__main__':
    main()
