"""One conditional resume for the existing s0 shard. All original results are retained."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from common import protocol, read, sha, verify, write
from scene_admission import next_candidate, record_event
import submit

ORIGINAL = 'pt-yhysd5hr'
ABNORMAL = {'FAILED', 'SUSPENDED', 'STOPPED', 'TERMINATED', 'CANCELED', 'CANCELLED'}
SUCCESS = {'SUCCEEDED', 'COMPLETED', 'FINISHED', 'SUCCESS'}
TASK = 'put_bottles_dustbin'
SEED = 1960738000
DETAIL = 'Native expert plan_success false, adjudicated from original pre-policy grasp IndexError; see jobs/s0/recovery/EVIDENCE.json'


def status(phase, **extra):
    row = dict(phase=phase, original=ORIGINAL, pid=os.getpid(),
               updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
    write(HERE/'STATUS.json', row)
    print(json.dumps(row), flush=True)


def dustbin_evidence():
    """Only recognize this recorded candidate and this exact verified evaluator revision."""
    assert sha(ROOT/'MANIFEST.json') == '82e0622ad8fffcd8e9d639458ce5344ffd3fd95da78229551f547fa62962ffc5'
    verify()
    journal = ROOT/'pairs'/TASK/'ADMISSION.jsonl'
    log = ROOT/'runs'/TASK/'search/worker_sco_01.log'
    assert sha(log) == '2610d43003b90786638f56d57076af458a8c01b26cd3e7f4e62247563fc16b88'
    events = [json.loads(line) for line in journal.read_text().splitlines() if line]
    assert all(r['task'] == TASK and r['scene_id']==0 and r['scene_seed']==SEED and
               r['policy_outcome_used_for_selection'] is False for r in events)
    prior_adjudication = [r for r in events if r['event']=='expert_rejected']
    if prior_adjudication:
        assert len(events)==3 and prior_adjudication[0]['detail']==DETAIL
    else:
        assert sha(journal) == '286c769f2d54ffbc52f5e4f06b557df176a4ab9fd881f7c585d7398ac2512041'
    assert [r['event'] for r in events[:2]] == ['candidate_started','fatal_error']
    trace = events[1]['detail']
    assert 'line 303, in eval_policy' in trace and 'line 116, in play_once' in trace
    assert 'left_action[1][0].target_pose[2] -= delta_dis' in trace and trace.endswith('IndexError: list index out of range\n')
    assert not (ROOT/'pairs'/TASK/'0000.json').exists()
    assert not list((ROOT/'runs'/TASK/'search/episodes').glob('*.json'))
    assert protocol()['task_seed_starts'][TASK]==SEED
    return dict(task=TASK, scene_id=0, seed=SEED, original_job=ORIGINAL,
                original_worker_log_sha256=sha(log), original_journal_sha256='286c769f2d54ffbc52f5e4f06b557df176a4ab9fd881f7c585d7398ac2512041',
                manifest_sha256=sha(ROOT/'MANIFEST.json'), traceback=trace,
                source_inference='put_bottles_dustbin.play_once:115 obtains left_action from Base_Task.grasp_actor; line 116 indexes the first move action. grasp_actor returns (None, []) only when plan_success is false. Every other completed return contains at least two actions and a first move with a seven-coordinate pose (choose_grasp_pose, robot.create_target_pose_list, transforms.rotate_along_axis), so target_pose[2] exists. A None target would already raise in Action.__init__. The native expert success predicate requires plan_success and check_success.',
                original_fatal_event_preserved=True, policy_outcome_used_for_selection=False,
                already_adjudicated=bool(prior_adjudication))


def adjudicate():
    evidence = dustbin_evidence()
    issued = evidence.pop('already_adjudicated')
    if (HERE/'EVIDENCE.json').exists():
        assert read(HERE/'EVIDENCE.json')==evidence
    else:
        write(HERE/'EVIDENCE.json',evidence)
    if not issued:
        record_event(ROOT,TASK,0,SEED,'expert_rejected',DETAIL)
    assert next_candidate(ROOT,TASK,0,SEED,protocol()['max_seed_candidates'])==SEED+1


def watch():
    shard = HERE.parent
    plan = read(shard/'plan.json')
    marker = shard/'sco_02/submission/CREATE_ATTEMPT.json'
    while True:
        try:
            job = json.loads(submit.call(['acp','jobs','describe',ORIGINAL,'--workspace-name',plan['workspace'],'-o','json']))
        except (OSError, RuntimeError, ValueError) as error:
            status('retry_read_only_query', error=str(error))
            time.sleep(60)
            continue
        assert (job['name'],job['display_name'])==(ORIGINAL,plan['name'])
        state = job['state']
        if state in SUCCESS:
            status('finished_without_resubmission', original_state=state)
            return
        if state not in ABNORMAL:
            status('waiting_for_s0_exit',original_state=state)
            time.sleep(60)
            continue
        if marker.exists():
            # A previous create might have succeeded even if its response was lost.
            submit.main('s0',True,2)
            status('attempt2_reconciled', attempt2=read(marker.parent/'STATUS.json')['job'])
            return
        # A suspended/terminating allocation might still be writing. Wait for release.
        with (shard/'worker.lock').open('a+') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                status('waiting_for_s0_worker_release', original_state=state)
                time.sleep(60)
                continue
            adjudicate()
        status('submitting_attempt2',original_state=state)
        submit.main('s0',False,2)
        status('attempt2_submitted',attempt2=read(marker.parent/'STATUS.json')['job'])
        return


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check-only',action='store_true')
    if p.parse_args().check_only:
        print(json.dumps(dustbin_evidence()))
    else:
        with (HERE/'watch.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                watch()
            except Exception as error:
                status('needs_attention',error=repr(error))
                raise
