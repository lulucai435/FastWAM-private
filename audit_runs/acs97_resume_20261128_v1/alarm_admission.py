"""Record the verified pre-policy missing expert target for one alarm-clock candidate."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'acs50_10scenes_20261126_v1'
TASK, SCENE, SEED = 'click_alarmclock', 6, 1960704600
BEFORE = '3a0e9b1bda0050ea40a5f87812f32b4af5908c9fca3a5390353f240f37ae985e'
TRACE = 'ce42bae51a37713e7ad21c4b792b6fb8a2ec15ebdf1ac961dc06f189c523021b'
WORKER_LOG = '840e19d321bd49463b67a67038786de9435559a6b6da112ce4876cb9d730be68'
SOURCES = {
    'MANIFEST.json': '1ba7ff215a85229056db6df257eccba1931cd234567aae23a4944e3e1494770c',
    'PROTOCOL.json': '8c537e7f8a4a4669cf8791b0498c3a92a01147bda81109535d060bca17c0d689',
    'scene_admission.py': '7f16d4040b09bf79ac659f2d6c5c487cbbdd6a47c0f235ba6fe35461373b15c3',
    'robotwin_root/script/eval_policy.py': '3bb806329678103a1ed901cd635ba9f2f3e348c5e7776de7701acab4986e4270',
    'robotwin_root/envs/click_alarmclock.py': 'f69a1ad4f1b483ab0dd82d8bad872e12047ed8d898f1fa4058de9e382ddeef49',
    'robotwin_root/envs/_base_task.py': 'a4fa65537d2ba34206b89980b031e0bdc543561e01b0b1a0ae735617d577d2e7',
}
ATTEMPTS = ('20261126T211054_1c24cfe9', '20261127T024443_fe9e64e7')
DETAIL = ('Reviewed missing native expert move target in click_alarmclock.play_once line 55. '
          f'The same pre-policy error occurred in two admission-only workers, traceback SHA256 {TRACE}. '
          'See acs97_resume_20261128_v1/alarm_receipt.json.')


def digest(content):
    return hashlib.sha256(content).hexdigest()


def repair(apply):
    sys.path.insert(0, str(SOURCE))
    from common import protocol, write
    from scene_admission import journal_path, next_candidate, record_event

    source_lock = SOURCE / 'jobs' / TASK / 'worker.lock'
    with source_lock.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, sha in SOURCES.items():
            assert digest((SOURCE / name).read_bytes()) == sha, name
        receipt = HERE / 'alarm_receipt.json'
        path = journal_path(SOURCE, TASK)
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        event = dict(task=TASK, scene_id=SCENE, scene_seed=SEED,
                     event='expert_rejected', policy_outcome_used_for_selection=False, detail=DETAIL)
        prior = [i for i, r in enumerate(rows) if r == event]
        if receipt.exists():
            assert len(prior) == 1 and digest(b''.join(raw.splitlines(keepends=True)[:prior[0]])) == BEFORE
            assert json.loads(receipt.read_text())['event'] == event
            print('ALREADY_REVIEWED', receipt)
            return
        # A worker interrupted between append and receipt write may rerun safely.
        uncorrected = raw if not prior else b''.join(raw.splitlines(keepends=True)[:prior[0]])
        assert len(prior) <= 1 and digest(uncorrected) == BEFORE
        six = [r for r in map(json.loads, uncorrected.splitlines()) if r['scene_id'] == SCENE]
        assert [r['event'] for r in six] == ['candidate_started','fatal_error'] * 2
        assert all(r['task'] == TASK and r['scene_seed'] == SEED and r['policy_outcome_used_for_selection'] is False for r in six)
        assert six[1]['detail'] == six[3]['detail'] and digest(six[1]['detail'].encode()) == TRACE
        trace_suffix = six[1]['detail'].split('\n', 1)[1]
        logs = {}
        for attempt in ATTEMPTS:
            name = f'admission_runs/{TASK}/worker_sco_{attempt}.log'
            contents = (SOURCE / name).read_bytes()
            assert digest(contents) == WORKER_LOG and contents.decode().endswith(trace_suffix)
            logs[name] = WORKER_LOG
        # Both object variants in the sealed task provide a 4x4 contact-point-0 pose.
        for obj in (1, 3):
            asset = SOURCE / 'robotwin_root/assets/objects/046_alarm-clock' / f'model_data{obj}.json'
            pose = json.loads(asset.read_text())['contact_points_pose'][0]
            assert len(pose) == 4 and all(len(row) == 4 for row in pose)
        assert not (path.parent / f'{SCENE:04d}.json').exists()
        for study in (SOURCE, HERE.parent / 'acs50_noprefix_10scenes_20261126_v1'):
            episodes = study / 'runs' / TASK / 'search/episodes'
            assert not any(episodes.glob('001[23]*')), 'Scene 6 already has a policy artifact'
        spec = protocol()
        args = (SOURCE, TASK, SCENE, spec['task_seed_starts'][TASK], spec['max_seed_candidates'])
        assert next_candidate(*args) == SEED + bool(prior)
        if not apply:
            print('VERIFIED', TASK, SCENE, SEED)
            return
        if not prior:
            record_event(SOURCE, TASK, SCENE, SEED, 'expert_rejected', DETAIL)
        after = path.read_bytes()
        assert after.startswith(uncorrected) and [json.loads(line) for line in after[len(uncorrected):].splitlines()] == [event]
        assert next_candidate(*args) == SEED + 1
        write(receipt, dict(event=event, before_sha256=BEFORE, after_sha256=digest(after),
                            native_trace_sha256=TRACE, sources=SOURCES, independent_attempts=logs,
                            journal=str(path), next_candidate=SEED+1,
                            candidate_selection=spec['cohort_rule'], admissions_scored=0))
        print('REVIEWED', TASK, SCENE, SEED, 'NEXT', SEED+1, receipt)


if __name__ == '__main__':
    options = argparse.ArgumentParser()
    options.add_argument('--apply', action='store_true')
    repair(options.parse_args().apply)
