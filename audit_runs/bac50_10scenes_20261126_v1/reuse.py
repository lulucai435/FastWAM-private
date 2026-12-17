"""Retain a closed-loop outcome only after checking method, pair, trace and video."""
import importlib.util
import fcntl
from functools import lru_cache
from common import ARMS, ROOT, PREVIOUS, cases, episode_path, existing_pair, job_dir, load_episode, pair_path, protocol, sha, write


@lru_cache(None)
def previous():
    spec = importlib.util.spec_from_file_location('two_scene_static', PREVIOUS/'common.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def import_if_identical(task, case):
    arm, scene, idx = case['arm'], case['scene_id'], case['case_id']
    path = episode_path(task,idx)
    if path.exists() or scene >= 2:
        return False
    old = previous()
    source = old.episode_path(task, idx)
    if not source.exists():
        return False
    pair = existing_pair(task,scene)
    original_pair = old.existing_pair(task,scene)
    if pair is None or original_pair is None:
        return False
    equivalent = lambda p: {k:v for k,v in p.items() if k != 'manifest_sha256'}
    if equivalent(pair) != equivalent(original_pair):
        print('DIFFERENT_LEGACY_SCENE',task,scene,arm,flush=True)
        return False
    r = old.load_episode(task,idx)
    assert r['case'] == case
    new_pair = pair_path(task,scene)
    receipt = dict(r, case=case, manifest_sha256=sha(ROOT/'MANIFEST.json'),
                   source_manifest_sha256=protocol()['source_manifest_sha256'], pair_path=str(new_pair),
                   pair_sha256=sha(new_pair), reused_from=dict(episode=str(source),episode_sha256=sha(source),
                       manifest_sha256=r['manifest_sha256'],pair_sha256=r['pair_sha256']))
    write(path,receipt)
    assert load_episode(task,idx,artifacts=False) is not None
    print('REUSED_STATIC',task,scene,arm,flush=True)
    return True


if __name__ == '__main__':
    from analyze import report
    imported = 0
    for task in protocol()['tasks']:
        for arm in ARMS:
            directory = job_dir(task,arm)
            directory.mkdir(exist_ok=True,parents=True)
            with (directory/'worker.lock').open('a') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                for c in cases(task)[:4]:
                    if c['arm']==arm:
                        imported += import_if_identical(task,c)
    report()
    print('REUSED_STATIC_TOTAL',imported,flush=True)
