"""Build development-only ACS tables with a common causal probe prefix."""
import sys
import itertools
import numpy as np
from common import ROOT, BASE, VIDEO, JOINT, CAL, BUDGETS, read, dump, sha
sys.path.append(str(BASE))
from protocol import fixed_mask, optimal_updates, schedule_score, validate_mask


def solve(sim, budget):
    if budget == 0:
        return np.zeros((10, 30), dtype=bool), []
    counts = (~fixed_mask(budget)).sum(0)
    mask = np.ones((10, 30), dtype=bool)
    for layer, count in enumerate(counts):
        if layer < 3:
            # Step zero plus an exact DP on steps 1..9: second-step shallow
            # activations exist before selecting any budget-specific suffix.
            tail, _ = optimal_updates(sim[layer, 1:, 1:], int(count)-1)
            updates = [0] + [t+1 for t in tail]
        else:
            updates, _ = optimal_updates(sim[layer], int(count))
        mask[updates, layer] = False
    repairs = []
    for target in range(1, 10):
        if not mask[target].all():
            continue
        choices = []
        for layer in range(30):
            old = np.flatnonzero(~mask[:, layer]).tolist()
            for donor in old:
                if donor == 0 or (layer < 3 and donor == 1) or (~mask[donor]).sum() <= 1:
                    continue
                new = sorted(set(old)-{donor}|{target})
                loss = schedule_score(sim[layer], old)-schedule_score(sim[layer], new)
                choices.append((loss, layer, donor))
        loss, layer, donor = min(choices)
        mask[target, layer] = False
        mask[donor, layer] = True
        repairs.append(dict(layer=layer, donor=donor, target=target, score_loss=loss))
    validate_mask(mask, budget)
    assert not mask[:1].any() and not mask[1, :3].any()
    return mask, repairs


def main():
    assert not (ROOT/'MANIFEST.json').exists(), 'Already sealed'
    dependencies = {}
    def pin(p, expected=None):
        p = Path(p)
        h = sha(p)
        assert expected is None or expected == h, str(p)
        dependencies[str(p)] = h
    from pathlib import Path
    records = read(BASE/'INPUTS.json')['states']
    calibration = [s for s in records if s['episode_rank']==0 and s['task_index']<8]
    features = []
    for s in calibration:
        p = CAL/'features/calibration'/f"state_{s['id']:03d}"
        receipt = read(p/'COMPLETE.json')
        pin(p/'COMPLETE.json')
        pin(p/'similarities.npz', receipt['files']['similarities.npz'])
        with np.load(p/'similarities.npz') as f:
            features.append(f['cosine'])
    sim = np.mean(np.stack(features), axis=0, dtype=np.float64)
    np.save(ROOT/'similarity.npy', sim)
    schedules = {}
    for b in BUDGETS:
        mask, repairs = solve(sim, b)
        schedules[str(b)] = dict(mask=mask.tolist(), skipped=int(mask.sum()),
            total=300, updates_per_layer=(~mask).sum(0).tolist(), repairs=repairs)
    dump(ROOT/'SCHEDULES.json', dict(calibration_ids=[s['id'] for s in calibration],
        calibration_tasks=list(range(8)), common_prefix='step0 all30 + step1 first3',
        budgets=schedules, similarity_sha256=sha(ROOT/'similarity.npy')))
    episodes = []
    for s in records:
        if s['rollout_phase'] != 'early':
            continue
        if s['episode_rank']<2 and s['task_index']>=8:
            continue
        ep = dict(s)
        ep['frames'] = list(range(0, ep['episode_length'], 8))
        ep['split'] = ('train','validation','test_seen' if s['task_index']<8 else 'test_unseen')[s['episode_rank']]
        episodes.append(ep)
        pin(s['file'], s['observation_sha256'])
        for p in [s['parquet_path'], *s['video_paths'].values()]:
            pin(p)
    dump(ROOT/'COHORT.json', dict(episodes=episodes, states=sum(len(e['frames']) for e in episodes)))
    for manifest, base in [('source_manifest.json', BASE), ('experiment_manifest.json', BASE), ('manifest.json', VIDEO)]:
        m = read(base/manifest)
        pin(base/manifest)
        for f, h in m['files'].items():
            pin(base/f, h)
        for f, h in m.get('base_files', {}).items():
            pin(BASE/f, h)
    pin(BASE/'BASE_EXECUTION_MANIFEST.json')
    # Existing test observations are reused byte-for-byte, never re-sampled.
    pin(JOINT/'INPUTS.json')
    for s in read(JOINT/'INPUTS.json'):
        pin(s['file'], s['observation_sha256'])
    plan = read(JOINT/'jobs/full/plan.json')
    plan.update(name='fastwam-dynamic-cache-budget-20261025-v1',
        command=f'timeout --signal=TERM --kill-after=60s 10800 bash {ROOT}/worker.sh',
        authorization='你去探索一下吧，这三条路都可以',
        scope='Shared four-budget sweep and three causal feature/selector comparisons; offline only')
    dump(ROOT/'plan.json', plan)
    for p in ROOT.iterdir():
        if p.is_file() and p.suffix in ('.py','.sh','.json','.md','.npy'):
            pin(p)
    dump(ROOT/'MANIFEST.json', dict(files=dependencies, states=sum(len(e['frames']) for e in episodes)))
    print('SEALED', len(dependencies), 'files;', len(episodes), 'episodes', flush=True)


if __name__ == '__main__':
    main()
