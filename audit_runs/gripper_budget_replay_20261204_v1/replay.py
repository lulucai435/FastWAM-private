"""Causal selection of high-budget plans from observed gripper commands and the previous action chunk."""
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
COHORT = AUDITS / 'fixed68_all50_20261202_v1/paired_latency_final500.json'
STATS = AUDITS.parent / 'data/robotwin_h64_assets/release/robotwin_uncond_3cam_384_dataset_stats.json'
RULES = ('closed_level', 'close_3', 'open_3', 'either_3', 'anticipate_or_either_3')
HANDS = (6, 13)


def read(path):
    return json.loads(Path(path).read_bytes())


def decode(row, stats):
    assert len(row) == 14
    return tuple(row[h] * (stats['global_std'][h] + 1e-8) + stats['global_mean'][h] for h in HANDS)


def bit(value, last):
    if value >= .7:
        return 1
    if value <= .3:
        return 0
    return int(value >= .5) if last is None else last


class Rules:
    def __init__(self):
        self.previous = None
        self.close_until = self.open_until = -1

    def select(self, index, opening, previous_tail):
        current = tuple(bit(v, None if self.previous is None else self.previous[h]) for h, v in enumerate(opening))
        closed = 0 in current
        if self.previous is None:
            self.previous = current
            return dict.fromkeys(RULES, False)
        if any(old > new for old, new in zip(self.previous, current)):
            self.close_until = index + 2
        if any(old < new for old, new in zip(self.previous, current)):
            self.open_until = index + 2
        self.previous = current
        close, release = index <= self.close_until, index <= self.open_until
        anticipated = any(bit(v, current[h]) != current[h] for row in previous_tail for h, v in enumerate(row))
        return dict(zip(RULES, (closed, close, release, close or release, anticipated or close or release)))


def replay(plans, stats):
    rules = Rules()
    selected = Counter()
    tail = []
    for i, p in enumerate(plans):
        assert i == p['planning_index']
        opening = decode(p['proprio'][0], stats['state']['default'])
        assert all(-.001 <= v <= 1.001 for v in opening)
        selected.update(rules.select(i, opening, tail))
        assert len(p['action']) == 32
        tail = [decode(row, stats['action']['default']) for row in p['action'][8:16]]
    return {'plans': len(plans), **selected}


def summarize(rows):
    total = sum(r['plans'] for r in rows)
    return {'tasks':len({r['task'] for r in rows}), 'scenes':len(rows), 'plans':total,
            'rules': {name: {'high':sum(r[name] for r in rows),
                             'high_rate':sum(r[name] for r in rows) / total,
                             'hit_scenes':sum(r[name] > 0 for r in rows),
                             'at_cap_3':sum(min(3,r[name]) for r in rows),
                             'at_cap_6':sum(min(6,r[name]) for r in rows)} for name in RULES}}


def main():
    cohort, stats = read(COHORT), read(STATS)
    rows = {'fixed97': [], 'fixed68_with_raw_signals': []}
    missing = []
    for case in cohort['cases']:
        for arm, record in zip(cohort['record_order'], case['records']):
            path = Path(record)
            if arm == 'fixed97':
                plans = (r := read(path))['plans']
                if not all('proprio' in plan and 'action' in plan for plan in plans):
                    missing.append({'task':case['task'], 'scene':case['scene'], 'record':str(path)})
                    continue
                key = arm
            elif arm == 'fixed68' and path.parent.parent.parent.name == 'primitive_low68_shared50_20261201_v1':
                r = read(path)
                plans = [json.loads(line) for line in Path(r['trace']).read_bytes().splitlines()]
                key = 'fixed68_with_raw_signals'
            else:
                continue
            assert r['pair_sha256'] == case['pair_sha256'] and len(plans) == r['replans']
            assert all(p['budget'] == (97 if arm == 'fixed97' else 68) for p in plans)
            rows[key].append({'task':case['task'], 'scene':case['scene'], **replay(plans, stats)})
    summary = {k:summarize(v) for k,v in rows.items()}
    assert (summary['fixed97']['scenes']+len(missing),summary['fixed68_with_raw_signals']['scenes']) == (500,40)
    (ROOT/'results.json').write_text(json.dumps({'summary':summary, 'fixed97_missing_signals':missing, 'episodes':rows},indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
