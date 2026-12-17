"""Select before inference, using only gripper history or a separately frozen placebo schedule."""
from functools import lru_cache
from itertools import groupby
import random
from common import ROOT, outdir, read, sha
from gripper_rules import Rules, decode


@lru_cache(None)
def stats():
    return read(ROOT.parents[1]/'data/robotwin_h64_assets/release/robotwin_uncond_3cam_384_dataset_stats.json')


def random_windows(flags, pair_hash):
    """Uniform gap allocation conditional on horizon, total dose, and multiset of run lengths."""
    assert flags and not flags[0]
    lengths = [sum(1 for _ in run) for high, run in groupby(flags) if high]
    if not lengths:
        return set()
    rng = random.Random('FastWAM-grip-placement-v1/' + pair_hash)
    rng.shuffle(lengths)
    extra = len(flags) - 1 - sum(lengths) - (len(lengths) - 1)
    bars = sorted(rng.sample(range(extra + len(lengths)), len(lengths)))
    selected = set()
    prev = -1
    pos = 1
    for length, bar in zip(lengths, bars):
        pos += bar - prev - 1
        selected.update(range(pos, pos + length))
        pos += length + 1
        prev = bar
    assert 0 not in selected and max(selected) < len(flags) and len(selected) == sum(flags)
    return selected


class Controller:
    def __init__(self, arm, task, scene, pair_hash):
        self.arm = arm
        self.high_count = 0
        self.rules = Rules()
        self.reference = None
        if arm == 'random':
            path = outdir('edge',task)/'episodes'/f'{scene:04d}.json'
            episode = read(path)
            assert episode['pair_sha256'] == pair_hash and episode['arm'] == 'edge'
            flags = [p['budget'] == 150 for p in episode['plans']]
            self.high_indices = random_windows(flags, pair_hash)
            self.reference = dict(path=str(path), sha256=sha(path), horizon=len(flags),
                                  high_indices=sorted(self.high_indices), high_count=sum(flags))
        else:
            stats()

    def decode_opening(self, normalized):
        return decode(normalized, stats()['state']['default'])

    def decode_tail(self, normalized):
        assert len(normalized) == 8
        return [decode(row, stats()['action']['default']) for row in normalized]

    def decide(self, index, opening=None, previous_tail=None):
        if self.arm == 'random':
            high = index in self.high_indices
        else:
            assert len(opening) == 2 and all(-.001 <= v <= 1.001 for v in opening)
            flags = self.rules.select(index, opening, previous_tail or [])
            high = flags['either_3' if self.arm == 'edge' else 'anticipate_or_either_3']
        result = dict(arm=self.arm, plan_index=index, high_count_before=self.high_count,
                      budget=150 if high else 68, opening=opening, previous_tail=previous_tail)
        self.high_count += int(high)
        return result
