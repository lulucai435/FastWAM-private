"""Frozen online definitions from gripper_budget_replay_20261204_v1/replay.py."""
RULES = ('closed_level', 'close_3', 'open_3', 'either_3', 'anticipate_or_either_3')
HANDS = (6, 13)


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


