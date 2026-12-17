"""Compute observed-unit BAC workloads from the pre- and post-BUA schedules."""

import hashlib
import json


KINDS = ('joint_attention', 'context_attention', 'ffn')
FULL_MASK = [[False] * 90 for _ in range(10)]


def digest_mask(mask):
    return hashlib.sha256(json.dumps(mask, separators=(',', ':')).encode()).hexdigest()


def validate_skip_mask(mask):
    assert len(mask) == 10
    assert all(len(row) == 90 and all(type(v) is bool for v in row) for row in mask)
    assert not any(mask[0]), 'Initial denoising step must refresh every branch'


def workload_for_arm(arm, entry=None):
    if arm == 'full300':
        return dict(mask_sha256=digest_mask(FULL_MASK), refreshed_submodules=900,
                    refreshed_by_kind=dict.fromkeys(KINDS, 300),
                    pre_bua_refreshed_submodules=None, bua_added_submodules=None)
    if arm != 'bac75' or entry is None:
        raise ValueError(f'Unknown arm or missing task-specific BAC schedule: {arm}')
    mask, raw = entry['mask'], entry['raw_mask']
    validate_skip_mask(mask)
    validate_skip_mask(raw)
    digest = digest_mask(mask)
    assert digest == entry['mask_sha256']
    selected = entry['selected_blocks']
    assert entry['top_k'] == len(selected) == len(set(selected)) == 5
    assert all(type(b) is int and 0 <= b < 90 for b in selected)
    for step, (before, after) in enumerate(zip(raw, mask)):
        for b in range(90):
            upstream_refresh = b in selected and not all(before[b//3*3+2::3])
            assert after[b] == (before[b] and not upstream_refresh), (step, b)
    by_kind = {kind:sum(row[i::3].count(False) for row in mask)
               for i, kind in enumerate(KINDS)}
    raw_calls = sum(row.count(False) for row in raw)
    calls = sum(by_kind.values())
    assert entry['fresh_by_kind'] == by_kind and entry['fresh_submodule_calls'] == calls
    assert entry['raw_submodule_calls'] == raw_calls
    assert entry['updates_added_by_bua'] == calls - raw_calls
    return dict(mask_sha256=digest, refreshed_submodules=calls, refreshed_by_kind=by_kind,
                pre_bua_refreshed_submodules=raw_calls, bua_added_submodules=calls-raw_calls)
