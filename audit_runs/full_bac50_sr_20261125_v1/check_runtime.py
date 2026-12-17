"""CPU integration check of the stock gate and BAC scored router with small tensors."""
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent / 'full_bac_20261021_v1'
sys.path.insert(0, str(ROOT/'closed_loop'))
from budget_router import Router, full300_gate
import budget_router
from bac_workload import KINDS, workload_for_arm
from calibration.collect import make_schedule
sys.path.append(str(REFERENCE))
from test_bac import RuntimeTests
from bac_runtime import BACLoop


class Hookable(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


class Replay:
    def __init__(self, fn):
        self.fn = fn
        self.allow_capture = True

    def __call__(self, *args):
        return self.fn(*args)


def main():
    ref = RuntimeTests()
    ref.setUp()
    try:
        for b in ref.model.action_expert.blocks:
            b.self_attn.o = Hookable(b.self_attn.o)
            b.cross_attn = Hookable(b.cross_attn)
            b.ffn = Hookable(b.ffn)
        dense = BACLoop(ref.model)
        def native(*args):
            return {'action':dense(*args) + torch.rand(1)}
        state = torch.random.get_rng_state()
        gate = full300_gate(ref.model, native, ref.args, {})
        assert torch.equal(state, torch.random.get_rng_state())
        assert gate['arms']['full300']['observed_refreshed_by_kind'] == dict.fromkeys(KINDS, 300)
        assert not any(b.ffn._forward_hooks for b in ref.model.action_expert.blocks)

        path, = (REFERENCE/'attempts').glob('*/calibration/statistics.npz')
        quotas = json.loads((ROOT/'CALIBRATION_PROTOCOL.json').read_text())['updates_per_layer']
        with np.load(path, allow_pickle=False) as stats:
            entry = make_schedule(stats['cosines'].mean(0), stats['l1'].mean(0), quotas)
        expected = workload_for_arm('bac75', entry)
        assert expected['pre_bua_refreshed_submodules'] == 291
        assert expected['bua_added_submodules'] > 0
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            (directory/'SCHEDULES.json').write_text(json.dumps({'by_task':{'test':entry}}))
            runtime = types.SimpleNamespace(ActionLoop=lambda m:BACLoop(m), GraphLoop=Replay)
            with ExitStack() as stack:
                stack.enter_context(patch.dict(sys.modules, runtime=runtime))
                stack.enter_context(patch.dict(os.environ, SR_TASK='test'))
                stack.enter_context(patch.object(budget_router, 'EXPERIMENT', directory))
                stack.enter_context(patch.object(torch, 'compile', lambda fn, **kwargs:fn))
                router = Router(ref.model)
                router.reset({'arm':'bac75'})
                decision = {'arm':'bac75', 'plan_index':0}
                router.prepare_decision(0, decision)
                router.warming = True
                reference = router(*ref.args)
                router.warming = False
                assert router.plan_index == 0 and router.pending_decision['decision'] == decision
                router.freeze()
                assert torch.equal(reference, router(*ref.args))
                assert router.plan_index == 1 and router.pending_decision is None
                assert router.last['mask_sha256'] == expected['mask_sha256']
                assert router.gate['arms']['bac75']['observed_refreshed_by_kind'] == expected['refreshed_by_kind']
        print('CPU_RUNTIME_OK', expected['pre_bua_refreshed_submodules'], expected['bua_added_submodules'],
              expected['refreshed_by_kind'], 'stock eager 900, BAC gates and single-plan dispatch verified')
    finally:
        ref.tearDown()


if __name__ == '__main__':
    main()
