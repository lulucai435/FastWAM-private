"""Execute the full FastWAM or the task's post-BUA branch schedule once per plan."""

from contextlib import ExitStack, contextmanager
from functools import partial
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parents[1] / 'full_bac50_sr_20261125_v1'
REFERENCE = EXPERIMENT.parent / 'full_bac_20261021_v1'
sys.path.insert(0, str(EXPERIMENT))
from bac_workload import FULL_MASK, KINDS, workload_for_arm


def load_bac_loop():
    # The old experiment also contains a common.py; import only its BAC runtime.
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location('fastwam_full_bac_runtime', REFERENCE/'bac_runtime.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BACLoop


def observe_forwards(model, mask, run):
    """Count real module forwards on the uncaptured path used to validate the graph."""
    events = []
    def hook(branch, _module, _inputs, _output):
        events.append(branch)

    with ExitStack() as hooks:
        assert len(model.action_expert.blocks) == 30
        for layer, block in enumerate(model.action_expert.blocks):
            modules = (block.self_attn.o, block.cross_attn, block.ffn)
            for kind, module in enumerate(modules):
                handle = module.register_forward_hook(partial(hook, 3*layer+kind))
                hooks.callback(handle.remove)
        value = run()
    expected = [b for row in mask for b in range(90) if not row[b]]
    assert events == expected, 'Observed residual branch forwards disagree with the schedule'
    return value, {kind:sum(b % 3 == i for b in events) for i, kind in enumerate(KINDS)}


@contextmanager
def restore_rng_after(model):
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    device = torch.device(model.device)
    try:
        with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def full300_gate(model, native, args, kwargs):
    """Verify the actual released inference function; remove hooks before scoring."""
    with restore_rng_after(model):
        result, counts = observe_forwards(model, FULL_MASK, lambda: native(*args, **kwargs))
        expected = torch.as_tensor(result['action']).clone()
    with restore_rng_after(model):
        actual = torch.as_tensor(native(*args, **kwargs)['action'])
    spec = workload_for_arm('full300')
    assert counts == spec['refreshed_by_kind'] and torch.equal(expected, actual)
    receipt = dict(**spec, observed_refreshed_by_kind=counts)
    return dict(passed=True, arms={'full300':receipt}, native_replay_exact=True)


class Router:
    def __init__(self, model):
        from runtime import ActionLoop, GraphLoop
        with (ROOT/'SCHEDULES.json').open() as source:
            entry = json.load(source)['by_task'][os.environ['SR_TASK']][os.environ['SR_ARM']]
        self.model = model
        self.workload = entry['workload']
        self.mask = entry['mask']
        self.bac_loop = load_bac_loop()
        self.dense = ActionLoop(model)
        self.eager = self.bac_loop(model, mask=self.mask)
        self.graph = GraphLoop(self.bac_loop(model, mask=self.mask, compiled=True))
        self.warming = False
        self.reset(None)

    def reset(self, case):
        self.case = case
        self.plan_index = 0
        self.pending_decision = None
        self.last = None

    def prepare_decision(self, plan_index, decision):
        assert not self.warming and self.case is not None and self.pending_decision is None
        assert type(plan_index) is int and self.plan_index == plan_index
        assert decision['plan_index'] == plan_index and decision['arm'] == self.case['arm']
        assert decision['arm'] == os.environ['SR_ARM']
        self.pending_decision = dict(plan_index=plan_index, decision=dict(decision))

    def warm(self, args):
        assert torch.equal(self.dense(*args), self.bac_loop(self.model)(*args))
        expected, counts = observe_forwards(self.model, self.mask, lambda: self.eager(*args))
        assert counts == self.workload['refreshed_by_kind']
        actual = self.graph(*args).clone()
        diff = actual.float() - expected.float()
        rmse, peak = float(diff.square().mean().sqrt()), float(diff.abs().max())
        assert rmse <= 0.02 and peak <= 0.25, (rmse, peak)
        changed = (-args[0], *args[1:])
        diff = self.graph(*changed).float() - self.eager(*changed).float()
        changed_rmse, changed_peak = float(diff.square().mean().sqrt()), float(diff.abs().max())
        assert changed_rmse <= 0.02 and changed_peak <= 0.25, (changed_rmse, changed_peak)
        assert torch.equal(actual, self.graph(*args))
        measured = dict(**self.workload, observed_refreshed_by_kind=counts,
                        eager_to_graph_rmse=rmse, eager_to_graph_max_abs=peak,
                        changed_input_rmse=changed_rmse, changed_input_max_abs=changed_peak)
        self.gate = dict(passed=True, arms={self.case['arm']:measured}, dense_bac_matches_native_eager=True,
                         replay_exact_after_changed_input=True)
        return actual

    def freeze(self):
        self.graph.allow_capture = False

    def __call__(self, *args):
        if self.warming:
            return self.warm(args)
        pending = self.pending_decision
        assert pending is not None and pending['plan_index'] == self.plan_index
        arm = pending['decision']['arm']
        action = self.graph(*args)
        self.last = dict(**self.workload, arm=arm, decision=pending['decision'],
                         plan_index=self.plan_index, shadow_extra_submodule_calls=0)
        self.plan_index += 1
        self.pending_decision = None
        return action
