"""Replay the admitted stapler scene only through its first numerical gate."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import runpy
import sys
from uuid import uuid4

import torch

from common import ROOT, canonical_pair, pair_path, read, sha, verify, write
import common
import sr_adapter
from budget_router import CallCounter, Router
from runtime import ActionLoop

HERE = Path(__file__).resolve().parent
TASK = 'press_stapler'
CASE_ID = 4
PAIR_DIGEST = '75377dafbc9b607fa3ab8adb05f5543d15ce40f53cde4094c9b5f8db21ea2812'


class FinishedWarmup(Exception):
    pass


def compare(actual, reference):
    a, b = actual.float(), reference.float()
    delta = a - b
    finite = torch.isfinite(delta)
    result = dict(shape=list(a.shape), actual_dtype=str(actual.dtype),
                  nonfinite_actual=int((~torch.isfinite(a)).sum()),
                  nonfinite_reference=int((~torch.isfinite(b)).sum()),
                  exact=torch.equal(a, b))
    if not bool(finite.all()):
        return dict(result, rmse=None, max_abs=None, passes_original_limits=False)
    magnitude = delta.abs()
    index = tuple(int(v) for v in torch.unravel_index(magnitude.argmax(), magnitude.shape))
    rmse = float(delta.square().mean().sqrt())
    peak = float(magnitude[index])
    return dict(result, rmse=rmse, max_abs=peak, max_index=list(index),
                actual_at_max=float(a[index]), reference_at_max=float(b[index]),
                passes_original_limits=rmse <= .02 and peak <= .25)


def main():
    verify()
    assert ROOT == HERE.parents[1]
    os.environ.update(SR_TASK=TASK, SR_METHOD='search', ACS_ADMISSION_ONLY='0')
    pair = canonical_pair(TASK, CASE_ID)
    assert pair['scene_seed'] == 1960737200 and sha(pair_path(TASK, CASE_ID)) == PAIR_DIGEST
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    out = HERE / 'attempts' / stamp
    out.mkdir(parents=True)
    print('DIAGNOSTIC_DIRECTORY', out, flush=True)
    os.environ['SR_OUTPUT'] = str(out)
    cfg = read(ROOT / 'runs' / TASK / 'search/config.json')
    cfg['eval_output_dir'] = str(out)
    write(out / 'config.json', cfg)
    report = dict(scene_seed=pair['scene_seed'], pair_sha256=PAIR_DIGEST,
                  instruction=pair['instruction'], manifest_sha256=sha(ROOT / 'MANIFEST.json'),
                  case_id=CASE_ID, scene_id=2, scored_episode=False,
                  gpu=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    write(out / 'diagnostic.json', report)
    native_warm = Router.warm

    def diagnose(router, args):
        assert router.warming and router.case['case_id'] == CASE_ID and router.plan_index == 0
        try:
            native_warm(router, args)
        except AssertionError as error:
            tb = error.__traceback__
            while tb is not None and tb.tb_frame.f_code is not native_warm.__code__:
                tb = tb.tb_next
            if tb is None:
                raise
            loc = tb.tb_frame.f_locals
            if not {'arm', 'rmse', 'peak', 'eager', 'value'} <= loc.keys():
                raise
            observation = compare(loc['value'], loc['eager'])
            report['original_warmup'] = dict(passed=False, arm=loc['arm'],
                                              line=tb.tb_lineno, comparison=observation)
        else:
            report['original_warmup'] = dict(passed=True, measurements=router.gate)
        write(out / 'diagnostic.json', report)
        report['arms'] = {}
        for arm, graph in router.loops.items():
            spec = router.bank[arm]
            visits = CallCounter(spec['mask'])
            eager = ActionLoop(router.model, mask=spec['mask'], observer=visits)(*args).clone()
            assert (visits.visits, visits.calls) == (300, 97)
            graphed = graph(*args).clone()
            plain = graph.loop(*args).clone()
            replay = graph(*args).clone()
            report['arms'][arm] = dict(mask_sha256=spec['mask_sha256'], observed_refreshes=visits.calls,
                graph_vs_eager=compare(graphed, eager), compiled_vs_eager=compare(plain, eager),
                graph_vs_compiled=compare(graphed, plain), replay_vs_graph=compare(replay, graphed))
            torch.save(dict(eager=eager.cpu(), compiled=plain.cpu(), graph=graphed.cpu(), replay=replay.cpu()),
                       out / f'{arm}_warmup_outputs.pt')
            write(out / 'diagnostic.json', report)
        raise FinishedWarmup

    def selected_cases(scene_count):
        assert scene_count == 10
        return [CASE_ID]

    def isolated_episode(task, method, index):
        assert (task, method, index) == (TASK, 'search', CASE_ID)
        return None

    Router.warm = diagnose
    common.execution_order = selected_cases
    common.load_episode = isolated_episode
    sr_adapter.job_dir = lambda task: out
    # Both the native evaluator's output path and the adapter's output path
    # point into this attempt. The adapter exits during warmup, before step().
    native_root = ROOT / 'robotwin_root'
    entry = native_root / 'script/eval_policy.py'
    os.chdir(native_root)
    sys.path.insert(0, str(entry.parent))
    sys.argv = [str(entry), '--config', str(out / 'config.json')]
    try:
        runpy.run_path(str(entry), run_name='__main__')
    except FinishedWarmup:
        print('DIAGNOSTIC_COMPLETE', json.dumps(report, allow_nan=False), flush=True)
        return
    raise RuntimeError('Expected first warmup to terminate this diagnostic')


if __name__ == '__main__':
    main()
