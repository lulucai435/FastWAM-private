import ast
from pathlib import Path
import sys
from types import MethodType

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'experiments/libero'), str(ROOT / 'src')]
from run_video_kv_reuse_audit import equal_cache, forbid_environment, paired_calls, verify_manifest
from video_kv_reuse_runtime import OfflineKVAdapter
from test_future_prior_probe import tiny_model


@pytest.mark.parametrize('reverse', [False, True])
def test_eight_call_pair_actual_tiny_dit(tiny_model, reverse):
    model, kwargs, _ = tiny_model
    encode = model._encode_input_image_latents_tensor
    def shifted(self, input_image, **kw):
        return encode(input_image=input_image, **kw) + input_image.mean()
    model._encode_input_image_latents_tensor = MethodType(shifted, model)
    adapter = OfflineKVAdapter(model, compiled=False)
    adapter.install()
    try:
        old_args = dict(kwargs, input_image=kwargs['input_image'] + .25, proprio=kwargs['proprio'] + 2)
        wrong_args = dict(kwargs, input_image=kwargs['input_image'] - 1, proprio=kwargs['proprio'] - 2)
        old = adapter.call(lambda: model.infer_action(**old_args), key=('a', 0, 0, 0), sampler='zero_n1_s050')['cache']
        wrong = adapter.call(lambda: model.infer_action(**wrong_args), key=('b', 0, 0, 0), sampler='zero_n1_s050')['cache']
        record, fresh = paired_calls(adapter, lambda: model.infer_action(**kwargs), ('a', 0, 0, 1), old, wrong, reverse=reverse)
        assert fresh.key == ('a', 0, 0, 1)
        assert len(record['kv_drift']['layers']) == 2
        assert record['latent_drift']['l2'] == pytest.approx(.25)
        assert sum(c['counts']['action'] for g in record['samplers'].values() for c in g['calls'].values()) == 44
        assert sum(c['counts']['prefill_compute'] for g in record['samplers'].values() for c in g['calls'].values()) == 2
        assert all(g['order'][:2] == (['reuse', 'fresh'] if reverse else ['fresh', 'reuse']) for g in record['samplers'].values())
        with pytest.raises(AssertionError):
            paired_calls(adapter, lambda: None, ('a', 0, 1, 1), old, wrong)
        with pytest.raises(AssertionError):
            equal_cache(old, fresh)
    finally:
        adapter.restore()


def test_no_environment_training_or_future_calls_in_runner():
    with pytest.raises(RuntimeError, match='forbidden'):
        forbid_environment()
    tree = ast.parse((ROOT / 'experiments/libero/run_video_kv_reuse_audit.py').read_text())
    called = {n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id
              for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, (ast.Attribute, ast.Name))}
    assert not called.intersection({'get_libero_env', 'run_single_episode', 'infer_joint', 'step',
                                   'backward', 'train', 'replay_baseline', 'decode_latents'})


def test_manifest_file_changes_are_rejected(tmp_path):
    import hashlib,json
    (tmp_path/'source.py').write_text('original\n')
    files = [dict(path='source.py', sha256=hashlib.sha256(b'original\n').hexdigest())]
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    (tmp_path/'MANIFEST.json').write_text(json.dumps(dict(files=files, sha256=digest)))
    assert verify_manifest(tmp_path) == digest
    (tmp_path/'source.py').write_text('changed\n')
    with pytest.raises(AssertionError):
        verify_manifest(tmp_path)


def test_full_522_transition_collection_accounting(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import run_video_kv_reuse_audit as runner
    from video_kv_reuse_audit import SAMPLERS, build_catalog
    catalog = build_catalog(ROOT/'audit_runs/previous_action_refinement_20260922_v1/frozen_v1', verify_files=False)
    prepared, validated = [], []
    class Adapter:
        model = SimpleNamespace(torch_dtype=torch.float32)
        def call(self, predict, *, key, sampler, warmup=False):
            assert sampler == 'zero_n1_s050'
            prepared.append((tuple(key), warmup))
            return dict(cache=SimpleNamespace(key=tuple(key)), counts=dict(action=1), timing={}, compile_graphs_delta=0)
    def fake_pair(adapter, predict, key, previous, wrong, **kw):
        assert previous.key[:3] == tuple(key[:3]) and previous.key[3]+1 == key[3]
        assert wrong.key[:2] != tuple(key[:2])
        groups = {sampler: dict(calls={mode: dict(counts=dict(action=nfe), timing={}, compile_graphs_delta=0)
                                      for mode in ('fresh','reuse','same','wrong')})
                  for sampler,(nfe,sigma) in SAMPLERS.items()}
        return dict(samplers=groups), SimpleNamespace(key=tuple(key))
    def verify(row, transition, state, **kw):
        assert row['current'] == transition['current'] == state['key']
        validated.append(tuple(row['current']))
    monkeypatch.setattr(runner, 'paired_calls', fake_pair)
    monkeypatch.setattr(runner, 'verify_row', verify)
    runtime = dict(layer_count=2, prompt_template='{task}')
    runner.collect(Adapter(), catalog, lambda state: (lambda: None, None), tmp_path, runtime)
    complete = json.loads((tmp_path/'COLLECTION_COMPLETE.json').read_text())
    assert len(complete['transitions']) == len(set(validated)) == 522
    assert sum(not warm for _,warm in prepared) == 36
    assert runtime['cache_setup_planner_calls'] == runtime['cache_setup_action_nfe'] == 36
    assert runtime['warmup_planner_calls'] == 26 and runtime['warmup_action_nfe'] == 134
    assert runtime['evaluated_planner_calls'] == 4176 and runtime['evaluated_action_nfe'] == 22968
