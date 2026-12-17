"""CPU source-boundary and guard tests, not a claim of GPU runtime success."""
import ast
import copy
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch

from collect import install_action_guards

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('PREFILL_TEST_SOURCE', str(ROOT / 'source_working')))
PARENT = Path('/data/code/FastWAM/audit_runs/one_pass_future_kv_20260924_v1/source_v1')
MODEL = 'src/fastwam/models/wan22/fastwam.py'


def method(path):
    return next(n for n in ast.walk(ast.parse(path.read_text()))
                if isinstance(n, ast.FunctionDef) and n.name == 'infer_action')


class ContractTests(unittest.TestCase):
    def test_only_opt_in_api_and_return_added(self):
        original = method(PARENT / MODEL)
        changed = copy.deepcopy(method(SOURCE / MODEL))
        self.assertEqual(changed.args.args[-1].arg, 'prefill_current_v_only')
        self.assertIs(changed.args.defaults[-1].value, False)
        changed.args.args.pop()
        changed.args.defaults.pop()
        changed.body = [n for n in changed.body if not (isinstance(n, ast.If)
            and ast.unparse(n.test) == 'prefill_current_v_only')]
        self.assertEqual(ast.dump(original), ast.dump(changed))

    def test_return_before_action_schedule_and_loop(self):
        nodes = method(SOURCE / MODEL).body
        export, = [i for i, n in enumerate(nodes) if isinstance(n, ast.If)
                   and ast.unparse(n.test) == 'prefill_current_v_only']
        prefill = [i for i, n in enumerate(nodes) if 'prefill_video_cache(**prefill_kwargs)' in ast.unparse(n)]
        schedule = [i for i, n in enumerate(nodes) if 'build_inference_schedule(' in ast.unparse(n)]
        self.assertTrue(prefill and schedule)
        self.assertLess(max(prefill), export)
        self.assertLess(export, min(schedule))
        self.assertIsInstance(nodes[export].body[0], ast.Return)

    def test_real_export_code_owns_current_slice_and_ignores_future(self):
        node, = [n for n in method(SOURCE / MODEL).body if isinstance(n, ast.If)
                 and ast.unparse(n.test) == 'prefill_current_v_only']
        args = 'prefill_current_v_only,video_cache_v,tokens_per_frame,first_frame_latents,video_seq_len'
        wrapper = ast.parse(f'def export({args}):\n    pass\n').body[0]
        wrapper.body = [node]
        scope = {'torch': torch}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])), '<export>', 'exec'), scope)
        cache = [torch.arange(36).reshape(1, 9, 4).to(torch.bfloat16) + l for l in range(3)]
        latent = torch.ones(1, 2, 1, 2, 2)
        result = scope['export'](True, cache, 3, latent, 9)
        self.assertEqual(result['current_video_v'].shape, (3, 3, 4))
        self.assertEqual(result['actual_action_nfe'], 0)
        for layer in range(3):
            torch.testing.assert_close(result['current_video_v'][layer], cache[layer][0, :3])
        saved = result['current_video_v'].clone()
        for value in cache:
            value.zero_()
        torch.testing.assert_close(result['current_video_v'], saved)
        self.assertIsNone(scope['export'](False, cache, 3, latent, 9))

    def test_action_guards_fail_closed(self):
        expert = torch.nn.Linear(2, 2)
        expert.blocks = [SimpleNamespace(self_attn=SimpleNamespace(q=torch.nn.Linear(2, 2)))]
        model = SimpleNamespace(action_expert=expert, mot=SimpleNamespace(),
                                infer_action_scheduler=SimpleNamespace())
        counts = {'forbidden_action_attempts': 0}
        handles = install_action_guards(model, counts)
        targets = [model._denoise_action_with_video_cache_compiled,
            model._denoise_action_with_video_cache, model.mot.forward_action_with_video_cache_tensor,
            model.action_expert.prepare, model.action_expert,
            model.action_expert.blocks[0].self_attn.q,
            model.infer_action_scheduler.build_inference_schedule]
        for target in targets:
            with self.assertRaisesRegex(RuntimeError, 'ZERO-ACTION-NFE'):
                target(torch.zeros(1, 2))
        self.assertEqual(counts['forbidden_action_attempts'], len(targets))
        for handle in handles:
            handle.remove()


if __name__ == '__main__':
    unittest.main()
