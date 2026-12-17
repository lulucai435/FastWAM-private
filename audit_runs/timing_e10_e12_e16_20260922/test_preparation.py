"""CPU preflight only: does not pretend to validate CUDA timing at runtime."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import benchmark
import recover
import summarize


class PreparationTests(unittest.TestCase):
    def test_historical_counts_and_exact_pairing(self):
        result = recover.recover()
        self.assertTrue(result['identical_initial_states_verified'])
        for setting, calls, successes in [('10', 558, 35), ('12', 472, 35), ('16', 408, 33)]:
            row = result['settings'][setting]
            self.assertEqual((row['episodes'], row['successes']), (36, successes))
            self.assertEqual(row['planner_calls'], calls)
            self.assertEqual(row['normal_action_nfe'], calls * 10)
            self.assertIsNone(row['normal_model_seconds'])
            self.assertIsNone(row['normal_rollout_wall_seconds'])
        self.assertEqual(result['settings']['10']['excluded'][0]['planner_calls'], 24)

    def test_sync_brackets_call(self):
        events = []
        with patch.object(benchmark.torch.cuda, 'synchronize', lambda: events.append('sync')):
            value, elapsed = benchmark.measured(lambda: events.append('call'))
        self.assertEqual(events, ['sync', 'call', 'sync'])
        self.assertIsNone(value)
        self.assertGreaterEqual(elapsed, 0)

    def test_components_restore_even_on_error(self):
        def identity(value):
            return value
        model = SimpleNamespace(_encode_input_image_latents_tensor=identity,
                                encode_prompt=identity, video_expert=SimpleNamespace(prepare=identity),
                                _prefill_video_cache_compiled=identity,
                                _denoise_action_with_video_cache_compiled=identity)
        samples = {}
        with patch.object(benchmark.torch.cuda, 'synchronize', lambda: None):
            with self.assertRaisesRegex(RuntimeError, 'sentinel'):
                with benchmark.component_timers(model, samples):
                    for _ in range(10):
                        self.assertEqual(model._denoise_action_with_video_cache_compiled(7), 7)
                    model._prefill_video_cache_compiled(7)
                    raise RuntimeError('sentinel')
        self.assertIs(model._denoise_action_with_video_cache_compiled, identity)
        self.assertIs(model.video_expert.prepare, identity)
        self.assertEqual(len(samples['action_forward']), 10)
        self.assertEqual(len(samples['video_prefill']), 1)

    def test_statistics(self):
        self.assertEqual(benchmark.stats([1, 2, 3, 4]),
                         dict(n=4, mean_s=2.5, median_s=2.5, p25_s=1.75, p75_s=3.25))

    def test_summary_excludes_warmup_and_does_not_invent_historical_times(self):
        def state(suite):
            return dict(suite=suite, normal_plan_seconds=[1.] * 5, warmup_seconds=[100.],
                        export_plan_seconds=[1.1] * 5,
                        probes=[dict(rgb_total_s=.2, feature_total_s=.5, future_video_s=.05,
                                     decode_s=.1, realized_preprocess_s=.01, rgb_residual_s=.04,
                                     feature_residual_with_encodes_s=.34)] * 5,
                        component_passes=[dict(total_s=1.2, vae_encode=.1, text_encoder=.1,
                                               video_prepare=.1, video_prefill=.1, action_forward=.7, misc_s=.1)] * 5,
                        environment=[dict(warmup=True, two_actions_s=100., six_actions_s=200., done=[False] * 6)] +
                                    [dict(warmup=False, two_actions_s=.5, six_actions_s=1.5, done=[False] * 6)] * 5)
        result = dict(completed=True, normal_policy=dict(H=32, N=10, start_sigma=1, sigma_shift=5, compile=True),
                      gpu='synthetic_fixture', gpu_memory_bytes=0, torch='fixture', cuda='fixture',
                      states=[state(s) for s in summarize.SUITES])
        summary = summarize.summarize(result, recover.recover())
        self.assertEqual(summary['pooled']['plan']['mean_s'], 1.)
        ratios = summary['pooled']['ratios']['mean']
        self.assertEqual(ratios['plan_over_two_actions'], 2.)
        self.assertAlmostEqual(ratios['plan_over_six_actions'], 2 / 3)
        self.assertEqual(ratios['rgb_probe_over_plan'], .2)
        self.assertEqual(summary['historical_comparison']['10']['benchmark_estimated_planning_seconds'], 558.)
        for row in summary['historical_comparison'].values():
            self.assertIsNone(row['historical_normal_model_seconds'])
            self.assertIsNone(row['historical_normal_rollout_seconds'])

    def test_reject_incomplete_or_invalid_timings(self):
        with self.assertRaises(ValueError):
            summarize.summarize(dict(completed=False), {})
        for values in ([], [0.], [float('nan')], [-1.]):
            with self.assertRaises(ValueError):
                summarize.distribution(values)


if __name__ == '__main__':
    unittest.main()
