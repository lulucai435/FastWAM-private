import unittest
import numpy as np
from decision import decide, revision_summary


class ControllerTest(unittest.TestCase):
    def test_first_plan_and_nonfinite_fallback(self):
        model = dict(mean=[0.], std=[1.], coefficient=[1.], intercept=0.)
        self.assertEqual(decide(model, 1., np.array([0.]), False)[0], 165)
        self.assertEqual(decide(model, 1., np.array([np.nan]), True)[0], 165)
        self.assertEqual(decide(model, 1., np.array([1.]), True)[0], 97)
        self.assertEqual(decide(model, 1., np.array([2.]), True)[0], 165)

    def test_revision_uses_only_previous_unexecuted_overlap(self):
        old = np.zeros((32, 14), np.float32); current = np.zeros((8, 14), np.float32)
        old[:8] = 100; old[16:] = 200
        np.testing.assert_array_equal(revision_summary(current, old), np.zeros(4))
        old[8, 6] = 3
        self.assertEqual(revision_summary(current, old)[2], 3.)
        self.assertEqual(revision_summary(current, old)[3], 0.)

    def test_future_observations_do_not_change_earlier_budget(self):
        from fit_controller import replay
        model = dict(mean=np.zeros(45).tolist(), std=np.ones(45).tolist(),
                     coefficient=np.r_[np.zeros(41), 1., 0., 0., 0.].tolist(), intercept=0.)
        fitted = dict(model=model, threshold=.5)
        rows = [dict(task='a', episode='a0', plan_index=i,
             f=dict(baseline41=np.zeros(41), cached_clean8=np.ones((8,14))*i),
             distance={'97':1.}, actions={97:np.ones((32,14))*10,165:np.zeros((32,14))}) for i in range(4)]
        first = replay(rows, 'revision', fitted)['episodes'][0]['trace']
        rows[-1]['f']['cached_clean8'][:] = -1000
        second = replay(rows, 'revision', fitted)['episodes'][0]['trace']
        self.assertEqual([r['budget'] for r in first[:-1]], [r['budget'] for r in second[:-1]])

    def test_replay_commits_selected_low_action(self):
        from fit_controller import replay
        model = dict(mean=np.zeros(45).tolist(), std=np.ones(45).tolist(),
                     coefficient=np.r_[np.zeros(41), 1., 0., 0., 0.].tolist(), intercept=0.)
        rows = [dict(task='a', episode='a0', plan_index=i,
             f=dict(baseline41=np.zeros(41), cached_clean8=np.zeros((8,14))),
             distance={'97':1.}, actions={97:np.ones((32,14))*10,165:np.zeros((32,14))}) for i in range(3)]
        trace = replay(rows, 'revision', dict(model=model, threshold=.5))['episodes'][0]['trace']
        self.assertEqual([r['budget'] for r in trace], [165, 97, 165])
        self.assertGreater(trace[2]['features'][-4], 9.)


if __name__ == '__main__': unittest.main()
