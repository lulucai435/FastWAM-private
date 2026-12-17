"""SCO CPU configuration checks, not inference results."""
import unittest
from launch_config import METHODS,SOURCE,command,identities,tasks

class LaunchTest(unittest.TestCase):
    def test_complete_separate_scopes(self):
        self.assertEqual(len(tasks('standard')),40)
        self.assertEqual(len(tasks('libero90')),90)
        self.assertEqual(len(identities('standard')),800)
        self.assertEqual(len(identities('libero90')),1800)
        self.assertFalse(identities('standard')&identities('libero90'))
        self.assertEqual({e for _,_,e in identities('standard')},set(range(20)))

    def test_all_six_commands_use_recovery_native_manager(self):
        for stage in ('standard','libero90'):
            for method in METHODS:
                cmd=command('python',dict(checkpoint='checkpoint',stats='stats',prototype='prototype'),stage,method)
                self.assertEqual(cmd[1],str(SOURCE/'experiments/libero/run_libero_manager.py'))
                self.assertIn('/recovery_v1/',cmd[1])
                self.assertIn('EVALUATION.num_trials=20',cmd)
                self.assertIn('EVALUATION.compile_action_infer=false',cmd)
                self.assertIn('EVALUATION.action_horizon=32',cmd)
                self.assertIn('EVALUATION.num_inference_steps=10',cmd)
                self.assertIn('EVALUATION.replan_steps=10',cmd)
                self.assertIn('EVALUATION.num_steps_wait=30',cmd)

    def test_method_budgets_and_outputs(self):
        outputs=set()
        for stage in ('standard','libero90'):
            for method,keep in METHODS.items():
                cmd=command('python',dict(checkpoint='c',stats='s',prototype='p'),stage,method)
                self.assertIn(f'EVALUATION.ab_keep={"null" if keep is None else keep}',cmd)
                self.assertIn(f'EVALUATION.ab_mode={"full" if keep is None else "B_shared"}',cmd)
                outputs.add(next(x for x in cmd if x.startswith('EVALUATION.output_dir=')))
        self.assertEqual(len(outputs),6)
        self.assertEqual(METHODS,{'Full':None,'B_shared_50':49,'B_shared_25':25})

    def test_no_unrecognized_scope(self):
        with self.assertRaises(AssertionError):tasks('smoke')

    def test_no_unrecognized_method(self):
        with self.assertRaises(AssertionError):command('python',{},'standard','random')

if __name__=='__main__':unittest.main()
