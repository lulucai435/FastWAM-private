import json,tempfile,unittest
from pathlib import Path
from schedule import METHODS,command,ready
class Checks(unittest.TestCase):
    def test_each_method_exact_budget(self):
        for method,keep in METHODS.items():
            cmd=command('python','/source',dict(checkpoint='c',stats='s',prototype='p'),'/out',method,'task0')
            self.assertIn(f'EVALUATION.ab_keep={"null" if keep is None else keep}',cmd)
            self.assertIn(f'EVALUATION.ab_mode={"full" if keep is None else "B_shared"}',cmd)
            for arg in ['EVALUATION.eval_num_episodes=20','EVALUATION.action_horizon=32','EVALUATION.num_inference_steps=10','EVALUATION.replan_steps=24','EVALUATION.compile_action_infer=false','EVALUATION.task_name=task0']:self.assertIn(arg,cmd)
    def test_requires_both_conditions_all_twenty(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            self.assertFalse(ready(root,'t'))
            for condition in ['demo_clean','demo_randomized']:
                for episode in range(20):
                    self.assertFalse(ready(root,'t'))
                    p=root/'robotwin'/'t'/condition/f'{episode:04d}.json';p.parent.mkdir(parents=True,exist_ok=True)
                    row=dict(episode_id=episode,observation_hashes={k:'h' for k in ['head_camera','left_camera','right_camera','joint_state']},setup_rng={},actors=[],instruction='x',scene_seed=episode)
                    p.write_text(json.dumps(row))
            self.assertTrue(ready(root,'t'))
            row['episode_id']=77;p.write_text(json.dumps(row))
            with self.assertRaises(AssertionError):ready(root,'t')
    def test_unknown_method_rejected(self):
        with self.assertRaises(KeyError):command('python','s',{},'o','bad','t')
if __name__=='__main__':unittest.main()
