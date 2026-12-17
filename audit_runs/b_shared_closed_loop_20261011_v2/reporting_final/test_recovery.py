"""Synthetic recovery guard checks, not inference or SR evidence."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'common'))
from completed_robotwin_task import completed_robotwin_task, preserve_task_result


class RecoveryChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.manifest={'code_sha':'code','protocol_sha':'protocol','assets':{'robotwin':{'checkpoint_sha':'checkpoint','prototype_sha':'prototype'}}}
        (self.root/'manifest.json').write_text(json.dumps(self.manifest))
        self.environment=patch.dict(os.environ,{'AB_EXECUTION_MANIFEST':str(self.root/'manifest.json'),'AB_PAIR_ROOT':str(self.root/'pairs')})
        self.environment.start()
        self.args={'task_name':'task0','task_config':'demo_clean','eval_num_episodes':1,'ab_mode':'full','ab_keep':None,'seed':42,'instruction_type':'unseen'}
        self.output=self.root/'output'
    def tearDown(self):
        self.environment.stop();self.temp.cleanup()
    def completed(self):
        row={'benchmark':'robotwin','suite':'robotwin','task_id':'task0','task_name':'task0','condition':'demo_clean',
             'method':'Full','episode_id':0,'keep':None,'code_sha':'code','protocol_sha':'protocol','checkpoint_sha':'checkpoint',
             'prototype_sha':'prototype','policy_seed':42,'success':True,'episode_steps':10,'num_replans':1,
             'initial_state_or_scene_seed':123,'instruction':'move','runtime':[{'method':'Full','layer_calls':[10]*30,
                 'selector_prepare_calls':0,'inference_ms':1.,'action_dit_ms':1.,'selector_ms':0.,'policy_inference_ms':1.}]}
        p=self.output/'episodes/robotwin/task0/demo_clean/0000.json';p.parent.mkdir(parents=True);p.write_text(json.dumps(row))
        pair=self.root/'pairs/robotwin/task0/demo_clean/0000.json';pair.parent.mkdir(parents=True)
        pair.write_text(json.dumps({'scene_seed':123,'instruction':'move','observation_hashes':dict.fromkeys(['head_camera','left_camera','right_camera','joint_state'],'hash'),'actors':[1],'setup_rng':{'state':1}}))
        return p
    def test_incomplete_task_is_not_skipped(self):
        self.assertIsNone(completed_robotwin_task(self.output,self.args))
    def test_complete_task_counts(self):
        self.completed();self.assertEqual(completed_robotwin_task(self.output,self.args),{'successes':1,'episodes':1,'sr':1.})
    def test_provenance_drift_rejected(self):
        p=self.completed();row=json.loads(p.read_text());row['code_sha']='other';p.write_text(json.dumps(row))
        with self.assertRaises(AssertionError):completed_robotwin_task(self.output,self.args)
    def test_existing_task_result_is_immutable(self):
        counts={'sr':.5}
        p=preserve_task_result(self.output,self.args,counts,'first');before=(p.read_bytes(),p.stat().st_mtime_ns)
        preserve_task_result(self.output,self.args,counts,'second')
        self.assertEqual((p.read_bytes(),p.stat().st_mtime_ns),before)
    def test_mismatched_task_result_rejected(self):
        p=preserve_task_result(self.output,self.args,{'sr':.5},'first');before=p.read_bytes()
        with self.assertRaises(AssertionError):preserve_task_result(self.output,self.args,{'sr':.4},'second')
        self.assertEqual(p.read_bytes(),before)


if __name__=='__main__':unittest.main(verbosity=2)
