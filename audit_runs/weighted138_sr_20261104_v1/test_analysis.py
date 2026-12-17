"""Meaningful aggregation/final-publication checks; no GPU or real outcomes."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parent
SPEC=importlib.util.spec_from_file_location('_weighted138_analysis_test_target',ROOT/'analyze.py')
A=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)


def row(task,method,index,success=True):
    return dict(task=task,method=method,episode_id=index,scene_seed=4300000+index,
        success=success,steps=8,replans=1,rollout_wall_s=1.,
        pair_sha256=f'{task}/{index}',video_sha256='fixture-video',
        plans=[dict(wall_ms=40.,warmup_ms=0.,budget=method,layer_calls=165 if method=='global50_cg' else 138)])


class Common:
    def __init__(self,root):
        self.ROOT=Path(root)
        self.rows={}
        self.write(self.ROOT/'PROTOCOL.json',dict(tasks=['a','b'],methods=[A.CANDIDATE],
            episodes_per_task_method=10,shard_tasks={'0':['a'],'1':['b'],'2':[]}))
        for name in ('MANIFEST.json','BASELINE_REUSE_AUDIT.json'):
            self.write(self.ROOT/name,{})
        for task in ('a','b'):
            for method in A.METHODS:
                for index in range(10):
                    value=row(task,method,index)
                    self.rows[task,method,index]=value
                    self.write(self.episode_path(task,method,index),value)
    @staticmethod
    def read(path):
        return json.loads(Path(path).read_text())
    @staticmethod
    def write(path,value):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value,allow_nan=False))
    @staticmethod
    def sha(path):
        h=hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):
                h.update(block)
        return h.hexdigest()
    def episode_path(self,task,method,index):
        return self.ROOT/'records'/task/method/f'{index:04d}.json'
    def load_episode(self,task,method,index):
        return self.rows.get((task,method,index))


class AnalysisTests(unittest.TestCase):
    def test_missing_not_counted_as_failure_or_formal_macro(self):
        rows={m:[row('a',m,i) for i in range(10)] for m in A.METHODS}
        rows[A.CANDIDATE].pop()
        result=A.build_result(rows,['a'],10,'partial',[{'episode_id':9}],True)
        self.assertFalse(result['formal_result'])
        self.assertEqual(result['methods'][A.CANDIDATE]['successes'],9)
        self.assertEqual(result['methods'][A.CANDIDATE]['observed_pooled_sr'],1.)
        self.assertIsNone(result['methods'][A.CANDIDATE]['macro_sr'])
        self.assertEqual(result['comparisons'][0]['paired_episodes'],9)

    def test_pair_identity_mismatch_rejected(self):
        rows={m:[row('a',m,0)] for m in A.METHODS}
        rows['exchange1_cg'][0]['scene_seed']+=1
        with self.assertRaises(AssertionError):
            A.build_result(rows,['a'],1,'fixture',[],True)

    def test_final_is_idempotent_and_pinned_artifact_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            common=Common(directory)
            first=A.run(common,require_complete=True)
            self.assertTrue(first['formal_result'])
            complete=common.ROOT/'results/COMPLETE.json'
            digest=common.sha(complete)
            A.run(common,require_complete=True)
            self.assertEqual(digest,common.sha(complete))
            report=common.ROOT/'results/REPORT_ZH.md'
            report.write_text(report.read_text()+'changed')
            with self.assertRaises(AssertionError):
                A.run(common,require_complete=True)

    def test_incomplete_final_fails_without_complete_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            common=Common(directory)
            common.rows.pop(('b',A.CANDIDATE,9))
            with self.assertRaises(RuntimeError):
                A.run(common,require_complete=True)
            self.assertFalse((common.ROOT/'results/COMPLETE.json').exists())
            result=common.read(common.ROOT/'results/partial/RESULTS.json')
            self.assertEqual(result['completed_new_rollouts'],19)
            self.assertFalse(result['formal_result'])

    def test_complete_shard_remains_explicitly_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            common=Common(directory)
            for index in range(10):
                common.rows.pop(('b',A.CANDIDATE,index))
            A.run(common,shard=0)
            result=common.read(common.ROOT/'jobs/0/analysis/RESULTS.json')
            self.assertTrue(result['complete'])
            self.assertFalse(result['formal_result'])
            self.assertFalse((common.ROOT/'jobs/0/analysis/COMPLETE.json').exists())
            self.assertFalse((common.ROOT/'results/COMPLETE.json').exists())


if __name__=='__main__':
    unittest.main()
