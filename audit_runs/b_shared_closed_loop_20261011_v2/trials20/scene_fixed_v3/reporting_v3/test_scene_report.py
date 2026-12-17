"""SCO CPU validation only: synthetic fixtures are never rollout/SR results."""
import json
import tempfile
import unittest
from pathlib import Path

from run_report import AFFECTED, METHODS, audit_records, audit_smoke, sha

REVISION='a'*64
REPLAY='b'*64

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value)+'\n')

class SceneReportTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def episode(self,stage='standard',method='Full',task='adjust_bottle',condition='demo_clean'):
        path=self.root/'runs'/stage/'robotwin'/method/task/condition/'0000.json'
        plan={'method':method,'layer_calls':[10]*30,'inference_ms':3.,'action_dit_ms':2.,'selector_ms':0.,
              'selector_prepare_calls':int(method!='Full'),'mask_hash':'full' if method=='Full' else 'c'*64}
        row={'method':method,'benchmark':'robotwin','task_id':task,'task_name':task,'condition':condition,
             'episode_id':0,'success':False,'num_replans':1,'episode_steps':24,'runtime':[plan],
             'scene_fix_sha':REVISION,'initial_state_or_scene_seed':42,'instruction':'test fixture'}
        write(path,row);write(path.with_suffix('.plans.jsonl'),plan)
        canonical={'episode_id':0,'scene_seed':42,'instruction':'test fixture',
                   'setup_rng':{'python':[1,2,3],'numpy':[1,2,3,4,5],'torch':[1]},'episode_info':{},
                   'observation_hashes':{k:'d'*64 for k in ('head_camera','left_camera','right_camera','joint_state')},
                   'actors':[{'name':'fixture','p':[0,0,0],'q':[1,0,0,0]}]}
        write(self.root/'pairs'/stage/'robotwin'/task/condition/'0000.json',canonical)
        return path,row

    def test_accepts_new_and_immutable_adopted_rows(self):
        p,row=self.episode();row.pop('scene_fix_sha');write(p,row)
        adopted={str(p):sha(p)}
        self.episode(method='B_shared_50')
        self.assertEqual(audit_records(self.root,REVISION,adopted,REPLAY),
                         {'Full':1,'B_shared_50':1,'B_shared_25':0})

    def test_changed_adopted_row_rejected(self):
        p,row=self.episode();adopted={str(p):sha(p)}
        row['success']=True;write(p,row)
        with self.assertRaisesRegex(AssertionError,'Adopted row changed'):
            audit_records(self.root,REVISION,adopted,REPLAY)

    def test_missing_adopted_row_rejected(self):
        p,_=self.episode();adopted={str(p):sha(p)};p.unlink()
        with self.assertRaisesRegex(AssertionError,'Missing adopted records'):
            audit_records(self.root,REVISION,adopted,REPLAY)

    def test_historical_affected_scene_rejected_even_if_adopted(self):
        p,row=self.episode(task='dump_bin_bigbin',condition='demo_randomized')
        row.pop('scene_fix_sha');write(p,row)
        with self.assertRaisesRegex(AssertionError,'Historical affected scene'):
            audit_records(self.root,REVISION,{str(p):sha(p)},REPLAY)

    def test_unversioned_new_row_rejected(self):
        p,row=self.episode();row.pop('scene_fix_sha');write(p,row)
        with self.assertRaisesRegex(AssertionError,'Missing scene-fix provenance'):
            audit_records(self.root,REVISION,{},REPLAY)

    def test_trace_conflict_rejected(self):
        p,row=self.episode();trace=p.with_suffix('.plans.jsonl')
        trace.write_text(trace.read_text()*2)
        with self.assertRaisesRegex(AssertionError,'Trace mismatch'):
            audit_records(self.root,REVISION,{},REPLAY)

    def test_bad_replay_revision_rejected(self):
        p,row=self.episode();row['replay_patch_sha']='wrong';write(p,row)
        with self.assertRaises(AssertionError):audit_records(self.root,REVISION,{},REPLAY)

    def test_missing_canonical_rejected(self):
        self.episode()
        (self.root/'pairs/standard/robotwin/adjust_bottle/demo_clean/0000.json').unlink()
        with self.assertRaises(AssertionError):audit_records(self.root,REVISION,{},REPLAY)

    def smoke(self):
        files=[]
        for method in METHODS:
            for task in sorted(AFFECTED):
                files.append(self.episode('fix_smoke',method,task,'demo_randomized'))
        write(self.root/'SCENE_SMOKE_PASSED.json',{'passed':True,'manifest_sha256':REVISION,'real_episodes':6})
        return files

    def test_six_real_record_structure_required(self):
        files=self.smoke();audit_smoke(self.root,REVISION)
        files[0][0].unlink()
        with self.assertRaisesRegex(AssertionError,'Missing real scene smoke'):
            audit_smoke(self.root,REVISION)

    def test_empty_runtime_cannot_pass_smoke(self):
        files=self.smoke();p,row=files[0];row['runtime']=[];row['num_replans']=0
        write(p,row);p.with_suffix('.plans.jsonl').write_text('')
        with self.assertRaises(AssertionError):audit_smoke(self.root,REVISION)

    def test_inactive_selector_cannot_pass_smoke(self):
        files=self.smoke();p,row=next((p,r) for p,r in files if r['method']=='B_shared_50')
        row['runtime'][0]['selector_prepare_calls']=0
        write(p,row);write(p.with_suffix('.plans.jsonl'),row['runtime'][0])
        with self.assertRaises(AssertionError):audit_smoke(self.root,REVISION)

if __name__=='__main__':unittest.main()
