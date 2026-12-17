"""Synthetic end-to-end negative-result reporting; never creates real GPU evidence."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import protocol as p
import analyze


class ReportTests(unittest.TestCase):
    def test_complete_negative_result_and_corrupted_action_rejected(self):
        original=p.ROOT
        with tempfile.TemporaryDirectory() as temp, patch.object(p,'ROOT',Path(temp)):
            root=Path(temp)
            for name in ['INPUTS.json','skip_schedule.json','source_manifest.json']:
                (root/name).write_bytes((original/name).read_bytes())
            p.dump(root/'experiment_manifest.json',{'files':{}})
            attempt=root/'synthetic'; attempt.mkdir()
            for split in ['calibration','validation']:
                for s in p.states(split):
                    d=attempt/'features'/split/f"state_{s['id']:03d}";d.mkdir(parents=True)
                    matrices={k:np.ones((30,10,10),np.float32) for k in ['cosine','relative_l1',
                        'relative_rmse','absolute_l1','absolute_rmse','norm_ratio']}
                    matrices.update(low_norm=np.zeros((30,10),bool))
                    np.savez(d/'similarities.npz',**matrices)
                    np.save(d/'action.npy',np.zeros((32,14),np.float32))
                    p.seal(d,['similarities.npz','action.npy'],state_id=s['id'],split=split,
                        input_sha256=s['observation_sha256'])
            p.build_schedules(attempt)
            errors=[]
            for family in ['fixed','global','task','single']:
                for f in p.FRACTIONS:
                    magnitude=.02 if family=='fixed' else .04
                    for s in p.states('validation'):
                        d=attempt/'errors'/'validation'/f'{family}_{f}'/f"state_{s['id']:03d}"
                        d.mkdir(parents=True)
                        np.save(d/'action.npy',np.full((32,14),magnitude,np.float32))
                        row=dict(state_id=s['id'],task_index=s['task_index'],phase=s['rollout_phase'],
                            method=family,fraction=f,finite=True,rmse=magnitude,max_abs=magnitude,
                            mean_abs=magnitude,per_dimension_rmse=[magnitude]*14,
                            per_dimension_mean_abs=[magnitude]*14,per_dimension_max_abs=[magnitude]*14)
                        p.dump(d/'error.json',row);errors.append(row)
                        files=['action.npy','error.json']
                        if family in ['fixed','global']:
                            p.csv_write(d/'layer_deviations.csv',[dict(state_id=s['id'],step=t,layer=l,
                                output_rmse=magnitude) for t in range(10) for l in range(30)])
                            files.append('layer_deviations.csv')
                        p.seal(d,files)
            err=attempt/'errors'/'validation'
            p.dump(err/'errors.json',errors);p.seal(err,['errors.json'])
            for mode,family,f,latency in [('eager','full',0,300),('compile_graph','full',0,100),
                ('compile_graph','fixed',25,85),('compile_graph','global',25,84),
                ('compile_graph','fixed',50,75),('compile_graph','global',50,74)]:
                name=f'{mode}_{family}'+(f'_{f}' if f else '')
                d=attempt/'benchmarks'/'validation'/name;d.mkdir(parents=True)
                magnitude=0 if family=='full' else .02 if family=='fixed' else .04
                outputs={str(s['id']):np.full((32,14),magnitude,np.float32) for s in p.states('validation')}
                np.savez(d/'actions.npz',**outputs)
                checks=[dict(state_id=s['id'],check='paired_full_eager',finite=True,
                    rmse=magnitude,mean_abs=magnitude,max_abs=magnitude) for s in p.states('validation')]
                if mode=='compile_graph':
                    checks += [dict(state_id=s['id'],check='same_schedule_eager',finite=True,
                        rmse=0,mean_abs=0,max_abs=0) for s in p.states('validation')]
                    checks += [dict(state_id=3,check=k,finite=True,rmse=0,max_abs=0)
                               for k in ['fresh_noise','fresh_observation']]
                p.dump(d/'numerical_checks.json',checks)
                p.dump(d/'runtime_config.json',dict(status='complete',split='validation',mode=mode,
                    method=name,schedule_method=family,fraction=f,gpu_inventory='SYNTHETIC-NOT-A-GPU',
                    dynamo_before_timing={},dynamo_after_timing={},graph_breaks={},setup_warmup_seconds=0,
                    capture_setup_seconds=0,steady_peak_allocated_bytes=0,steady_peak_reserved_bytes=0))
                p.csv_write(d/'latency_results.csv',[dict(method=name,split='validation',state_id=s['id'],
                    repeat=k,wall_ms=latency) for s in p.states('validation') for k in range(5)])
                p.csv_write(d/'action_latency_results.csv',[dict(method=name,split='validation',state_id=s['id'],
                    repeat=k,action_dit_ms=latency/2) for s in p.states('validation') for k in range(2)])
                p.seal(d,['actions.npz','numerical_checks.json','runtime_config.json',
                          'latency_results.csv','action_latency_results.csv'])
            analyze.select(attempt)
            selection=attempt/'selection'/'candidate.json'
            before=p.sha(selection)
            self.assertIsNone(p.read(selection)['candidate'])
            analyze.report(attempt)
            result=p.read(attempt/'VERIFICATION.json')
            self.assertFalse(result['test_opened'])
            self.assertEqual(result['wall_samples'],1080)
            self.assertEqual(result['coarse_samples'],432)
            self.assertEqual(len(p.read(attempt/'feature_index.json')),72)
            self.assertEqual(p.sha(selection),before)
            self.assertIn('NO-GO',(attempt/'REPORT.md').read_text())
            self.assertEqual(len(list((attempt/'plots').glob('*.png'))),6)
            # Even a correctly resealed action file must match the recorded errors.
            d=attempt/'benchmarks'/'validation'/'compile_graph_global_25'
            values={str(s['id']):np.full((32,14),.5,np.float32) for s in p.states('validation')}
            np.savez(d/'actions.npz',**values)
            receipt=p.read(d/'COMPLETE.json');receipt['files']['actions.npz']=p.sha(d/'actions.npz')
            p.dump(d/'COMPLETE.json',receipt)
            with self.assertRaises(AssertionError): analyze.measured(d,'validation')


if __name__=='__main__': unittest.main()
