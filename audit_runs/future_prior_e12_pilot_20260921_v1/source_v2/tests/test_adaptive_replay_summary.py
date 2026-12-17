import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/libero'))
from collect_adaptive_replay import collect_state,save_state
from finalize_adaptive_replay import finalize
from verify_adaptive_replay import verify


class Field:
    def __init__(self):self.network_calls=1
    def __call__(self,sigma,x):
        self.network_calls+=1;sigma=np.asarray(sigma,dtype=np.float32)
        return np.broadcast_to(sigma.reshape((-1,)+(1,)*(np.asarray(x).ndim-1)),np.asarray(x).shape).copy()


def shifted_schedule():
    u=np.linspace(1,0,11);return 5*u/(1+4*u)


def test_full_72_state_finalize_contract(tmp_path):
    raw=tmp_path/'raw';sigmas=shifted_schedule();noise=np.zeros((2,7),dtype=np.float32);first=np.ones_like(noise)
    for index in range(72):
        result=collect_state(Field(),noise,sigmas,first)
        metadata={'state_id':f's{index:03d}','suite':f'suite{index%4}','task_id':index%12,
                  'episode_id':index//2,'task_description':f'task{index%12}'}
        save_state(result,raw/'states'/metadata['state_id'],metadata)
    phase1=tmp_path/'phase1.csv'
    phase1.write_text('population,far_resolved\nall_requested_candidates,0.01\nunclipped_candidates_only,0.008\n')
    output=tmp_path/'adaptive_replay';result=finalize(raw,output,phase1)
    assert result['states']==72 and result['controller_steps']>0
    required={'README.md','adaptive_states.csv','adaptive_steps.csv','adaptive_summary.csv',
              'adaptive_by_task.csv','adaptive_by_suite.csv','adaptive_by_sigma.csv',
              'endpoint_errors.csv','reference_convergence.csv','phase1_comparison.csv'}
    assert required<={path.name for path in output.iterdir()}
    assert len(list((output/'plots').glob('*.png')))==6
    text=(output/'README.md').read_text()
    assert 'does not execute actions in an environment' in text
    assert 'not a wall-clock speedup claim' in text
    (raw/'RAW_COMPLETE.json').write_text(json.dumps({'states':72,'no_environment':True,'no_training':True}))
    (raw/'INPUTS_VERIFIED.json').write_text(json.dumps({'states':72,'observations_verified':72,'noise_verified':72}))
    verified=verify(raw,output)
    assert verified['verified'] and (output/'VERIFICATION.json').is_file()
