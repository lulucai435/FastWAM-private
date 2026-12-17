"""Exercise seven-way resume, mask accounting, threshold crossings and reference lengths without GPU."""
import tempfile
from pathlib import Path
import common as c
import dispatch as d
from intervention import reference
from test_windows import test
def main():
    test()
    for f in c.ROOT.glob('*.py'): compile(f.read_text(),str(f),'exec')
    for t in c.START:
        config=c.read(c.ROOT/f'{t}.json')
        assert config['task_name']==t and config['task_config']=='demo_clean'
        for k in ['sim_cfg_path','ckpt_setting','dataset_stats_path']:assert Path(config[k]).exists()
        src=(c.SOURCE/'robotwin_root/envs'/f'{t}.py').read_text()
        compile(src,t,'exec')
    with tempfile.TemporaryDirectory() as tmp:
        c.ROOT=Path(tmp)
        d.QUEUE=c.ROOT/'queue'
        (c.ROOT/'CODE.sha256').write_text('test')
        from scene_admission import record_event,next_candidate
        for j,t in enumerate(c.START):
            i=c.PILOT
            seed=c.START[t]+1000*i
            record_event(c.ROOT,t,i,seed,'expert_rejected')
            assert next_candidate(c.ROOT,t,i,c.START[t],500)==seed+1
            assert not d.verify(t,i)
            f=c.pair_path(t,i)
            c.write(f,dict(task=t))
            for a,b in c.BUDGET.items():
                ref=None
                high=list(range(1,6)) if j%2==0 else []
                if a=='random300':
                    ref=reference(t,i,c.sha(f))
                    assert len(ref['indices'])==len(high)
                    high=ref['indices']
                plans=[]
                for m in range(7 if not ref else 4):
                    k=b if m in high else 68
                    plans.append(dict(planning_index=m,decision=dict(arm=a,plan_index=m,budget=k,eligible=m in high),
                       mask_sha256=c.bank(t,a)[k]['mask_sha256'],budget=k,layer_calls=k,input_sha256='i',action_sha256='a'))
                ep=dict(task=t,arm=a,episode_id=i,pair_sha256=c.sha(f),success=True,random_reference=ref,
                    plans=plans,replans=len(plans),source_manifest_sha256=c.source_manifest(),schedules_sha256=c.sha(c.BANK_FILE))
                c.write(c.receipt(a,t,i),ep)
            assert d.verify(t,i) and d.verify(t,i)
        assert all(d.ready(t) for t in c.START)
        print('70 synthetic receipts and resume checks passed')
if __name__=='__main__':main()
