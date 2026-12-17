"""Freeze all choices before fresh test collection; reuse only development inputs."""
import ast
from experiment import *

def evenly(frames,cap):
    if len(frames)<=cap:return list(frames)
    return [frames[round(i*(len(frames)-1)/(cap-1))] for i in range(cap)]

def main():
    assert not (ROOT/'MANIFEST.json').exists()
    old=read(DYNAMIC/'COHORT.json');old_inputs=read(DYNAMIC/'jobs/development/inputs/INPUTS.json')
    episodes=[];reuse=[]
    for ep in old['episodes']:
        if ep['split']=='test':continue
        e=dict(ep);e.pop('anchor',None)
        e['frames']=evenly(e['frames'],24 if e['split']=='train' else 12)
        episodes.append(e)
        reuse.extend(s for s in old_inputs if s['episode_index']==e['episode_index'] and s['frame_index'] in e['frames'])
    blocks={e['task_block']:e['task_index'] for e in episodes}
    requested={b*500+400:(b,t) for b,t in blocks.items()}
    assert set(requested).isdisjoint(e['episode_index'] for e in old['episodes'])
    with (DATA/'meta/episodes.jsonl').open() as f:
        for line in f:
            e=json.loads(line);eid=e['episode_index']
            if eid not in requested:continue
            block,task=requested[eid]
            episodes.append(dict(task_index=task,task_block=block,episode_index=eid,
                episode_length=e['length'],split='test',frames=evenly(list(range(0,e['length'],8)),12),
                parquet_path=str(DATA/f'data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet'),
                video_paths=[str(DATA/f'videos/chunk-{eid//1000:03d}/observation.images.{c}/episode_{eid:06d}.mp4')
                    for c in ('cam_high','cam_left_wrist','cam_right_wrist')]))
    assert len(episodes)==36
    episodes.sort(key=lambda e:(e['task_index'],e['episode_index']))
    cohort=dict(episodes=episodes,groups={g:sum(len(e['frames']) for e in episodes if (e['split']=='test')==(g=='test')) for g in ('development','test')})
    dump(ROOT/'COHORT.json',cohort);dump(ROOT/'REUSED_INPUTS.json',reuse)
    dump(ROOT/'PROTOCOL.json',dict(
        objective='Pilot: do control-relevant token subspaces predict cache error and mediate its action effects?',
        paper='https://arxiv.org/abs/2610.20767',vendor=read(ROOT/'vendor/PROVENANCE.json'),
        scope='12existing tasks; recorded demonstration states; NO closed-loop SR or deployment-speed claim',
        episode_offsets=dict(train=20,validation=240,test=400),
        frames=dict(train_cap=24,validation_cap=12,test_cap=12,selection='Evenly spaced among every8frames, independent of actions/outcomes'),
        budgets=list(BUDGETS),schedules=str(DYNAMIC/'SCHEDULES.json'),refit_acs=False,
        prefix_sites=[[0,l] for l in PREFIX_LAYERS],prefix_decision='After step0 all30 + step1 first3; no later activations in router inputs',
        patch_site=list(PATCH_SITE),patch_scope='Offline diagnostic only; single hidden-stream edit after layer; that layer cached residual is left unchanged',
        collection='Eager BF16 instrumented loop, exactly checked against uninstrumented eager masks; all4budgets share input/noise; no diagnostic timing used as latency',
        bridge='Report eager vs archived compiled action difference for reused development states; deployable compiled feature parity is a later gate',
        featurizers=dict(width=96,bsf_group_size=3,bsf_groups=32,bsf_active_groups=4,
            sae_group_size=1,sae_groups=96,sae_active_groups=12,pca_components=96,
            training_steps=1000,batch_size=512,lr=.001,seeds=[20261027],
            normalization='Per-token-position training mean, one training RMS scale; no validation/test fitted preprocessing',
            implementation='Pinned official VanillaBSF, BatchTopK, inference EMA threshold, AuxK; no Fisher objective',
            limitation='Pilot uses much smaller activation corpus than paper; failure is not a broad BSF rejection'),
        router=dict(inputs='Probe19 alone or plus mean/std of per-token PCA/SAE/BSF96codes at3prefix sites',
            labels='Log RMSE of first8 normalized actions vs same-runtime Full for25/50/75',
            ridge_alphas=[.1,1.,10.,100.],selection='Validation log-MSE only',
            allocation='Validation-calibrated Lagrange cost targeting165layer calls; report heldout actual cost and offline same-histogram random control',
            caveat='This remains an action-fidelity proxy, not success probability; target165 is not a per-episode cap'),
        control_probe='Per-feature train ridge to predict mean first8 Full actions; select4 BSF groups and12 SAE coordinates by validation R2; names such as grasp/recovery require later labels',
        intervention=dict(test_states_per_task=3,selection='Evenly spaced heldout frames, no error-based selection',
            arms=['noop','bsf_selected','sae_selected_energy_matched','pca12_energy_matched','random12_energy_matched_seed0','random12_energy_matched_seed1','random12_energy_matched_seed2','full_hidden'],
            budget=50,matching='Per-token L2 perturbation norm matched to BSF for SAE/PCA/random; actual norm errors recorded',
            interpretation='Single-site mediation of output fidelity only; Full output is not guaranteed a better policy'),
        limitations=['Observed task set; unseen episodes only','Demonstration states exclude policy-induced failures',
            'One seed and small pilot, no SR claim','All training/selection frozen before test collection','BSF means feature-coordinate blocks, not Transformer blocks']))
    # Identical input decoder and normalization; only its root/provenance module changes.
    s=(DYNAMIC/'decode_data.py').read_text().replace('from common import ROOT,BASE,DATA,read,dump,sha,seal,checked',
        'from experiment import ROOT,BASE,DATA,read,dump,sha,seal,checked')
    ast.parse(s);(ROOT/'decode_data.py').write_text(s)
    p=read(DYNAMIC/'jobs/development/plan.json')
    p.update(name='fastwam-control-feature-pilot-20261027-v1',
        command=f'timeout --signal=TERM --kill-after=60s 28800 bash {ROOT}/worker.sh',
        max_running_seconds=28800,authorization='可以试试（BSF启发的控制特征与动态预算实验）',
        scope='12tasks train/validation/fresh heldout feature pilot; collect,fit,PCA/SAE/BSF comparisons and matched offline interventions')
    dump(ROOT/'jobs/pilot/plan.json',p)
    print('PREPARED',cohort['groups'], 'states;12tasks,36episodes',flush=True)

if __name__=='__main__':main()
