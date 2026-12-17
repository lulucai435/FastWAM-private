"""Separate CPU preprocessing process; known development inputs reused exactly."""
import os
import numpy as np
import torch
from hydra import compose,initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from fastwam.datasets.lerobot.lerobot.lerobot_dataset import MultiLeRobotDataset
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
from fastwam.utils import misc
from experiment import ROOT,BASE,DATA,read,dump,sha,seal,checked

GROUP=os.environ['AUDIT_GROUP']
COHORT=[e for e in read(ROOT/'COHORT.json')['episodes'] if (e['split']=='test')==(GROUP=='test')]
EPISODES=tuple(sorted(e['episode_index'] for e in COHORT))


class SelectedMultiLeRobotDataset(MultiLeRobotDataset):
    def __init__(self,*args,episodes=None,**kw):
        assert episodes is not None and len(episodes)==1
        super().__init__(*args,episodes={n:list(EPISODES) for n in episodes},**kw)


class SelectedBaseLerobotDataset(BaseLerobotDataset):
    multi_dataset_cls=SelectedMultiLeRobotDataset


class SelectedRobotVideoDataset(RobotVideoDataset):
    base_dataset_cls=SelectedBaseLerobotDataset


def main():
    out=ROOT/'jobs'/os.environ['INDICATOR_LANE']/GROUP/'inputs'
    if checked(out):print('INPUTS_ALREADY_COMPLETE',GROUP,flush=True);return
    out.mkdir(parents=True,exist_ok=True);misc.register_work_dir(out)
    reused={(s['episode_index'],s['frame_index']):s for s in read(ROOT/'REUSED_INPUTS.json')}
    with initialize_config_dir(config_dir=str(BASE/'source/configs'),version_base='1.3'):
        cfg=compose(config_name='sim_robotwin',overrides=['task=robotwin_uncond_3cam_384_release_1e-4'])
    dc=OmegaConf.create(OmegaConf.to_container(cfg.data.train,resolve=True))
    dc._target_='decode_data.SelectedRobotVideoDataset';dc.dataset_dirs=[str(DATA)]
    dc.pretrained_norm_stats=read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']['stats']
    dc.val_set_proportion=0.;dc.is_training_set=False
    dataset=instantiate(dc,use_text_embed_cache=False)
    records=[];gates=[]
    for ep in COHORT:
        eid=ep['episode_index'];start=int(dataset.lerobot_dataset.episode_data_index['from'][EPISODES.index(eid)])
        if 'anchor' in ep:
            anchor=ep['anchor'];sample=dataset._get(start+anchor['frame_index'])
            with np.load(anchor['file']) as old:
                di=float(np.max(np.abs(sample['video'][:,0].numpy()-old['input_image'][0])))
                dp=float(np.max(np.abs(sample['proprio'][0].numpy()-old['proprio'][0])))
                assert di<=1e-6 and dp<=1e-6 and sample['prompt']==str(old['prompt'].item()),eid
            gates.append(dict(episode=eid,image_max_abs=di,proprio_max_abs=dp))
        prompt=None
        for index,frame in enumerate(ep['frames']):
            sid=len(records);key=(eid,frame)
            if key in reused:
                row=dict(reused[key]);assert sha(row['file'])==row['observation_sha256']
            else:
                sample=dataset._get(start+frame)
                image=sample['video'][:,0].numpy().astype(np.float32)[None]
                proprio=sample['proprio'][0].numpy().astype(np.float32)[None]
                assert image.shape==(1,3,384,320) and proprio.shape==(1,14)
                if prompt is None:prompt=sample['prompt']
                seed=20261021+eid*1000+frame
                noise=torch.randn((1,32,14),generator=torch.Generator().manual_seed(seed)).numpy()
                path=out/f'state_{sid:05d}.npz'
                np.savez_compressed(path,input_image=image,proprio=proprio,initial_noise=noise,prompt=np.asarray(prompt))
                row=dict(file=str(path),observation_sha256=sha(path),initial_noise_seed=seed)
            row.update(id=sid,episode_index=eid,task_index=ep['task_index'],frame_index=frame,
                sequence_index=index,split=ep['split'])
            records.append(row)
        print('DATA_EPISODE',GROUP,ep['split'],eid,len(ep['frames']),flush=True)
    assert len(records)==read(ROOT/'COHORT.json')['groups'][GROUP]
    dump(out/'INPUTS.json',records);dump(out/'GATES.json',gates)
    seal(out,['INPUTS.json','GATES.json'],states=len(records),episodes=len(COHORT))
    print('INPUTS_COMPLETE',GROUP,len(records),flush=True)


if __name__=='__main__':main()
