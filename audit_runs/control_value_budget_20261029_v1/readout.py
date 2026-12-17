"""Frozen prefix feature extraction and episode-out-of-fold semantic readouts.

Future Full actions supply TRAIN labels only. Test feature transforms use only
prefix hidden/probe/proprio and models frozen before test data access.
"""
import argparse
import os
import numpy as np
from trial import ROOT, PILOT, read, dump, sha, seal, checked, records, save_npz
from analyze import ridge_fit, predict

KINDS=('pca','sae','bsf')
SITES=('prefix_l2','prefix_l14','prefix_l29')
SEGMENTS=((0,4),(4,8),(8,16),(16,32))
LABELS=('current_left_gripper','current_right_gripper','full_left_gripper_range8',
        'full_right_gripper_range8','full_joint_motion_rms8')


def pool_codes(z):
    assert z.ndim==3 and z.shape[1:]==(32,96)
    return np.concatenate([z.mean(1),z.std(1)],axis=1)


def token_projection():
    # Same 192 output dimensions as pooled mean/std, without fitting on any data.
    rng=np.random.default_rng(20261029)
    q,_=np.linalg.qr(rng.standard_normal((384,192)))
    return q


def segment_codes(z, projection):
    raw=np.concatenate([z[:,a:b].mean(1) for a,b in SEGMENTS],axis=1)
    return raw@projection


def semantic_labels(actions, proprio):
    full=np.asarray(actions,float)[:,0,:8]
    joints=[i for i in range(14) if i not in (6,13)]
    return np.column_stack([proprio[:,6],proprio[:,13],np.ptp(full[:,:,6],axis=1),
        np.ptp(full[:,:,13],axis=1),np.sqrt(np.mean(np.diff(full[:,:,joints],axis=1)**2,axis=(1,2)))])


def episode_folds(rows, train_indices):
    for episode in sorted({rows[i]['episode_index'] for i in train_indices}):
        hold=np.array([i for i in train_indices if rows[i]['episode_index']==episode])
        fit=np.array([i for i in train_indices if rows[i]['episode_index']!=episode])
        assert len(fit) and len(hold)
        assert not {rows[i]['episode_index'] for i in fit}&{rows[i]['episode_index'] for i in hold}
        yield fit,hold


def source_arrays(group):
    # Imported lazily: these are frozen pilot helpers with their own experiment.py.
    from representations import load_arrays
    rows,arrays=load_arrays(group)
    assert rows==records(group)
    prop=[]
    for row in rows:
        assert sha(row['file'])==row['observation_sha256']
        with np.load(row['file']) as z:prop.append(z['proprio'].reshape(14))
    return rows,arrays,np.stack(prop).astype(float)


def encode_prefix(arrays, device):
    """Only prefix hidden is read; action labels cannot affect these features."""
    import torch
    from representations import load_rep
    result={}
    for site_index,site in enumerate(SITES):
        hidden=torch.as_tensor(arrays['prefix'][:,site_index],dtype=torch.float32,device=device)
        for kind in KINDS:
            rep=load_rep(site,kind,device)
            # Small chunks limit transient GPU storage on shared worker specs.
            codes=[]
            for start in range(0,len(hidden),32):codes.append(rep.codes(hidden[start:start+32]).cpu().numpy())
            result[kind,site]=np.concatenate(codes).astype(float)
        del hidden
        print('PREFIX_ENCODED',site,flush=True)
    return result


def base_features(probe,prop,codes,projection):
    out={'feature_probe19':probe.astype(float),'feature_proprio':prop.astype(float),
         'feature_probe_proprio':np.c_[probe,prop]}
    for kind in KINDS:
        pooled=[pool_codes(codes[kind,site]) for site in SITES]
        segmented=[segment_codes(codes[kind,site],projection) for site in SITES]
        out['feature_'+kind+'_pooled']=np.concatenate([probe,*pooled],axis=1)
        out['feature_'+kind+'_segmented']=np.concatenate([probe,*segmented],axis=1)
    return out


def semantic_features(probe,predictions,scales):
    out={}
    for kind in KINDS:
        ys=[predictions[kind,site] for site in SITES]
        # Predictive labels are normalized robot states / planned motion, not contact semantics.
        semantic=np.concatenate(ys,axis=1)
        diffs=[]
        for first,last in ((0,1),(1,2),(0,2)):
            # Only predicted FUTURE control variables in disagreement; current qpos is a control.
            d=(ys[last][:,2:]-ys[first][:,2:])/scales[None,2:]
            diffs.extend([d,d*d])
        disagreement=np.concatenate(diffs,axis=1)
        out['feature_'+kind+'_semantic']=np.c_[probe,semantic]
        out['feature_'+kind+'_disagreement']=np.c_[probe,disagreement]
        out['feature_'+kind+'_semantic_disagreement']=np.c_[probe,semantic,disagreement]
    return out


def main(group,device):
    out=ROOT/'features/readout'/group
    if checked(out):return
    transform_dir=ROOT/'features/readout/transform'
    if group=='test':
        assert checked(ROOT/'fit/readout'),'Freeze budget selector before accessing test features'
        assert checked(transform_dir),'Freeze all semantic readouts before test'
        transform=read(transform_dir/'TRANSFORM.json')
    rows,arrays,prop=source_arrays(group)
    codes=encode_prefix(arrays,device)
    projection=token_projection() if group=='development' else np.asarray(transform['projection_matrix'])
    features=base_features(arrays['probe19'],prop,codes,projection)
    predictions={}
    if group=='development':
        tr=np.array([i for i,r in enumerate(rows) if r['split']=='train'])
        va=np.array([i for i,r in enumerate(rows) if r['split']=='validation'])
        y=semantic_labels(arrays['actions'],prop)
        scales=np.maximum(y[tr].std(0),1e-8); models={}; metrics={}
        folds=list(episode_folds(rows,tr));folds_record=[]
        for fit,hold in folds:
            folds_record.append(dict(fit_ids=fit.tolist(),hold_ids=hold.tolist()))
        for kind in KINDS:
            for site in SITES:
                x=pool_codes(codes[kind,site]); pred=np.empty_like(y)
                full=ridge_fit(x[tr],y[tr],10.)
                pred[va]=predict(full,x[va])
                for fit,hold in folds:pred[hold]=predict(ridge_fit(x[fit],y[fit],10.),x[hold])
                predictions[kind,site]=pred;models[kind+'__'+site]=full
                score={}
                for split,ix in [('train_oof',tr),('validation',va)]:
                    den=np.sum((y[ix]-y[ix].mean(0))**2,axis=0)
                    num=np.sum((y[ix]-pred[ix])**2,axis=0)
                    score[split+'_r2']=[float(1-n/d) if d>1e-10 else None for n,d in zip(num,den)]
                metrics[kind+'__'+site]=score
            print('SEMANTIC_OOF_COMPLETE',kind,flush=True)
        transform=dict(models=models,scales=scales.tolist(),labels=list(LABELS),folds=folds_record,
            semantic_metrics=metrics,projection_matrix=projection.tolist(),
            ridge_alpha=10.,test_accessed=False,
            projection='Fixed seed20261029 orthonormal 384x192; four token segment means, no learned projection',
            caveat='Featurizers trained on all original train episodes; supervised semantic readouts OOF by episode. No validation/test labels train readouts.')
    else:
        scales=np.array(transform['scales'])
        for kind in KINDS:
            for site in SITES:
                predictions[kind,site]=predict(transform['models'][kind+'__'+site],pool_codes(codes[kind,site]))
    features.update(semantic_features(arrays['probe19'],predictions,scales))
    assert all(v.ndim==2 and np.isfinite(v).all() for v in features.values())
    # Store immutable group receipt after all transformations are complete.
    save_npz(out/'arrays.npz',actions=arrays['actions'],**features)
    dump(out/'ROWS.json',rows)
    dump(out/'FEATURES.json',dict(group=group,dimensions={k:v.shape[1] for k,v in features.items()},
        prefix='First denoise step layers3/15/30; probe uses first2steps first3layers',
        labels='Full future actions used to train semantic readouts only; no future values in online features',
        reused_exploratory_episode_offset400=True,source_manifest_sha256=sha(PILOT/'MANIFEST.json')))
    if group=='development':
        if checked(transform_dir):
            assert read(transform_dir/'TRANSFORM.json')==transform,'Resumed transform differs from frozen version'
        else:
            dump(transform_dir/'TRANSFORM.json',transform)
            seal(transform_dir,['TRANSFORM.json'])
    seal(out,['arrays.npz','ROWS.json','FEATURES.json'],states=len(rows),
         transform_receipt_sha256=sha(transform_dir/'COMPLETE.json'),
         state_receipts={str(PILOT/'collected'/group/f'{r["id"]:05d}'/'COMPLETE.json'):
                         sha(PILOT/'collected'/group/f'{r["id"]:05d}'/'COMPLETE.json') for r in rows})
    print('READOUT_FEATURES_COMPLETE',group,len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['development','test']);p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    args=p.parse_args();main(args.group,args.device)
