"""Read-only Action-DiT Q/K/V observer for the frozen current-video eager path."""
from __future__ import annotations
from contextlib import contextmanager
import importlib
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

VIDEO_THRESHOLD=1e-6
NORM_THRESHOLD=1e-8
ACTION_FIELDS=("self", "near", "earlier", "later", "mean_index_distance", "action_entropy")
FIELDS=("video_mass", "action_mass", "video_mean_visible", "action_mean_visible", "joint_entropy",
        *ACTION_FIELDS, "video_entropy", "video_peak", "camera0_mass", "camera1_mass",
        "camera0_fraction", "camera1_fraction", "camera0_x", "camera0_y", "camera0_dispersion",
        "camera1_x", "camera1_y", "camera1_dispersion", "y_video_norm", "y_action_norm",
        "y_combined_norm", "y_video_norm_share", "y_source_cosine", "y_cancellation_ratio",
        "c_video_norm", "c_action_norm", "c_combined_norm", "projected_video_norm_share",
        "source_cosine", "cancellation_ratio")
MATRIX_FIELDS=("incoming_top1_mass", "incoming_column_entropy", "action_valid_rows",
               "video_query_js", "video_valid_rows")
VALID_FIELDS=("video", "action", "camera0", "camera1", "y_share", "y_cosine", "c_share", "c_cosine")


def entropy(p, base):
    return -(p*torch.where(p>0,p.log(),torch.zeros_like(p))).sum(-1)/base


def norm_features(video, action):
    nv=torch.linalg.vector_norm(video,dim=-1)
    na=torch.linalg.vector_norm(action,dim=-1)
    combined=torch.linalg.vector_norm(video+action,dim=-1)
    denom=nv+na
    valid_share=denom>NORM_THRESHOLD
    valid_cos=(nv>NORM_THRESHOLD)&(na>NORM_THRESHOLD)
    share=torch.where(valid_share,nv/denom.clamp_min(torch.finfo(denom.dtype).tiny),torch.nan)
    cos=torch.where(valid_cos,(video*action).sum(-1)/(nv*na).clamp_min(torch.finfo(nv.dtype).tiny),torch.nan)
    cancel=torch.where(valid_share,combined/denom.clamp_min(torch.finfo(denom.dtype).tiny),torch.nan)
    return (nv,na,combined,share,cos,cancel),valid_share,valid_cos


def bf16_bits(x):
    """Preserve actual BF16 storage as uint16 alongside exact FP32 value copies."""
    assert x.dtype==torch.bfloat16
    return x.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16).copy()


def explicit_diagnostic(q,k,v,num_heads,mask,o_weight,o_bias,grid):
    """Return P, per-query fields, matrix fields, valid masks/counts and four gates.

    Explicit probability is FP32. Weighted-V / projection decompositions are
    FP64, preserving small numerical differences from BF16 SDPA for inspection.
    """
    b,n,d_all=q.shape; nv=grid['height']*grid['width']; d=d_all//num_heads
    assert b==1 and n==32 and d==128 and num_heads==24
    assert k.shape==v.shape==(1,nv+n,d_all) and mask.shape==(n,nv+n) and mask.dtype==torch.bool
    assert nv==98 and grid['height']==7 and grid['width']==14 and grid['cameras']==2
    assert o_weight.shape==(1024,d_all) and o_bias.shape==(1024,)
    qh=q.reshape(1,n,num_heads,d).transpose(1,2).float()[0]
    kh=k.reshape(1,nv+n,num_heads,d).transpose(1,2).float()[0]
    vh=v.reshape(1,nv+n,num_heads,d).transpose(1,2).to(torch.float64)[0]
    score=(qh@kh.transpose(-1,-2))*(1/math.sqrt(d))
    p=score.masked_fill(~mask[None],-torch.inf).softmax(-1)
    if not torch.isfinite(p).all():raise ValueError('Invalid explicit attention')
    pv,pa=p[...,:nv],p[...,nv:]
    mv,ma=pv.sum(-1),pa.sum(-1)
    camids=torch.as_tensor(grid['camera'],device=q.device)
    cam_masses=torch.stack([pv[...,camids==i].sum(-1) for i in range(2)],-1)
    visible=torch.stack([mask[:,:nv].sum(-1),mask[:,nv:].sum(-1)],-1).to(torch.int16)
    gates={
      'probability_max':float((p.sum(-1)-1).abs().max().item()),
      'masked_max':float(p[:,~mask].abs().max().item()) if (~mask).any() else 0.,
      'partition_max':float((mv+ma-1).abs().max().item()),
      'camera_max':float((cam_masses.sum(-1)-mv).abs().max().item()),
    }
    if max(gates.values())>2e-6:raise AssertionError(gates)
    # FP32 P is kept in the archive; FP64 describes sums and projections.
    pd=p.double();vd=vh
    yv=pd[...,:nv]@vd[:,:nv];ya=pd[...,nv:]@vd[:,nv:]
    yfull=pd@vd
    gates['y_decomposition_max']=float((yv+ya-yfull).abs().max().item())
    w=o_weight.detach().double().reshape(1024,num_heads,d).permute(1,2,0)
    cv=torch.einsum('hqd,hdo->hqo',yv,w)
    ca=torch.einsum('hqd,hdo->hqo',ya,w)
    full_projection=F.linear(yfull.transpose(0,1).reshape(n,d_all),o_weight.detach().double(),o_bias.detach().double())
    split_projection=(cv+ca).sum(0)+o_bias.detach().double()
    gates['projection_decomposition_max']=float((split_projection-full_projection).abs().max().item())
    if gates['y_decomposition_max']>1e-4 or gates['projection_decomposition_max']>1e-4:raise AssertionError(gates)
    source_v,valid_yshare,valid_ycos=norm_features(yv,ya)
    projected,valid_cshare,valid_ccos=norm_features(cv,ca)
    valid_video=mv>VIDEO_THRESHOLD; valid_action=ma>VIDEO_THRESHOLD
    conditional_v=torch.where(valid_video[...,None],pv/mv.clamp_min(torch.finfo(mv.dtype).tiny)[...,None],torch.zeros_like(pv))
    conditional_a=torch.where(valid_action[...,None],pa/ma.clamp_min(torch.finfo(ma.dtype).tiny)[...,None],torch.zeros_like(pa))
    idx=torch.arange(n,device=q.device)
    distance=(idx[:,None]-idx[None,:]).abs()
    conditional_stats=[(conditional_a*sel[None]).sum(-1) for sel in
                       (distance==0,(distance>=1)&(distance<=2),idx[None,:]<idx[:,None],idx[None,:]>idx[:,None])]
    conditional_stats.append((conditional_a*distance[None]).sum(-1)/(n-1))
    action_entropy=entropy(conditional_a,visible[:,1].clamp_min(2).float().log()[None])
    action_entropy=torch.where(visible[:,1][None]==1,torch.zeros_like(action_entropy),action_entropy)
    conditional_stats.append(action_entropy)
    invalid=lambda x,valid:torch.where(valid,x,torch.nan)
    conditional_stats=[invalid(x,valid_action) for x in conditional_stats]
    video_entropy=invalid(entropy(conditional_v,math.log(nv)),valid_video)
    video_peak=invalid(conditional_v.max(-1).values,valid_video)
    grid_x=torch.as_tensor(grid['x'],device=q.device,dtype=p.dtype)
    grid_y=torch.as_tensor(grid['y'],device=q.device,dtype=p.dtype)
    camera_columns=[]; valid_cameras=[]
    for camera in range(2):
        sel=camids==camera; cm=cam_masses[...,camera]
        cvalid=cm>VIDEO_THRESHOLD;valid_cameras.append(cvalid)
        cp=torch.where(cvalid[...,None],pv[...,sel]/cm.clamp_min(torch.finfo(cm.dtype).tiny)[...,None],torch.zeros_like(pv[...,sel]))
        cx=(cp*grid_x[sel]).sum(-1);cy=(cp*grid_y[sel]).sum(-1)
        disp=(cp*((grid_x[sel]-cx[...,None])**2+(grid_y[sel]-cy[...,None])**2)).sum(-1)
        camera_columns.extend([cm,invalid(cm/mv.clamp_min(torch.finfo(mv.dtype).tiny),valid_video),
                               invalid(cx,cvalid),invalid(cy,cvalid),invalid(disp,cvalid)])
    qcounts=[]; column_stats=[]; diversity=[]
    for h in range(num_heads):
        av=valid_action[h];vv=valid_video[h]
        qcounts.append((int(av.sum()),int(vv.sum())))
        if av.any():
            col=conditional_a[h,av].double().mean(0)
            ctop,cidx=col.max(0)
            cent=entropy(col,math.log(n))
            column_stats.append((float(ctop),float(cent),float(cidx)))
        else:column_stats.append((float('nan'),float('nan'),float('nan')))
        if int(vv.sum())>=2:
            rows=conditional_v[h,vv].double();mean=rows.mean(0)
            js=entropy(mean,math.log(2))-entropy(rows,math.log(2)).mean()
            diversity.append(float(js.clamp_min(0).item()))
        else:diversity.append(float('nan'))
    matrix=torch.as_tensor([[a,b,c,diversity[h],qcounts[h][1]] for h,(a,b,c) in enumerate(column_stats)],dtype=torch.float32)
    matrix[:,2]=torch.where(torch.isfinite(matrix[:,2]),matrix[:,2],torch.nan)
    # Matrix field action_valid_rows is a count, not repeated query observation.
    matrix[:,2],matrix[:,3],matrix[:,4]=torch.as_tensor([a for a,b in qcounts],dtype=torch.float32),torch.as_tensor(diversity,dtype=torch.float32),torch.as_tensor([b for a,b in qcounts],dtype=torch.float32)
    incoming_index=torch.as_tensor([int(c) if math.isfinite(c) else -1 for a,b,c in column_stats],dtype=torch.int16)
    # Keep incoming entropy separate from the top1 index/counts.
    mean_v=torch.where(visible[:,0][None]>0,mv/visible[:,0].clamp_min(1)[None],torch.nan)
    mean_a=torch.where(visible[:,1][None]>0,ma/visible[:,1].clamp_min(1)[None],torch.nan)
    tensors=[mv,ma,mean_v,mean_a,
             entropy(p,math.log(nv+n)),*conditional_stats,video_entropy,video_peak,
             *camera_columns,*source_v,*projected]
    # Reorder camera columns to match FIELDS: masses/fractions then each local tuple.
    head=tensors[:13]; camera=tensors[13:23];tail=tensors[23:]
    camera=[camera[0],camera[5],camera[1],camera[6],camera[2],camera[3],camera[4],camera[7],camera[8],camera[9]]
    desc=torch.stack([*head,*camera,*tail],-1).float()
    assert desc.shape==(num_heads,n,len(FIELDS))
    valid=torch.stack([valid_video,valid_action,*valid_cameras,valid_yshare,valid_ycos,valid_cshare,valid_ccos],-1)
    assert valid.shape==(num_heads,n,len(VALID_FIELDS))
    return dict(p=p,query=desc,matrix=matrix,incoming_index=incoming_index,valid=valid,
                visible=visible.expand(num_heads,-1,-1),gates=gates,yfull=yfull,
                cam_masses=cam_masses,source_v=source_v,projected=projected)


@contextmanager
def observe(model,grid_config,validation_heads=None,validation_steps=(0,5,9)):
    """Scoped hook. Captures all P/statistics and selected original Q/K/V."""
    module=importlib.import_module(type(model.mot).__module__)
    original=module.flash_attention;denoise=model._denoise_action_with_video_cache;prepare=model.video_expert.prepare
    missing=object();old_d=model.__dict__.get('_denoise_action_with_video_cache',missing);old_p=model.video_expert.__dict__.get('prepare',missing)
    record=dict(p=[],query=[],matrix=[],incoming_index=[],valid=[],visible=[],steps=[],gates=[],samples=[],grid=None)
    active=dict(value=False,step=-1,layer=0)
    snap=validation_heads or {}
    def prepared(*a,**kw):
        r=prepare(*a,**kw);frames,height,width,nv=map(int,r[6:10])
        assert frames==1 and height==7 and width==14 and nv==98 and r[0].shape[1]==nv
        latent=kw['x'] if 'x' in kw else a[0]
        assert tuple(latent.shape[-2:])==(14,28) and tuple(model.video_expert.patch_size[1:])==(2,2)
        assert grid_config['cameras']==2 and grid_config['orientation']=='horizontal'
        yy,xx=np.meshgrid(np.arange(height),np.arange(width),indexing='ij')
        camera=(xx>=width//2).astype(np.int8)
        record['grid']=dict(height=height,width=width,cameras=2,camera=camera.ravel(),
                            x=((xx%(width//2))+.5)/(width//2),y=(yy+.5)/height)
        record['grid']['x']=record['grid']['x'].ravel();record['grid']['y']=record['grid']['y'].ravel()
        return r
    def attention(q,k,v,num_heads,ctx_mask=None,**kw):
        if not active['value']:return original(q=q,k=k,v=v,num_heads=num_heads,ctx_mask=ctx_mask,**kw)
        layer=active['layer'];active['layer']+=1
        assert not kw and num_heads==model.mot.num_heads
        block=model.mot.mixtures['action'].blocks[layer];o=block.self_attn.o
        assert not model.training and not block.training
        assert ctx_mask is not None
        d=explicit_diagnostic(q,k,v,num_heads,ctx_mask, o.weight,o.bias,record['grid'])
        original_out=original(q=q,k=k,v=v,num_heads=num_heads,ctx_mask=ctx_mask)
        dhead=num_heads and q.shape[-1]//num_heads
        sdpa_raw=original_out.reshape(1,32,num_heads,dhead)[0].transpose(0,1)
        sdpa=sdpa_raw.double()
        diff=d['yfull']-sdpa
        rel=float((torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(sdpa).clamp_min(1e-12)).item())
        if not math.isfinite(rel) or rel>0.05:raise AssertionError(f'explicit FP32 vs SDPA relative RMS {rel}')
        gates=dict(d['gates'],sdpa_relative_rms=rel,sdpa_max=float(diff.abs().max().item()))
        record['p'].append(d['p'].detach().cpu().numpy())
        for name in ('query','matrix','incoming_index','valid','visible'):
            record[name].append(d[name].detach().cpu().numpy())
        record['gates'].append(gates)
        if active['step'] in validation_steps:
            for h in snap.get(layer,()):
                sl=slice(h*dhead,(h+1)*dhead)
                record['samples'].append(dict(step=active['step'],layer=layer,head=h,q=q[0,:,sl].detach().float().cpu().numpy(),
                    k=k[0,:,sl].detach().float().cpu().numpy(),v=v[0,:,sl].detach().float().cpu().numpy(),
                    q_bf16_bits=bf16_bits(q[0,:,sl]),k_bf16_bits=bf16_bits(k[0,:,sl]),
                    v_bf16_bits=bf16_bits(v[0,:,sl]),
                    mask=ctx_mask.detach().cpu().numpy(),sdpa=sdpa[h].float().cpu().numpy(),
                    sdpa_bf16_bits=bf16_bits(sdpa_raw[h]),
                    o_weight=o.weight[:,sl].detach().float().cpu().numpy(),o_bias=o.bias.detach().float().cpu().numpy(),
                    o_weight_bf16_bits=bf16_bits(o.weight[:,sl]),o_bias_bf16_bits=bf16_bits(o.bias),
                    scale=1/math.sqrt(dhead),dtype=str(q.dtype),
                    video_token_indices=np.arange(98,dtype=np.int16),
                    action_token_indices=np.arange(98,130,dtype=np.int16),
                    camera_token_ids=record['grid']['camera'].astype(np.int8),
                    head_layout='b s (n d) -> b n s d; output weight [1024,24,128]'))
        return original_out
    def step(*a,**kw):
        assert not active['value']
        active.update(value=True,step=active['step']+1,layer=0)
        record['steps'].append(float(kw['timestep_action'].flatten()[0].item()))
        try:
            result=denoise(*a,**kw)
            assert active['layer']==model.mot.num_layers
            return result
        finally:active['value']=False
    module.flash_attention=attention;model._denoise_action_with_video_cache=step;model.video_expert.prepare=prepared
    try:yield record
    finally:
        module.flash_attention=original
        for obj,name,old in ((model,'_denoise_action_with_video_cache',old_d),(model.video_expert,'prepare',old_p)):
            if old is missing:delattr(obj,name)
            else:setattr(obj,name,old)
