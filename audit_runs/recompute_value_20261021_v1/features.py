"""Features available before recomputing a layer; full-residual metrics are oracle-only."""
import torch

LAYERS = (4, 9, 14, 19, 24, 29)
STEPS = (3, 6, 9)
AGES = (1, 2, 4)
SITES = tuple((l,t,a) for t in STEPS for l in LAYERS for a in AGES if a<=t)


def difference(current, old):
    a,b=current.float().flatten(),old.float().flatten()
    na,nb=a.norm(),b.norm()
    d=(a-b).norm()
    return torch.stack((d/na.clamp_min(1e-8),
        1-torch.dot(a,b)/(na*nb).clamp_min(1e-8),
        a.square().mean().sqrt(),b.square().mean().sqrt()))


def query(model, layer, x, freqs, tmod):
    from fastwam.models.wan22.wan_video_dit import modulate,rope_apply
    block=model.action_expert.blocks[layer]
    shift,scale,*_=model.mot._split_modulation(block,tmod)
    inp=modulate(block.norm1(x),shift,scale)
    return rope_apply(block.self_attn.norm_q(block.self_attn.q(inp)),freqs,block.num_heads)


def prepare_world(vk,vv,mask,nheads=24):
    out=[]
    for k,v in zip(vk,vv):
        ids=torch.linspace(0,k.shape[1]-1,min(32,k.shape[1]),device=k.device).long().unique()
        stats=torch.stack((k.float().square().mean().sqrt(),v.float().square().mean().sqrt(),
            k.float().mean(1).square().mean().sqrt(),v.float().mean(1).square().mean().sqrt()))
        kh=k[:,ids].reshape(k.shape[0],len(ids),nheads,-1).transpose(1,2).float()
        vh=v[:,ids].reshape(v.shape[0],len(ids),nheads,-1).transpose(1,2).float()
        out.append((kh,vh,mask[...,ids],stats))
    return out


def probe(q,world,nheads=24):
    k,v,mask,_=world
    q=q.reshape(q.shape[0],q.shape[1],nheads,-1).transpose(1,2).float()
    s=(q@k.transpose(-1,-2))*(q.shape[-1]**-.5)
    if mask.dtype==torch.bool:s=s.masked_fill(~mask,-torch.inf)
    else:s=s+mask
    valid=torch.isfinite(s).any(-1,keepdim=True)
    p=torch.softmax(torch.where(valid,s,0),-1)*valid
    y=p@v
    entropy=-(p*p.clamp_min(1e-30).log()).sum(-1)
    return p,y,torch.stack((entropy.mean(),p.amax(-1).mean(),
        y.square().mean().sqrt(),valid.float().mean()))


def available(model,layer,t,age,x,old_x,q,old_q,old_res,world):
    # No current residual/output or full attention appears in these features.
    a=[float((layer,t,age)==site) for site in SITES]
    a += [layer/29.,t/9.,age/9.]
    b=torch.cat((difference(x,old_x),difference(q,old_q),
                 old_res.float().square().mean().sqrt().reshape(1))).cpu().tolist()
    p,y,s=probe(q,world);op,oy,os=probe(old_q,world)
    c=torch.cat((world[3],s,os,difference(y,oy),
                 (p-op).abs().mean().reshape(1))).cpu().tolist()
    return a,b,c


def oracle_metrics(current,old):
    a,b=current.float(),old.float()
    d=difference(a,b)
    return [float(d[1]),float(d[0]),float((a-b).square().mean().sqrt()),
            float(b.norm()/a.norm().clamp_min(1e-8))]
