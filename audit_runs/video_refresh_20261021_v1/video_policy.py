"""Causal cross-chunk cache policies. Only genuinely refreshed KV enters history."""
import torch


class VideoPolicy:
    def __init__(self, fresh, period=1, gain=0.):
        assert period in (1,2,3,4) and gain in (0.,.5,1.)
        self.fresh,self.period,self.gain=fresh,period,gain
        self.reset()

    def reset(self):
        self.index=0;self.history=[];self.fresh_calls=0;self.reuse_calls=0
        self.last_info=None

    def __call__(self,**kwargs):
        i=self.index;self.index+=1
        # Identical two-fresh-call bootstrap for hold and prediction policies.
        refresh=i<2 or i%self.period==0
        if refresh:
            result=self.fresh(**kwargs);self.fresh_calls+=1
            # Native eager prefill returns owned tensors, not graph-owned aliases.
            # Never update these tensors in place; action graph only copies them.
            self.history.append((i,result));self.history=self.history[-2:]
            alpha=0.;age=0
        else:
            self.reuse_calls+=1
            last,current=self.history[-1];age=i-last;alpha=0.
            result=current
            if self.gain and len(self.history)==2:
                previous,old=self.history[-2]
                alpha=min(float(age)/(last-previous),1.)*self.gain
                result=tuple([((x.float()+alpha*(x.float()-y.float())).to(x.dtype))
                    for x,y in zip(new,prev)] for new,prev in zip(current,old))
        self.last_info=dict(index=i,refresh=refresh,cache_age=age,alpha=alpha)
        return result


class PrefillGraph:
    """Compile+Graph the existing dense video prefill, copying every live input."""
    names=('video_tokens','video_freqs','video_t_mod','video_context','video_context_mask','video_attention_mask')
    def __init__(self,fn):
        from legacy_runtime import GraphLoop
        def positional(*args):return fn(**dict(zip(self.names,args)))
        compiled=torch.compile(positional,fullgraph=True,dynamic=False,options={'triton.cudagraphs':False})
        self.graph=GraphLoop(compiled)
    def __call__(self,**kw):
        assert set(kw)==set(self.names)
        return self.graph(*(kw[n] for n in self.names))


class PromptCache:
    """Cache text-only embeddings; current proprio is appended by native infer_action."""
    def __init__(self,fn):self.fn=fn;self.cache={};self.calls=0
    def __call__(self,prompt):
        key=prompt if isinstance(prompt,str) else tuple(prompt)
        if key not in self.cache:
            self.cache[key]=self.fn(prompt);self.calls+=1
        return self.cache[key]
