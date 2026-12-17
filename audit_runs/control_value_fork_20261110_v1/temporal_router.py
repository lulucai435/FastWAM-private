"""Replay165, intervene at exactly one plan, then continue165."""
import importlib.util
import sys
import torch
from common import PARENT,masks
spec=importlib.util.spec_from_file_location('_fork_parent_router',PARENT/'temporal_router.py')
parent=importlib.util.module_from_spec(spec);sys.modules[spec.name]=parent;spec.loader.exec_module(parent)

def budget_for(method,index,branch_index):
    assert method in ('control165','once97')
    return 97 if method=='once97' and index==branch_index else 165

class Router(parent.Router):
    def __init__(self,model,method):
        super().__init__(model,'teacher')
        self.arm=method;self.case=None;self.branch_output=None
    def __call__(self,*args):
        state=self.prefix(*args)
        if self.warming:return self.warm(args,state)
        budget=budget_for(self.arm,self.plan_index,self.case['plan_index'])
        branch=self.plan_index==self.case['plan_index'];extra=0;self.branch_output=None
        if branch:
            outputs={b:self.suffix[b](state[:7],*args[1:]).clone() for b in (97,165,300)}
            assert all(a.shape==(1,32,14) and torch.isfinite(a).all() for a in outputs.values())
            self.branch_output={b:a[0].float().cpu().numpy().copy() for b,a in outputs.items()}
            action=outputs[budget];extra=496-budget
        else:action=self.suffix[165](state[:7],*args[1:])
        self.last=dict(budget=budget,layer_calls=budget,prefix_calls=33,suffix_calls=budget-33,
            mask_sha256=self.bank[budget]['mask_sha256'],is_branch=branch,
            shadow_extra_layer_calls=extra,total_diagnostic_layer_calls=budget+extra)
        self.plan_index+=1
        return action
