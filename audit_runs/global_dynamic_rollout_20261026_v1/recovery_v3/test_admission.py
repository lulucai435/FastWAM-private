import ast
import importlib.util
import tempfile
from pathlib import Path
from types import SimpleNamespace
from admission import expected_expert_rejection
from run_common import ROOT,RECOVERY,write,sha

native=ROOT/'recovery_v2/robotwin_root/envs/put_bottles_dustbin.py'
tree=ast.parse(native.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
play=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='play_once')
ns=dict(ArmTag=str,Action=lambda arm,kind,pose:SimpleNamespace(target_pose=list(pose)))
exec(compile(ast.Module(body=[play],type_ignores=[]),str(native),'exec'),ns)

class Env:
    def __init__(self,scenario):
        self.scenario=scenario;self.plan_success=scenario!='right_empty';self.bottle_num=1
        self.bottles=[SimpleNamespace(get_pose=lambda:SimpleNamespace(p=[.1,0,1]))]
        self.right_middle_pose=[0,0,.88,0,1,0,0];self.calls=0
    def grasp_actor(self,bottle,arm_tag,**kw):
        if self.scenario=='unexpected_empty':return None,[]
        if not self.plan_success:return None,[]
        return arm_tag,[SimpleNamespace(target_pose=[0.,0.,0.]) for _ in range(2)]
    def move(self,*args):
        self.calls+=1
        if self.scenario=='left_empty':self.plan_success=False
    def back_to_origin(self,*a):return None,[]
    def move_by_displacement(self,*a,**kw):return None,[]
    def place_actor(self,*a,**kw):return None,[]

for scenario,expected in [('left_empty',True),('right_empty',True),('unexpected_empty',False)]:
    try:ns['play_once'](Env(scenario))
    except IndexError as e:assert expected_expert_rejection(e)==expected,scenario
    else:raise AssertionError('Fixture did not exercise native failure')
try:[][0]
except IndexError as e:assert not expected_expert_rejection(e)
assert not expected_expert_rejection(RuntimeError('list index out of range'))
# Ensure the hook is only in expert admission, before any policy action.
source=(RECOVERY/'robotwin_root/script/eval_policy.py').read_text()
assert source.count('if expected_expert_rejection(e):')==1
assert source.index('if expected_expert_rejection(e):')<source.index('        eval_func(TASK_ENV, model, observation)')
assert "assert now_seed - st_seed < 1000" in source
# New provenance fields remain readable by the currently running immutable Global75.
path=ROOT.parent/'global_static25_75_rollout_20261027_v1/run_common.py'
spec=importlib.util.spec_from_file_location('fixed_common',path);fixed=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixed)
with tempfile.TemporaryDirectory() as tmp:
    fixed.PARENT=Path(tmp);write(fixed.PARENT/'MANIFEST.json',dict(test=True))
    pair=dict(manifest_sha256=sha(fixed.PARENT/'MANIFEST.json'),episode_id=0,
        pairing_base_manifest_sha256='base-v2-test',admission_amendment_sha256='amendment-v3-test')
    write(fixed.pair_path('test',0),pair);assert fixed.canonical_pair('test',0)==pair
write(RECOVERY/'LOCAL_VALIDATION.json',dict(passed=True,checks=[
    'Actual native play_once: failed planning with empty left/right grasp is rejected before policy execution',
    'Unexpected empty action while planning reports success remains fatal',
    'Other IndexErrors and error types remain fatal',
    'Recovery hook only in expert admission; bounded scene search unchanged',
    'New pairing/admission provenance readable by immutable active Global75 worker']))
print('DUSTBIN_ADMISSION_TESTS_PASSED')
