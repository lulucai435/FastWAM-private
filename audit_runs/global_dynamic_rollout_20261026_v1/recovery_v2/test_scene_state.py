import ast
import sys
import types
from pathlib import Path
from scene_state import restore_native_state

R=Path(__file__).resolve().parent;ROOT=R.parent
native=ROOT.parent/'next_wam_20261022_v1/fastwam_source/third_party/RoboTwin/envs/open_laptop.py'
tree=ast.parse(native.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef))
play=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='play_once')
initialization=ast.Module(body=play.body[:3],type_ignores=[])
module=types.ModuleType('envs.open_laptop');module.get_face_prod=lambda q,*a:q[0];module.ArmTag=str
sys.modules['envs']=types.ModuleType('envs');sys.modules['envs.open_laptop']=module
for value in (1.,0.,-1.):
    env=types.SimpleNamespace(laptop=types.SimpleNamespace(get_pose=lambda:types.SimpleNamespace(q=[value])))
    reference=types.SimpleNamespace(laptop=env.laptop)
    exec(compile(initialization,'<native-play-once-initialization>','exec'),dict(self=reference,get_face_prod=module.get_face_prod,ArmTag=str))
    note=restore_native_state('open_laptop',env,{'{a}':reference.arm_tag})
    assert env.arm_tag==reference.arm_tag and note['arm_tag']==reference.arm_tag
    env.arm_tag='stale'
    restore_native_state('open_laptop',env,{'{a}':reference.arm_tag})
    assert env.arm_tag==reference.arm_tag
    try:restore_native_state('open_laptop',env,{'{a}':'incorrect'})
    except AssertionError:pass
    else:raise AssertionError('Mismatched canonical arm accepted')
other=types.SimpleNamespace();assert restore_native_state('put_bottles_dustbin',other,{})=={}
assert vars(other)=={}
import json
(R/'LOCAL_VALIDATION.json').write_text(json.dumps(dict(passed=True,checks=[
    'Restoration exactly matches the first three native expert statements for both arms and boundary',
    'Missing and stale arm_tag restored without executing any expert action',
    'Canonical instruction metadata must agree with native pose-derived arm',
    'Unrelated tasks unchanged']),indent=2)+'\n')
print('NATIVE_SCENE_STATE_GATES_PASSED')
