"""Check native role bindings/assets and replay causal budgets on synthetic pre-plan observations."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from joint_stage import ALL_TASKS, LEGACY_TASKS, JointPhaseController, JointStageObserver
from legacy.stage_tasks import TASK_ACTORS
from roles import ROLES

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent.parent
ENV = AUDIT / 'next_wam_20261022_v1/fastwam_source/third_party/RoboTwin/envs'
ASSETS = AUDIT / 'cross_task_stage_sr_20261125_v1/robotwin_root/assets/objects'


class Body:
    def __init__(self, name):
        self.name = name
        self.p = [0.0, 0.0, .75]

    def get_pose(self):
        return SimpleNamespace(p=self.p, q=[1., 0., 0., 0.])

    def get_functional_point(self, i, ret='list'):
        return self.get_pose() if ret == 'pose' else self.p + [1, 0, 0, 0]

    def get_contact_point(self, i):
        return self.get_functional_point(i)


class Robot:
    def __init__(self):
        self.x = 1.
        for side in ('left', 'right'):
            finger = Body(side)
            joint = SimpleNamespace(child_link=finger, name=side + '_joint')
            seg = SimpleNamespace(get_links=lambda f=finger: [f], get_qpos=lambda: [0.],
                                  get_active_joints=lambda j=joint: [j])
            setattr(self, side + '_entity', seg)
            setattr(self, side + '_gripper', [(joint, 0)])
            setattr(self, 'get_' + side + '_tcp_pose', lambda: [self.x, 0, .75, 1, 0, 0, 0])
            setattr(self, 'get_' + side + '_gripper_val', lambda: 0.)


def native_fields(task):
    tree = ast.parse((ENV / (task + '.py')).read_text())
    actor_setup = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'load_actors')
    return {node.attr for node in ast.walk(actor_setup) if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name) and node.value.id == 'self' and isinstance(node.ctx, ast.Store)}


def fixture(task):
    fields = native_fields(task)
    def attr(name):
        assert name in fields, (task, name)
        if name not in vars(e):
            setattr(e, name, Body(name))
        return getattr(e, name)
    e = SimpleNamespace(table=Body('table'), robot=Robot())
    if task in LEGACY_TASKS:
        obj, target = TASK_ACTORS[task]
        objs = [attr(obj)]
        if target:
            attr(target)
        for name in ('right_target_pose', 'left_target_pose', 'handover_middle_pose', 'target_pose'):
            if name in fields:
                setattr(e, name, [1., 0, .75, 1, 0, 0, 0])
        e.qpose_tag = 1
    else:
        objs = []
        for role in ROLES[task]:
            name = role.actor.removesuffix('[]')
            body = attr(name)
            if role.actor.endswith('[]'):
                setattr(e, name, [body, Body(name+'2')])
                objs.extend(getattr(e, name))
            else:
                objs.append(body)
            if role.target.startswith('@'):
                name = role.target[1:]
                if name == 'card_edge':
                    assert 'target_pose' in fields
                    e.target_pose = body.get_pose()
                else:
                    assert name in fields, (task, name)
                    setattr(e, name, [1., 0, .75, 1, 0, 0, 0])
            elif role.target:
                attr(role.target.split(':')[0])
    def contact(a, b):
        return SimpleNamespace(points=[1], bodies=[SimpleNamespace(entity=x) for x in (a,b)])
    e.scene = SimpleNamespace(get_all_actors=lambda: objs + [e.table],
                              get_contacts=lambda: [contact(x, e.table) for x in objs])
    return e


def check_asset_points():
    # Every variant of the specialized native contact and functional refs is checked.
    # Programmatic boxes in the stacking/hammer tasks are defined by the RoboTwin factory.
    refs = {
        '015_laptop': (1, None), '044_microwave': (1, None), '056_switch': (0, None),
        '036_cabinet': (0,0), '060_kitchenpot': (1,None), '102_roller': (1,None),
        '046_alarm-clock': (0,None), '050_bell': (0,None), '048_stapler': (2,None),
        '076_breadbasket': (None,0), '008_tray': (None,1), '110_basket': (None,1),
        '062_plasticbox': (None,1), '024_scanner': (None,0), '112_tea-box': (None,1),
    }
    n = 0
    for model, (c,f) in refs.items():
        d = ASSETS/model
        files = sorted(d.glob('*/model_data.json')) or sorted(d.glob('model_data*.json'))
        if model == '102_roller':
            files = [p for p in files if p.stem in ('model_data0','model_data2')]
        if model == '048_stapler':
            files = [p for p in files if p.stem != 'model_data0']
        assert files, model
        for p in files:
            obj = json.loads(p.read_text())
            for i, keys in [(c, ('contact_points','contact_points_pose')), (f, ('functional_points','functional_matrix'))]:
                if i is None:
                    continue
                data = next(obj[k] for k in keys if k in obj)
                assert len(data) > i, (p, keys, i)
                if isinstance(data[i],dict):
                    names = {node.attrib['name'] for node in ET.parse(p.parent/'mobility.urdf').findall('link')}
                    assert data[i]['base'] in names, (p, i)
            n += 1
    return n


def check_role_transitions():
    def contact(a, b):
        return SimpleNamespace(points=[1], bodies=[SimpleNamespace(entity=x) for x in (a,b)])

    # Both cans have the same object category. A hand switching between them
    # must still produce two different contact transitions.
    env = fixture('place_cans_plasticbox')
    ctrl = JointPhaseController()
    obs = JointStageObserver('place_cans_plasticbox')
    finger = env.robot.left_entity.get_links()[0]
    ctrl.decide(obs.observe(env), 0)
    env.scene.get_contacts = lambda: [contact(env.object1, finger)]
    first = ctrl.decide(obs.observe(env), 1)
    env.scene.get_contacts = lambda: [contact(env.object2, finger)]
    second = ctrl.decide(obs.observe(env), 2)
    assert first['active_role'] == 'object1' and first['budget'] == 150
    assert second['role_phases']['object1'] == (150, 'gripper_contact_transition')
    assert second['role_phases']['object2'] == (150, 'gripper_contact_transition')

    # Touching the fixed microwave casing must not count as holding its handle.
    env = fixture('open_microwave')
    door = Body('door')
    casing = Body('casing')
    env.microwave.link_dict = {'door':door, 'casing':casing}
    env.microwave.config = {'contact_points':[{'base':'door'},{'base':'door'}]}
    env.microwave.get_qpos = lambda: [0.2]
    finger = env.robot.right_entity.get_links()[0]
    obs = JointStageObserver('open_microwave')
    env.scene.get_contacts = lambda: [contact(casing, finger)]
    before = obs.observe(env)
    assert before['objects']['microwave']['held'] == []
    env.scene.get_contacts = lambda: [contact(door, finger)]
    after = obs.observe(env)
    assert after['objects']['microwave']['held'] == ['right']
    assert after['objects']['microwave']['joint_qpos'] == [.2]
    ctrl.reset()
    ctrl.decide(before, 0)
    assert ctrl.decide(after, 1)['budget'] == 150


def main():
    roster = json.loads((AUDIT/'acs50_10scenes_20261126_v1/PROTOCOL.json').read_text())['tasks']
    assert len(ALL_TASKS) == 50 and set(roster) == set(ALL_TASKS)
    for task in ALL_TASKS:
        e = fixture(task)
        obs = JointStageObserver(task)
        ctl = JointPhaseController()
        budgets = []
        for index, x in enumerate((.8, .5, .2, .16, .12, .08)):
            e.robot.x = x
            state = obs.observe(e)
            budgets.append(ctl.decide(state, index)['budget'])
        assert budgets == [97,70,150,150,150,97], (task,budgets)
        ctl.reset()
        obs.reset()
        assert ctl.decide(obs.observe(e), 0)['budget'] == 97
    check_role_transitions()
    print(json.dumps({'scored_rollouts':0,'native_tasks_checked':len(ALL_TASKS),'legacy_tasks':len(LEGACY_TASKS),
                      'expanded_tasks':len(ROLES),'asset_variants_checked':check_asset_points(),
                      'multi_object_handoff_checked':True,'articulation_link_filter_checked':True,
                      'fixture_budgets':[97,70,150,150,150,97]}, indent=2))

if __name__ == '__main__':
    main()
