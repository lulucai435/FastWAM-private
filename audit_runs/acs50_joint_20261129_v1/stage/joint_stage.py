"""Privileged phase budget. Observations are read exactly once, before the current plan."""
from math import dist

if __package__:
    from .legacy.stage_tasks import SUPPORTED_TASKS as LEGACY_TASKS
    from .legacy.phase_controller import PhaseController
    from .legacy.stage_observer import StageObserver, entity_id, name_of, vector
    from .roles import ROLES
else:
    from legacy.stage_tasks import SUPPORTED_TASKS as LEGACY_TASKS
    from legacy.phase_controller import PhaseController
    from legacy.stage_observer import StageObserver, entity_id, name_of, vector
    from roles import ROLES

ALL_TASKS = tuple(sorted(set(LEGACY_TASKS) | set(ROLES)))


def position(pose):
    return vector(pose.p if hasattr(pose, 'p') else pose[:3], 3)


def link_ids(actor, points=()):
    if hasattr(actor, 'link_dict'):
        if points:
            bases = {actor.config['contact_points'][i]['base'] for i in points}
            return {entity_id(actor.link_dict[name]) for name in bases}
        return {entity_id(link) for link in actor.link_dict.values()}
    return {entity_id(actor)}


def hand_links(robot):
    mapping = {}
    for side in ('left', 'right'):
        fingers = {entity_id(joint.child_link) for joint, *_ in getattr(robot, side + '_gripper')}
        names = getattr(robot, side + '_fix_gripper_name', [])
        names = {names} if isinstance(names, str) else set(names)
        links = getattr(robot, side + '_entity').get_links()
        seen = False
        for link in links:
            identity = entity_id(link)
            finger = identity in fingers or name_of(link) in names
            mapping[identity] = side if finger else side + '_robot'
            seen |= finger
        if not seen:
            raise ValueError(f'No gripper collision links for {side}')
    return mapping


def reference(env, role, obj):
    """Return a placement reference and its actor body IDs, or no placement for lift/press tasks."""
    spec = role.target
    if not spec:
        return None, set()
    if spec == '@card_edge':
        start = position(env.target_pose)
        start[0] += 0.30 if start[0] > 0 else -0.30
        return start, set()
    if spec.startswith('@'):
        return position(getattr(env, spec[1:])), set()
    attr, _, point = spec.partition(':')
    target = getattr(env, attr)
    ids = link_ids(target)
    if point.startswith('f'):
        return position(target.get_functional_point(int(point[1:]))), ids
    if point == 'nearest01':
        current = position(obj.get_pose())
        candidates = [position(target.get_functional_point(i)) for i in (0, 1)]
        return min(candidates, key=lambda p: dist(p[:2], current[:2])), ids
    p = position(target.get_pose())
    if point == 'above5':
        p[2] += .05
    elif point in ('left_shoe', 'right_shoe'):
        p = [0., -.17 if point == 'left_shoe' else -.09, p[2] + .01]
    elif point == 'pour':
        p = [-.45, -.05, 1.05]
    elif point == 'release':
        p = [-.35, -.1, .93]
    elif point:
        raise ValueError(spec)
    return p, ids


class JointStageObserver:
    def __init__(self, task_name):
        if task_name not in ALL_TASKS:
            raise ValueError(task_name)
        self.task_name = task_name
        self.legacy = StageObserver(task_name) if task_name in LEGACY_TASKS else None
        self.reset()

    def reset(self):
        if self.legacy:
            self.legacy.reset()
        self.links = None

    def observe(self, env):
        if self.legacy:
            return self.legacy.observe(env)
        if self.links is None:
            self.links = hand_links(env.robot)
        tcp = {s: position(getattr(env.robot, 'get_' + s + '_tcp_pose')()) for s in ('left', 'right')}
        partners = {}
        names = {}
        table = entity_id(env.table)
        for contact in env.scene.get_contacts():
            if not contact.points:
                continue
            a, b = [body.entity for body in contact.bodies]
            i, j = entity_id(a), entity_id(b)
            names[i], names[j] = name_of(a), name_of(b)
            partners.setdefault(i, set()).add(j)
            partners.setdefault(j, set()).add(i)
        objects = {}
        for role in ROLES[self.task_name]:
            is_list = role.actor.endswith('[]')
            attr = role.actor.removesuffix('[]')
            actors = getattr(env, attr)
            actors = actors if is_list else (actors,)
            if not len(actors):
                raise ValueError(('Empty manipuland list', self.task_name, attr))
            for i, obj in enumerate(actors):
                key = f'{attr}[{i}]' if is_list else attr
                objpos = position(obj.get_pose())
                points = [position(obj.get_contact_point(k)) for k in role.points] or [objpos]
                ids = link_ids(obj, role.points if role.fixed_interaction else ())
                other = set().union(*(partners.get(j, set()) for j in ids)) - link_ids(obj)
                target, target_ids = reference(env, role, obj)
                contact_hands = sorted(s for s in tcp if any(self.links.get(k) == s for k in other))
                support = table in other
                target_contact = bool(other & target_ids)
                unknown = any(k not in self.links and k != table and k not in target_ids
                              and names.get(k) != 'ground' for k in other)
                objects[key] = dict(position=objpos, distances={s: min(dist(hand, p) for p in points)
                                                               for s, hand in tcp.items()},
                                    held=contact_hands, table=support, target_contact=target_contact,
                                    ground=any(names[k] == 'ground' for k in other), unknown=unknown,
                                    distance_to_target=dist(objpos, target) if target is not None else None,
                                    fixed_interaction=role.fixed_interaction)
                if role.fixed_interaction and hasattr(obj, 'get_qpos'):
                    objects[key]['joint_qpos'] = vector(obj.get_qpos())
        return {'schema_version': 2, 'valid': True, 'task': self.task_name, 'objects': objects}


def object_phase(now, prev, initial):
    held, prev_held = set(now['held']), set(prev['held'])
    supported = now['table'] or now['fixed_interaction']
    approach = any(d <= .25 and prev['distances'][side] - d >= .01
                   for side, d in now['distances'].items())
    if supported and (approach or held - prev_held):
        return 150, 'acquisition_approach'
    if held != prev_held or len(held) == 2:
        return 150, 'gripper_contact_transition'
    if held and now['distance_to_target'] is not None and now['distance_to_target'] < .15:
        return 150, 'near_placement_target'
    free = not (now['table'] or now['ground'] or now['target_contact'] or now['unknown'])
    if held and held == prev_held and not now['fixed_interaction'] and free:
        if now['position'][2] - initial[2] >= .02 and dist(now['position'], prev['position']) >= .005:
            return 70, 'stable_transport'
    if supported and not held and not now['unknown'] and min(now['distances'].values()) >= .30:
        return 70, 'far_empty_move'
    return 97, 'ambiguous'


class JointPhaseController:
    VERSION = 'robotwin_phase50_v1'

    def __init__(self, arm='stage_budget'):
        if arm != 'stage_budget':
            raise ValueError(arm)
        self.arm = arm
        self.legacy = PhaseController(arm)
        self.reset()

    def reset(self):
        self.legacy.reset()
        self.previous = None
        self.initial = {}
        self.upgrades = 0
        self.first_upgrade = None
        self.next_index = 0

    def decide(self, snapshot, index):
        if snapshot['schema_version'] == 1:
            if snapshot['task'] not in LEGACY_TASKS:
                raise ValueError(snapshot['task'])
            return self.legacy.decide(snapshot, index)
        if (snapshot['schema_version'] != 2 or not snapshot['valid'] or snapshot['task'] not in ROLES
            or index != self.next_index):
            raise ValueError(('Invalid phase observation/plan index', snapshot['task'], index))
        objects = snapshot['objects']
        if self.previous is None:
            self.initial = {k: list(v['position']) for k, v in objects.items()}
            requested, phase, active = 97, 'first_plan_fixed97', None
            phases = {}
        else:
            if self.previous['task'] != snapshot['task'] or objects.keys() != self.initial.keys():
                raise ValueError('Role identity changed inside a rollout; reset between episodes')
            phases = {k: object_phase(v, self.previous['objects'][k], self.initial[k]) for k, v in objects.items()}
            high = [k for k, (b, _) in phases.items() if b == 150]
            held = [k for k, v in objects.items() if v['held']]
            # Recompute if either hand enters a sensitive phase. Reduce only if every
            # held object transports stably, or every empty-hand candidate is distant.
            relevant = held or list(objects)
            if high:
                active = min(high, key=lambda k: min(objects[k]['distances'].values()))
            else:
                ambiguous = [k for k in relevant if phases[k][0] != 70]
                active = min(ambiguous or relevant, key=lambda k: min(objects[k]['distances'].values()))
            requested, phase = phases[active]
        budget = 97 if requested == 150 and self.upgrades >= 3 else requested
        if budget == 150:
            self.upgrades += 1
            if self.first_upgrade is None:
                self.first_upgrade = index
        self.previous = snapshot
        self.next_index += 1
        return dict(arm=self.arm, plan_index=index, budget=budget, requested_budget=requested,
                    triggered=budget == 150, upgrade_count=self.upgrades, upgrade_used=bool(self.upgrades),
                    trigger_plan_index=self.first_upgrade, phase=phase, rule=phase, rules_version=self.VERSION,
                    state_known=True, active_role=active, role_phases=phases,
                    decision_input='current_and_past_simulator_state')
