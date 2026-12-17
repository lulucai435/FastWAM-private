"""Offline physical events at observed pre-plan boundaries; no skill labels."""
import math


SIDES = ('left', 'right')


def finite_vector(value):
    return (isinstance(value, list) and bool(value)
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                    for x in value))


def gripper_contact(snapshot, obj, side):
    roles = obj.get('contact_roles', [])
    if not isinstance(roles, list):
        return None
    if side + '_gripper' in roles:
        return True
    membership = snapshot.get('robot', {}).get(side, {}).get('gripper_membership', {})
    if (obj.get('contact_status') == 'observed' and 'unknown' not in roles
            and membership.get('status') == 'observed'):
        return False
    return None


def summarize_events(row):
    """A missing event index means unobserved, not a claim that it never occurred."""
    plans = row['plans']
    observations = [(index + 1, plan.get('stage_observation')) for index, plan in enumerate(plans)]
    names = sorted({name for _, snapshot in observations if isinstance(snapshot, dict)
                    for name in snapshot.get('objects', {})})
    objects = {}
    for name in names:
        first_contact = {side: None for side in (*SIDES, 'any')}
        first_exit = {side: None for side in (*SIDES, 'any')}
        coverage = {side: {'present': 0, 'absent': 0, 'unknown': 0} for side in (*SIDES, 'any')}
        previous = {side: None for side in (*SIDES, 'any')}
        events = []
        first_elevated, first_joint = None, None
        max_height, max_joint = None, None
        valid_heights, valid_joints = 0, 0
        joint_applicable = row['task'] == 'turn_switch' and name == 'switch'
        for plan1, snapshot in observations:
            snapshot = snapshot if isinstance(snapshot, dict) else {}
            obj = snapshot.get('objects', {}).get(name, {})
            initial = snapshot.get('initial_objects', {}).get(name, {})
            state = {side: gripper_contact(snapshot, obj, side) for side in SIDES}
            state['any'] = (True if any(state[side] is True for side in SIDES)
                            else False if all(state[side] is False for side in SIDES) else None)
            for side, value in state.items():
                coverage[side]['unknown' if value is None else 'present' if value else 'absent'] += 1
                if value is True:
                    if first_contact[side] is None:
                        first_contact[side] = plan1
                    if previous[side] is False:
                        events.append(dict(plan_number1=plan1, object=name, gripper=side,
                                           event='observed_gripper_contact_entry'))
                elif value is False and previous[side] is True:
                    if first_exit[side] is None:
                        first_exit[side] = plan1
                    events.append(dict(plan_number1=plan1, object=name, gripper=side,
                                       event='observed_gripper_contact_exit'))
                # Unknown breaks continuity: present -> unknown -> absent cannot
                # identify the exit boundary and must not become a release event.
                previous[side] = value
            p, p0 = obj.get('pose', {}).get('p'), initial.get('pose', {}).get('p')
            if finite_vector(p) and finite_vector(p0) and len(p) == len(p0) == 3:
                height = p[2] - p0[2]
                valid_heights += 1
                max_height = height if max_height is None else max(max_height, height)
                if height >= 0.02 and first_elevated is None:
                    first_elevated = plan1
                    events.append(dict(plan_number1=plan1, object=name,
                                       event='height_above_initial_at_least_0p02m', delta_m=height))
            if joint_applicable:
                q = obj.get('articulation', {}).get('qpos')
                q0 = initial.get('articulation', {}).get('qpos')
                if finite_vector(q) and finite_vector(q0) and len(q) == len(q0):
                    displacement = max(abs(a - b) for a, b in zip(q, q0))
                    valid_joints += 1
                    max_joint = displacement if max_joint is None else max(max_joint, displacement)
                    if displacement >= 0.05 and first_joint is None:
                        first_joint = plan1
                        events.append(dict(plan_number1=plan1, object=name,
                                           event='joint_displacement_at_least_0p05rad', delta_rad=displacement))
        objects[name] = dict(first_observed_gripper_contact_plan1=first_contact,
            first_observed_gripper_contact_exit_plan1=first_exit, contact_sample_counts=coverage,
            first_height_above_initial_0p02m_plan1=first_elevated,
            max_height_above_initial_m=max_height, observed_height_samples=valid_heights,
            joint_displacement=dict(status='applicable' if joint_applicable else 'not_applicable',
                                    first_at_least_0p05rad_plan1=first_joint,
                                    maximum_absolute_delta_rad=max_joint, observed_samples=valid_joints),
            observed_transitions_and_thresholds=events)
    return dict(task=row['task'], arm=row['case']['arm'], sampled_plans=len(plans),
                snapshots_available=sum(isinstance(s, dict) for _, s in observations), objects=objects,
                sampling='pre-plan boundaries; plan_number1 starts at 1',
                interpretation=[
                    'First contact means first observed presence, possibly present at the initial sample.',
                    'Contact exit requires adjacent known present/absent samples; unknown breaks continuity.',
                    'Boundary sampling can miss short contacts and all events after the final recorded pre-plan state.',
                    'Null event indices mean unobserved; consult coverage before interpreting them.',
                    'Height is actor-origin displacement from the first observation; it does not prove loss of table support.',
                    'Switch qpos units are radians: all eight local 056_switch URDFs use a revolute active joint.',
                    'These physical events are diagnostics, not semantic skills, grasp success or a budget selector.'])
