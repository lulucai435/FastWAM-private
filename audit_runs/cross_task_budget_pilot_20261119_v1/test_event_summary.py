"""CPU-only tests for event timing and unknown contact semantics."""
import copy
import unittest

from event_summary import summarize_events


def snapshot(contact=False, z=0.741, qpos=None):
    unknown = {'status': 'unknown', 'reason': 'fixture'}
    obj = {'pose': {'p': [0, 0, z], 'q': [1, 0, 0, 0]},
           'contact_roles': ['left_gripper'] if contact is True else ['unknown'] if contact is None else [],
           'contact_status': 'unknown' if contact is None else 'observed',
           'articulation': {'status': 'observed', 'qpos': qpos} if qpos is not None else {'status': 'not_applicable'}}
    initial = {'pose': {'p': [0, 0, .741], 'q': [1, 0, 0, 0]},
               'articulation': {'status': 'observed', 'qpos': [0]}}
    return {'objects': {'switch': obj}, 'initial_objects': {'switch': initial},
            'robot': {side: {'gripper_membership': {'status': 'observed'}} for side in ('left', 'right')}}


def result(snapshots):
    row = {'task': 'turn_switch', 'case': {'arm': 'fixed97'},
           'plans': [{'stage_observation': value} for value in snapshots]}
    return summarize_events(row)['objects']['switch']


class EventTests(unittest.TestCase):
    def test_late_contact_height_and_joint_threshold_keep_plan1_index(self):
        event = result([snapshot(False, qpos=[0]), snapshot(True, z=.771, qpos=[.06]),
                        snapshot(False, qpos=[.08])])
        self.assertEqual(event['first_observed_gripper_contact_plan1']['any'], 2)
        self.assertEqual(event['first_observed_gripper_contact_exit_plan1']['any'], 3)
        self.assertEqual(event['first_height_above_initial_0p02m_plan1'], 2)
        self.assertEqual(event['joint_displacement']['first_at_least_0p05rad_plan1'], 2)

    def test_unknown_breaks_release_transition(self):
        event = result([snapshot(True), snapshot(None), snapshot(False)])
        self.assertIsNone(event['first_observed_gripper_contact_exit_plan1']['any'])
        self.assertEqual(event['contact_sample_counts']['any'], {'present': 1, 'absent': 1, 'unknown': 1})

    def test_unknown_gripper_mapping_does_not_become_absence(self):
        missing = snapshot(False)
        missing['robot']['left']['gripper_membership'] = {'status': 'unknown'}
        event = result([snapshot(True), missing])
        self.assertIsNone(event['first_observed_gripper_contact_exit_plan1']['any'])
        self.assertEqual(event['contact_sample_counts']['any']['unknown'], 1)

    def test_unknown_motion_readings_are_not_zero(self):
        missing = snapshot(False)
        missing['objects']['switch']['pose'] = {'status': 'unknown'}
        missing['objects']['switch']['articulation']['qpos'] = {'status': 'unknown'}
        event = result([missing])
        self.assertEqual(event['observed_height_samples'], 0)
        self.assertIsNone(event['max_height_above_initial_m'])
        self.assertEqual(event['joint_displacement']['observed_samples'], 0)
        self.assertIsNone(event['joint_displacement']['maximum_absolute_delta_rad'])

    def test_initial_presence_is_first_observation_not_inferred_entry(self):
        event = result([snapshot(True)])
        self.assertEqual(event['first_observed_gripper_contact_plan1']['any'], 1)
        self.assertFalse(any(e['event'] == 'observed_gripper_contact_entry'
                             for e in event['observed_transitions_and_thresholds']))

    def test_summary_does_not_modify_measurements(self):
        snapshots = [snapshot(False, qpos=[0]), snapshot(True, qpos=[.1])]
        before = copy.deepcopy(snapshots)
        result(snapshots)
        self.assertEqual(snapshots, before)


if __name__ == '__main__':
    unittest.main()
