import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import recover


class RecoveryTests(unittest.TestCase):
    def test_status_tracks_new_pilot_and_rejects_wrong_resources(self):
        original_root = recover.ROOT
        plan = recover.common.read(recover.RECOVERY / 'plan.json')
        value = recover.common.read(original_root / 'jobs/0/job_verified.json')
        value['roles'][0]['startup_script'] = plan['command']
        value['state'] = 'RUNNING'
        value['name'] = 'fixture-recovery'
        template = recover.common.read(original_root / 'jobs/RESOURCE_TEMPLATE.json')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); recovery = root/'recovery'
            recover.common.write(recovery/'plan.json',plan)
            recover.common.write(root/'jobs/RESOURCE_TEMPLATE.json',template)
            recover.common.write(root/'CURRENT_ATTEMPTS.json',dict(jobs={'0':dict(job='pt-2vt5mjih',state='FAILED')}))
            with patch.object(recover,'ROOT',root),patch.object(recover,'RECOVERY',recovery), \
                 patch.object(recover.original,'matching',return_value=[dict(name='fixture-recovery')]), \
                 patch.object(recover.original,'call',return_value=json.dumps(value)) as call:
                status=recover.inspect()
                self.assertEqual(status['job'],'fixture-recovery')
                self.assertEqual(call.call_args.args[0][3],'fixture-recovery')
                self.assertEqual(recover.common.read(root/'CURRENT_ATTEMPTS.json')['jobs']['0']['previous_job'],'pt-2vt5mjih')
                wrong=copy.deepcopy(value)
                wrong['roles'][0]['resource_spec'][0]['requests']['nvidia.com/gpu']='2'
                call.return_value=json.dumps(wrong)
                with self.assertRaises(AssertionError):recover.inspect()

    def test_previous_create_attempt_is_not_repeated(self):
        with tempfile.TemporaryDirectory() as folder:
            recovery=Path(folder)
            recover.common.write(recovery/'CREATE_ATTEMPT.json',dict(attempted=True))
            recover.common.write(recovery/'plan.json',dict(name='fixture'))
            with patch.object(recover,'RECOVERY',recovery),patch.object(recover,'verify'), \
                 patch.object(recover.common,'verify'),patch.object(recover.original,'call') as call:
                with self.assertRaises(AssertionError):recover.submit_once()
                call.assert_not_called()

    def test_failed_recovery_never_releases_other_shards(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'jobs').mkdir()
            with patch.object(recover,'RECOVERY',Path(folder)),patch.object(recover,'ROOT',Path(folder)),patch.object(recover,'verify'), \
                 patch.object(recover,'inspect',return_value=dict(job='fixture',state='FAILED')), \
                 patch.object(recover.original,'main') as submit:
                with self.assertRaises(AssertionError):recover.monitor()
                submit.assert_not_called()


if __name__=='__main__':unittest.main()
