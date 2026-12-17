import unittest
from watch import JOBS, assigned_workers, pick, commit_choice


def rows(a='STARTING', b='STARTING', allocated=()):
    return {j:dict(job=j,state=s,start_time=None,assigned=[{'host':'10.0.0.1'}] if j in allocated else [])
            for j,s in zip(JOBS,(a,b))}


class WatchTests(unittest.TestCase):
    def test_pending_is_not_allocated(self):
        self.assertIsNone(pick(rows(),{}))
        self.assertEqual(assigned_workers('| pt-foo-worker-0 | gpu:1 | | | Pending |'),[])

    def test_assigned_pending_and_wrapped_table(self):
        table='| pt-foo-worker-0 | gpu:1 | 10.0.0.1 | | Pending |\n| | CPU:8 | | | |'
        self.assertEqual(assigned_workers(table)[0]['host'],'10.0.0.1')
        self.assertEqual(pick(rows(allocated=[JOBS[1]]),{JOBS[1]:10}),JOBS[1])

    def test_simultaneous_uses_platform_start_time(self):
        r=rows('RUNNING','RUNNING',JOBS)
        r[JOBS[0]]['start_time']='2026-10-20T10:00:01Z'
        r[JOBS[1]]['start_time']='2026-10-20T10:00:00Z'
        self.assertEqual(pick(r,dict.fromkeys(JOBS,20)),JOBS[1])

    def test_failed_job_cannot_win(self):
        r=rows('FAILED','RUNNING',JOBS)
        self.assertEqual(pick(r,dict.fromkeys(JOBS,20)),JOBS[1])

    def test_winner_dies_before_commit_backup_retained(self):
        r=rows('RUNNING','STARTING',[JOBS[0]])
        self.assertIsNone(commit_choice(r,{JOBS[0]:20},lambda:rows('FAILED','STARTING')))

    def test_only_other_exact_job_is_selected_for_stop(self):
        r=rows('STARTING','RUNNING',[JOBS[1]])
        choice=commit_choice(r,{JOBS[1]:20},lambda:r)
        self.assertEqual(choice['winner'],JOBS[1])
        self.assertEqual(choice['loser'],JOBS[0])


if __name__=='__main__': unittest.main()
