"""Run inherited reporting controls against explicit benchmark traversal."""
import contextlib,io,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'reporting'))
import test_reporting as base
from aggregate_scene import aggregate

class SceneAggregateChecks(base.ReportingChecks):
    def run_report(self):
        with contextlib.redirect_stdout(io.StringIO()):aggregate(self.root)
        return json.loads((self.root/'results/COMPLETION.json').read_text())

    def test_adopted_benchmark_symlink_included(self):
        self.trial20();self.episode(self.row())
        original=self.root/'runs/standard/libero';target=self.root/'adopted_libero'
        original.rename(target);original.symlink_to(target)
        self.assertEqual(self.run_report()['episodes'],1)

    def test_extension_stage_symlink_included_separately(self):
        self.trial20();self.write('runs/smoke/libero/LIBERO_COMPATIBILITY.json',{'libero_90':{'tasks':90}})
        row=self.row();row.update(suite='libero_90',task_seen_by_calibration=False)
        self.write('external90/libero/Full/episodes/libero_90/0/standard/0000.json',row)
        (self.root/'runs/libero90').symlink_to(self.root/'external90')
        result=self.run_report()
        self.assertEqual(result['episodes'],1);self.assertEqual(result['expected_episodes'],13800)
