"""SCO synthetic checks for lossless archival and strict trace provenance."""
import json,tempfile,unittest
from pathlib import Path
from traces import archive_unfinished,completed_trace,sha

class TraceTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.path=self.root/'output/0000.json'

    def fixture(self,prefix=0):
        def plan(p,g):
            return dict(plan=p,global_plan=g,method='Full',layer_calls=[10]*30,mask_hash='full',
                        selector_prepare_calls=0,inference_ms=2.,action_dit_ms=1.,selector_ms=0.)
        runtime=[plan(p,20+p) for p in range(3)]
        row=dict(benchmark='libero',method='Full',suite='libero_spatial',task_id=0,
                 condition='standard',episode_id=0,num_replans=3,runtime=runtime)
        self.path.parent.mkdir(parents=True,exist_ok=True);self.path.write_text(json.dumps(row))
        trace=self.path.with_suffix('.plans.jsonl')
        trace.write_text(''.join(json.dumps(p)+'\n' for p in [plan(p,5+p) for p in range(prefix)]+runtime))
        known={str(self.path):dict(journal_sha256=sha(self.path),trace_sha256=sha(trace),
            prior_attempt_plans=prefix,completed_attempt_plans=3,
            identity=['libero','Full','libero_spatial','0','standard',0])}
        return trace,known

    def test_exact_completed_trace_unchanged(self):
        trace,_=self.fixture();before=trace.read_bytes()
        self.assertEqual(completed_trace(self.path,known={})['kind'],'exact')
        self.assertEqual(trace.read_bytes(),before)

    def test_registered_attempt_segments_preserve_all_rows(self):
        trace,known=self.fixture(prefix=2);before=trace.read_bytes()
        result=completed_trace(self.path,known)
        self.assertEqual(result['kind'],'documented_attempt_segments')
        self.assertEqual(result['prior_attempt_plans'],2)
        self.assertEqual(trace.read_bytes(),before)

    def test_unregistered_mismatch_fails(self):
        self.fixture(prefix=2)
        with self.assertRaisesRegex(AssertionError,'Unexplained trace mismatch'):
            completed_trace(self.path,known={})

    def test_pinned_hash_change_fails(self):
        trace,known=self.fixture(prefix=2);trace.write_text(trace.read_text()+'\n')
        with self.assertRaises((AssertionError,ValueError)):completed_trace(self.path,known)

    def test_wrong_final_segment_fails_even_with_matching_hash(self):
        trace,known=self.fixture(prefix=2)
        lines=[json.loads(s) for s in trace.read_text().splitlines()];lines[-1]['inference_ms']=99.
        trace.write_text(''.join(json.dumps(p)+'\n' for p in lines))
        known[str(self.path)]['trace_sha256']=sha(trace)
        with self.assertRaises(AssertionError):completed_trace(self.path,known)

    def test_archive_unfinished_only_and_preserve_bytes(self):
        completed,_=self.fixture();original=completed.read_bytes();journal=self.path.read_bytes()
        orphan=self.path.parent/'0001.plans.jsonl';orphan.write_bytes(b'partial row\n')
        archived=archive_unfinished(self.path.parent,self.root/'archive')
        self.assertEqual(len(archived),1)
        self.assertFalse(orphan.exists())
        self.assertEqual(Path(archived[0]['archive']).read_bytes(),b'partial row\n')
        self.assertEqual(completed.read_bytes(),original);self.assertEqual(self.path.read_bytes(),journal)
        self.assertEqual(archive_unfinished(self.path.parent,self.root/'second_archive'),[])

    def test_archive_inside_scope_rejected(self):
        self.fixture()
        with self.assertRaises(AssertionError):archive_unfinished(self.path.parent,self.path.parent/'archive')

if __name__=='__main__':unittest.main()
