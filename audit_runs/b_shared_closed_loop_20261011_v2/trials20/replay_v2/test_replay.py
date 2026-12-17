import json,tempfile,unittest
from pathlib import Path
from replay_language import description_budget,instruction
class RNG:
    def choice(self,items):return items[-1]
class NP:random=RNG()
class Checks(unittest.TestCase):
    def test_legacy_budget_and_strict_instruction(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'t'/'c'/'0000.json';p.parent.mkdir(parents=True)
            old={'instruction':'100'};p.write_text(json.dumps(old))
            self.assertEqual(description_budget('t','c',0,old,root),100)
            def gen(t,info,n):return [{'unseen':[str(n)]}]
            self.assertEqual(instruction(gen,NP,'t','c',0,old,{},'unseen',root),('100',100))
            self.assertEqual(instruction(gen,NP,'t','c',1,{'instruction':'20'},{},'unseen',root),('20',20))
            with self.assertRaises(AssertionError):instruction(gen,NP,'t','c',1,{'instruction':'wrong'},{},'unseen',root)
    def test_changed_legacy_canonical_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'t/c/0000.json';p.parent.mkdir(parents=True);p.write_text('{}')
            with self.assertRaises(AssertionError):description_budget('t','c',0,{'instruction':'x'},d)
    def test_missing_canonical_rejected(self):
        with self.assertRaises(AssertionError):description_budget('t','c',0,None)
    def test_disjoint_exhaustive_tasks(self):
        tasks=list(range(50));a=tasks[0::2];b=tasks[1::2]
        self.assertFalse(set(a)&set(b));self.assertEqual(sorted(a+b),tasks)
if __name__=='__main__':unittest.main()
