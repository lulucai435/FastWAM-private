"""Boundary, reset, resume identity and causal-prefix requirements for interventions."""
import ast
import unittest
from common import ROOT, cases, protocol, masks, budget_for, read, sha


class SearchChecks(unittest.TestCase):
    def test_evaluator_protocol_contract(self):
        tree=ast.parse((ROOT/'robotwin_root/script/eval_policy.py').read_text())
        required=set()
        for node in ast.walk(tree):
            if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Call):
                fn=node.value.func
                if isinstance(fn,ast.Name) and fn.id=='protocol':
                    key=node.slice.value if hasattr(node.slice,'value') else None
                    if isinstance(key,str):required.add(key)
        self.assertTrue(required <= protocol().keys(), required-protocol().keys())
        self.assertEqual(protocol()['max_seed_candidates'],0)

    def test_window_returns_to_low(self):
        c=dict(kind='window',start=3,width=2)
        self.assertEqual([budget_for(c,i) for i in range(8)],[97,97,97,165,165,97,97,97])

    def test_first_plan_and_fixed(self):
        self.assertEqual([budget_for(dict(kind='window',start=0,width=1),i) for i in range(3)],[165,97,97])
        for b in (97,165):self.assertEqual([budget_for(dict(kind='fixed',budget=b),i) for i in range(9)],[b]*9)

    def test_exact_source_masks(self):
        old=read(ROOT.parent/'corrected_budget_frontier_20261108_v1/SCHEDULES.json')['arms']
        for b,name in [(97,'terminal_plain_b97'),(165,'global50')]:
            row=masks()[b];self.assertEqual(row['mask'],next(a['mask'] for a in old if a['name']==name))
            self.assertEqual(sum(not x for step in row['mask'] for x in step),b)

    def test_cohort_and_control_order(self):
        groups={}
        for task in protocol()['tasks']:
            for i,c in enumerate(cases(task)):
                self.assertEqual(i,c['case_id']);self.assertEqual(sha(c['pair_path']),c['pair_sha256'])
                if c['kind']=='window':
                    self.assertTrue(all(j<i for j in c['control_indices']))
                    self.assertEqual([cases(task)[j]['budget'] for j in c['control_indices']],[97,165])
                groups[task,c['scene_id']]=c['group']
        self.assertEqual(list(groups.values()).count('high_only'),8)
        self.assertEqual(list(groups.values()).count('low_only'),2)

    def test_evaluator_scene_output_separation(self):
        text=(ROOT/'robotwin_root/script/eval_policy.py').read_text()
        self.assertIn('now_ep_num=canonical_scene_id(now_id)',text)
        self.assertNotIn('now_ep_num=scene_id(now_id)',text)
        self.assertIn('episode_idx = scene_id(TASK_ENV.test_num)',text)
        for p in [*ROOT.glob('*.py'),ROOT/'robotwin_root/script/eval_policy.py']:ast.parse(p.read_text())


if __name__=='__main__':unittest.main()
