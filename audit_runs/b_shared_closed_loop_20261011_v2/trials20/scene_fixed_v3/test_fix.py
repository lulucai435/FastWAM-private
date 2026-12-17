import ast,copy,types,unittest
from protocol import ROOT,excluded,excluded_pair,partitions
class FixChecks(unittest.TestCase):
 def test_real_function_defaults_and_caller_bounds_survive_history(self):
  tree=ast.parse((ROOT/'robotwin_root/envs/_base_task.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Base_Task');fun=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_cluttered_table')
  # Execute actual method's early-return path: mutations run before the clean-background check.
  module=ast.fix_missing_locations(ast.Module(body=[fun],type_ignores=[]));ns={'np':types.SimpleNamespace(random=types.SimpleNamespace(rand=lambda:0.0))};exec(compile(module,'real_method','exec'),ns)
  f=ns['get_cluttered_table'];env=types.SimpleNamespace(table_xy_bias=[.3,.1],clean_background_rate=1)
  before=copy.deepcopy(f.__defaults__)
  for _ in range(25):f(env)
  self.assertEqual(f.__defaults__,before)
  x=[-.59,.59];y=[-.34,.34];f(env,xlim=x,ylim=y);self.assertEqual(x,[-.59,.59]);self.assertEqual(y,[-.34,.34])
 def test_exact_exclusions(self):
  self.assertTrue(excluded('Full','dump_bin_bigbin','demo_randomized',0))
  self.assertTrue(excluded('B_shared_25','put_bottles_dustbin','demo_randomized',19))
  self.assertFalse(excluded('Full','dump_bin_bigbin','demo_clean',0))
  self.assertTrue(excluded('Full','click_bell','demo_randomized',4))
  self.assertFalse(excluded('B_shared_50','click_bell','demo_randomized',4))
  self.assertFalse(excluded_pair('click_bell','demo_randomized'))
 def test_disjoint_task_coverage(self):
  tasks=list(range(50));a=partitions(tasks,0);b=partitions(tasks,1)
  self.assertEqual(sorted(a+b),tasks);self.assertFalse(set(a)&set(b))
if __name__=='__main__':unittest.main()
