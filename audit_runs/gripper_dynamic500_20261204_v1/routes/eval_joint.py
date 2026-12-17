"""Use the existing frozen paired evaluator with this directory's ACS policy adapter."""
import runpy
from common import BAC
runpy.run_path(str(BAC/'eval_paired.py'),run_name='__main__')
