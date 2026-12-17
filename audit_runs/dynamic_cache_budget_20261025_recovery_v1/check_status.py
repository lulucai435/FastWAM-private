import importlib.util
from recovery import ROOT,SOURCE


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('prior_status',SOURCE/'status.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.ROOT=ROOT
    mod.main()
