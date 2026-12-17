"""Materialize policy-conditioned control labels after all paired rollouts finish."""
import importlib.util
from common import ROOT

path = ROOT.parent / 'control_value_labels_20261110_v1/build.py'
spec = importlib.util.spec_from_file_location('control_label_builder', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.build(ROOT, ROOT / 'labels')
