from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from snapshot_refinement_source import include_source


def test_robotwin_inclusion_is_explicit_and_scoped():
    vendor = "third_party/RoboTwin/script/eval_policy.py"
    assert not include_source(vendor)
    assert include_source(vendor, include_robotwin=True)
    assert include_source("third_party/RoboTwin/task_config/demo_clean.yml", True)
    for path in ("third_party/other/code.py", "data/model.pt", ".env", ".sco/config.json"):
        assert not include_source(path, True)
    for path in ("scripts/train.py", "src/fastwam/runtime.py", "configs/train.yaml"):
        assert include_source(path) and include_source(path, True)
