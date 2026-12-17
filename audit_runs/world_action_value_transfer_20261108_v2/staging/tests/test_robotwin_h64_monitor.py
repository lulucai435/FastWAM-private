import ast
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from monitor_robotwin_h64_finetune import training_progress


def test_empty_and_finite_progress(tmp_path):
    assert training_progress(tmp_path)["last_step"] == 0
    (tmp_path / "train_console.log").write_text("epoch=0 step=1/100 loss=0.4\nepoch=0 step=2/100 loss=0.2")
    result = training_progress(tmp_path)
    assert result["last_step"] == 2 and result["recent_steps"][-1]["loss"] == 0.2


@pytest.mark.parametrize("text", ["epoch=0 step=2/100 loss=0.2", "epoch=0 step=1/100 loss=nan",
                                  "epoch=0 step=1/99 loss=0.2",
                                  "epoch=0 step=1/100 loss=0.2\nepoch=0 step=1/100 loss=0.1"])
def test_reject_bad_progress(tmp_path, text):
    (tmp_path / "train_console.log").write_text(text)
    with pytest.raises(ValueError):
        training_progress(tmp_path)


def test_only_read_only_sco_commands():
    tree = ast.parse((ROOT / "scripts/monitor_robotwin_h64_finetune.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sco"]
    assert len(calls) == 2
    assert {tuple(ast.literal_eval(x) for x in n.args[0].elts[:3]) for n in calls} == {
        ("acp", "jobs", "describe"), ("acp", "jobs", "list")}
