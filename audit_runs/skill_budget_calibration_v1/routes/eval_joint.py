"""Run the frozen evaluator with the skill-budget adapters on the import path."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "../../gripper_dynamic500_20261204_v1/routes/eval_joint.py"), run_name="__main__")
