from pathlib import Path
import sys

from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.robotwin.audit_h64_prior import compose_audit_config


def test_standalone_config_resolves_and_saves_without_hydra_runtime(tmp_path):
    assert not HydraConfig.initialized()
    cfg = compose_audit_config(ROOT, tmp_path / "dataset", tmp_path / "stats.json",
                               tmp_path / "step_000100.pt", tmp_path / "audit")
    output = tmp_path / "config.yaml"
    OmegaConf.save(cfg, output, resolve=True)
    saved = OmegaConf.load(output)
    assert saved.EVALUATION.output_dir == str(tmp_path / "audit")
    assert saved.ckpt == str(tmp_path / "step_000100.pt")
    assert saved.data.val.dataset_dirs == [str(tmp_path / "dataset")]
    assert saved.data.val.num_frames == 65
    assert not saved.data.val.use_text_embed_cache
    assert saved.EVALUATION.action_horizon == 64
    assert saved.EVALUATION.replan_steps == 24
    assert saved.EVALUATION.num_inference_steps == 10
    assert saved.EVALUATION.sigma_shift == 5.0
    assert not HydraConfig.initialized()
