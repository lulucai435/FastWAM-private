"""Prepare one shared H32/H64 runtime from a frozen snapshot and verified assets.

No GPU is allocated or evaluation launched. Raw archives/extractions are retained;
only a private embodiment copy receives the vendored installer's path expansion.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(source, asset_root, overlay):
    source_manifest = json.loads((source / "SOURCE_MANIFEST.json").read_text())
    for entry in source_manifest["files"]:
        assert sha256(source / entry["path"]) == entry["sha256"], entry["path"]
    extraction = json.loads((asset_root / "simulator_extraction.json").read_text())
    assert extraction["status"] == "extracted"
    extracted = Path(extraction["directory"])
    downloads = json.loads((asset_root / "simulator_download_manifest.json").read_text())
    assert downloads["status"] == "downloads_verified_not_extracted"
    assert downloads["sources"][0]["revision"] == "3dc3b798668feb99ac61cc9086d84cbcc3d79186"
    patches = json.loads((overlay / "ROBOTWIN_SETUP_PATCHES.json").read_text())
    for entry in patches["patches"]:
        assert sha256(overlay / entry["path"]) == entry["after_sha256"], entry["path"]
    robotwin = source / "third_party/RoboTwin"
    assert (robotwin / "script/eval_policy.py").is_file()
    assert sha256(robotwin / "script/_install.sh") == patches["installer_sha256"]
    assets = robotwin / "assets"
    assets.mkdir(exist_ok=True)
    for name in ("background_texture", "objects", "embodiments"):
        target = assets / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to replace existing runtime asset: {target}")
    # Templates will be expanded in this private copy, leaving the verified raw
    # extraction available for independent future runtime construction.
    shutil.copytree(extracted / "embodiments", assets / "embodiments")
    for name in ("background_texture", "objects"):
        (assets / name).symlink_to(extracted / name, target_is_directory=True)
    subprocess.run([sys.executable, "script/update_embodiment_config_path.py"], cwd=robotwin, check=True)
    templates = sorted((assets / "embodiments").rglob("*_tmp.yml"))
    assert templates, "No official embodiment templates found"
    expanded = []
    for template in templates:
        output = template.with_name(template.name.replace("_tmp.yml", ".yml"))
        expected = template.read_text().replace("${ASSETS_PATH}", str(robotwin)).replace("$ASSETS_PATH", str(robotwin))
        assert output.read_text() == expected, template
        expanded.append({"path": str(output.relative_to(source)), "sha256": sha256(output)})
    (robotwin / "policy").mkdir(exist_ok=True)
    policy = robotwin / "policy/fastwam_policy"
    if policy.exists() or policy.is_symlink():
        raise FileExistsError(policy)
    policy.symlink_to(source / "experiments/robotwin/fastwam_policy", target_is_directory=True)
    result = {"status": "prepared_gpu_render_and_rollout_unverified", "source": str(source),
              "source_content_sha256": source_manifest["content_sha256"], "robotwin_root": str(robotwin),
              "asset_extraction": extraction, "dependency_overlay": str(overlay),
              "dependency_patch_manifest_sha256": sha256(overlay / "ROBOTWIN_SETUP_PATCHES.json"),
              "expanded_embodiment_configs": expanded,
              "evaluation_arms": ["released H32 E24 N10 sigma5", "trained H64 E24 N10 sigma5"],
              "gpu_jobs_submitted": 0}
    with (source / "ROBOTWIN_RUNTIME_MANIFEST.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "source": str(source), "expanded_configs": len(expanded)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.assets.resolve(), args.overlay.resolve())
