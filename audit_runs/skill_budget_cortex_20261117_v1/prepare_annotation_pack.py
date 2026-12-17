"""Build outcome-hidden, past/current-only annotation material from saved inputs.

CPU only. Does not infer skills, generate actions, or inspect future observations.
The private source index must not be given to annotators with the visible folder.
"""
import hashlib
import html
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
CASES = ROOT.parent / "action_quality_gate_20261115_v1/CASES.json"
DEPLOY = ROOT.parent / "low97_rescue_20261112_v2/robotwin_root/policy/fastwam_policy/deploy_policy.py"
PACK = ROOT / "annotation_pack"
VISIBLE = PACK / "visible"
PRIVATE = PACK / "private_review"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def payload(data):
    return hashlib.sha256(data["input_image"].tobytes() + data["proprio"].tobytes()
                          + str(data["prompt"].item()).encode()).hexdigest()


def read_observation(path, expected_payload):
    # Never copy candidate actions, seeds, or future records to the visible pack.
    with np.load(path, allow_pickle=False) as z:
        d = {key: z[key].copy() for key in ("input_image", "proprio", "prompt")}
    assert payload(d) == expected_payload, (path, "observation payload mismatch")
    assert d["input_image"].shape == (1, 3, 384, 320)
    assert d["proprio"].shape == (1, 14)
    assert np.isfinite(d["input_image"]).all() and np.isfinite(d["proprio"]).all()
    assert d["input_image"].min() >= -1 and d["input_image"].max() <= 1
    return d


def render_image(data, path):
    # The native deploy path concatenates head 320x256 above two 160x128 wrists.
    # Input pixels were cast to model bf16 and mapped x*(2/255)-1. This is an
    # approximate display inversion, not recovery of the original uint8 frame.
    rgb = np.transpose(data["input_image"][0], (1, 2, 0))
    rgb = np.rint(np.clip((rgb + 1) * 127.5, 0, 255)).astype(np.uint8)
    Image.fromarray(rgb).save(path)
    assert Image.open(path).size == (320, 384)


def main():
    VISIBLE.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    rows = json.loads(CASES.read_text())["rows"]
    assert len(rows) == len({r["state_id"] for r in rows}) == 42
    # Deterministic permutation unrelated to the outcome or source list order.
    rows = sorted(rows, key=lambda r: hashlib.sha256(
        ("cortex-skill-annotation-v1:" + r["state_id"]).encode()).hexdigest())
    pins = {str(CASES): sha(CASES), str(DEPLOY): sha(DEPLOY)}
    records, private_records, cards = [], [], []
    availability = Counter()
    for number, case in enumerate(rows, 1):
        case_id = f"K{number:03d}"
        case_dir = VISIBLE / case_id
        case_dir.mkdir(exist_ok=True)
        plan_index = int(case["index"])
        low, high = case["low"], case["high"]
        assert low["plan_index"] == high["plan_index"] == plan_index
        episode_path = Path(low["episode_path"])
        assert sha(episode_path) == low["episode_sha256"]
        pins[str(episode_path)] = sha(episode_path)
        episode = json.loads(episode_path.read_text())
        current_path = Path(low["input_path"])
        high_path = Path(high["input_path"])
        assert sha(current_path) == low["input_sha256"]
        assert sha(high_path) == high["input_sha256"]
        current = read_observation(current_path, low["input_payload_sha256"])
        other = read_observation(high_path, high["input_payload_sha256"])
        assert all(np.array_equal(current[k], other[k]) for k in current)
        pins[str(high_path)] = sha(high_path)
        frames, evidence, frames_html = [], [], []
        for relative in (-2, -1, 0):
            selected = plan_index + relative
            assert selected <= plan_index
            path = current_path.parent / f"{selected:04d}.npz"
            name = "current" if relative == 0 else f"past_{abs(relative)}"
            label = "当前观测" if relative == 0 else f"此前第 {abs(relative)} 次规划时的观测"
            if selected < 0:
                frames.append({"relative_plan": relative, "availability": "before_episode_start"})
                availability["before_episode_start"] += 1
                frames_html.append(f"<figure><figcaption>{label}</figcaption><p>轨迹尚未开始</p></figure>")
                continue
            if not path.is_file():
                assert relative < 0, "Current observation is required"
                frames.append({"relative_plan": relative, "availability": "not_saved"})
                evidence.append({"relative_plan": relative, "plan_index0": selected,
                                 "availability": "not_saved", "source_expected": str(path)})
                availability["not_saved"] += 1
                frames_html.append(f"<figure><figcaption>{label}</figcaption><p>该历史观测未保存</p></figure>")
                continue
            plan = episode["plans"][selected]
            assert plan["planning_index"] == selected
            d = read_observation(path, plan["input_sha256"])
            assert str(d["prompt"].item()) == str(current["prompt"].item())
            digest = sha(path)
            pins[str(path)] = digest
            image_name = f"{name}.png"
            render_image(d, case_dir / image_name)
            frames.append({"relative_plan": relative, "availability": "present",
                           "image": f"{case_id}/{image_name}",
                           "proprio_normalized": d["proprio"][0].tolist()})
            evidence.append({"relative_plan": relative, "plan_index0": selected,
                             "source": str(path), "source_sha256": digest,
                             "input_payload_sha256": plan["input_sha256"],
                             "rendered_sha256": sha(case_dir / image_name)})
            availability["current" if relative == 0 else "past"] += 1
            frames_html.append(f'<figure><figcaption>{label}</figcaption><img loading="lazy" '
                               f'src="{case_id}/{image_name}" width="320" height="384"></figure>')
        record = {"case_id": case_id, "instruction": str(current["prompt"].item()),
                  "observations": frames,
                  "annotation": {"skill": None, "phase": None, "arm": None,
                                 "object": None, "confidence": None, "evidence": None,
                                 "simultaneous_skills": [], "unknown_reason": None}}
        records.append(record)
        write_json(case_dir / "case.json", record)
        private_records.append({"case_id": case_id, "state_id": case["state_id"],
                                "task": case["task"], "scene": case["scene"],
                                "plan_index0": plan_index, "first_plan": plan_index == 0,
                                "outcome": case["outcome"], "prefix_has_high": case["prefix_has_high"],
                                "source_episode": str(episode_path), "evidence": evidence})
        cards.append(f'<section id="{case_id}"><h2>{case_id}</h2><p>{html.escape(record["instruction"])}</p>'
                     + '<div class="frames">' + ''.join(frames_html) + '</div>'
                     + f'<p><a href="{case_id}/case.json">观测数值与空标注记录</a></p></section>')
    (VISIBLE / "annotations.blank.jsonl").write_text(''.join(
        json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    instructions = """本包只显示当前及此前两次规划时的观测，不显示候选动作、预算、结局或未来帧。
请先根据可见证据填写 skill / phase / arm / object / confidence / evidence；不能确定则填 unknown 并说明原因。
不要由任务目标、手爪开闭或专家程序直接猜当前技能；双手并行时记录 simultaneous_skills。
顶部是头部相机，底部左/右为左腕/右腕相机。图像从保存的模型输入近似还原，不能用于精确像素误差评估。
proprio_normalized 是原模型归一化输入，不是物理关节角；没有凭此推断实际抓持接触。
历史缺失没有用未来帧或别的轨迹代替。每条仅标当前时刻，不能用后续结果修正标签。
这是 outcome-hidden 开发材料；此前了解实验结果的研究者不属于真正独立盲态标注者。"""
    (VISIBLE / "README_ZH.txt").write_text(instructions + "\n")
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>技能阶段标注</title>'
    page += '<style>body{font:16px system-ui;max-width:1100px;margin:24px auto;padding:0 20px;line-height:1.6}'
    page += '.frames{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0;width:320px}section{border-top:1px solid #aaa;padding:16px 0}'
    page += 'img{max-width:100%;height:auto}figcaption{font-weight:bold}</style><h1>技能阶段标注：42 个当前状态</h1>'
    page += '<p>' + html.escape(instructions).replace('\n', '<br>') + '</p>'
    page += '<p><a href="annotations.blank.jsonl">下载空标注 JSONL</a></p>' + ''.join(cards) + '</html>'
    (VISIBLE / "index.html").write_text(page)
    write_json(PRIVATE / "SOURCE_INDEX.json", {"source_files": pins, "cases": private_records})
    (PRIVATE / "README_ZH.txt").write_text("本目录含结果与原始来源，仅用于标注锁定后的合并审计；不要随 visible 材料交给标注者。\n")
    # Catch direct metadata leakage. Task-language instructions remain visible by design.
    forbidden_keys = {"budget", "success", "outcome", "state_id", "source_episode", "source", "scene", "task"}
    def check_keys(v):
        if isinstance(v, dict):
            assert not (forbidden_keys & set(v))
            for child in v.values(): check_keys(child)
        elif isinstance(v, list):
            for child in v: check_keys(child)
    check_keys(records)
    assert len(records) == len({r["case_id"] for r in records}) == 42
    for r in records:
        assert len([f for f in r["observations"] if f["relative_plan"] == 0 and f["availability"] == "present"]) == 1
        assert all(f["relative_plan"] <= 0 for f in r["observations"])
    status = {"status": "prepared_unannotated", "cases": len(records),
              "availability": dict(availability), "source_files_verified": len(pins),
              "current_low_high_observations_exactly_equal": 42,
              "visible_contains_future_observations": False,
              "visible_contains_candidate_actions": False,
              "visible_contains_outcome_or_budget_fields": False,
              "automatic_skill_labels": 0, "gpu_inferences": 0,
              "scope": "outcome-hidden development material; not an independently blinded experiment",
              "image_display": "Approximate inverse of saved bf16-normalized model input; native head/top and wrists/bottom layout",
              "visible_index": str(VISIBLE / "index.html"),
              "private_source_index": str(PRIVATE / "SOURCE_INDEX.json"),
              "script_sha256": sha(Path(__file__))}
    write_json(ROOT / "PACK_STATUS.json", status)
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
