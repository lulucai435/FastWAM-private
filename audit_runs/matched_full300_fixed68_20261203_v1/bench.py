"""Measure dense FastWAM and fixed68 with identical compiled visual and text paths."""
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import torch

from legacy_runtime import GraphLoop, TimedLoop, adapt_infer, signature
from model_io import inputs, load_model
from runtime import ActionLoop
from video_policy import PrefillGraph, PromptCache

ROOT = Path(__file__).resolve().parent
COHORT = ROOT.parent / "corrected_budget_frontier_20261108_v1/COHORT.json"
BANK = ROOT.parent / "fixed68_all50_20261202_v1/bank/SCHEDULES.json"
ARMS = ("full300", "fixed68")
ROUNDS = 14


def write(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


class BoundedGraph(GraphLoop):
    """Retain one signature so variable prompt lengths cannot exhaust GPU memory."""
    def __call__(self, *args):
        if self.allow_capture and self.entries and signature(args) not in self.entries:
            torch.cuda.synchronize()
            self.entries.clear()
            gc.collect()
            torch.cuda.empty_cache()
        return super().__call__(*args)


@torch.inference_mode()
def main():
    out = ROOT / "attempts" / str(time.time_ns())
    out.mkdir(parents=True)
    states = json.loads(COHORT.read_text())
    by_id = {s["state_id"]: s for s in states["states"]}
    states = [by_id[i] for i in states["timing_state_ids"]]
    assert len(states) == len({s["task_name"] for s in states}) == 8
    record = json.loads(BANK.read_text())["by_budget"]["68"]
    mask = record["mask"]
    assert [step.count(False) for step in mask] == [30] + [1] * 8 + [30]
    assert hashlib.sha256(json.dumps(mask, separators=(",", ":")).encode()).hexdigest() == record["mask_sha256"]
    print("Loading same FastWAM checkpoint for both arms", flush=True)
    model, meta = load_model(out)
    meta["optimization_scope"] = "Compiled action loop and visual prefill with explicit graph replay; prompt cache"
    write(out / "runtime.json", meta)
    model.encode_prompt = PromptCache(model.encode_prompt)
    visual = PrefillGraph(model.mot.prefill_video_cache_tensor)
    visual.graph = BoundedGraph(visual.graph.loop)
    model.mot.prefill_video_cache_tensor = visual
    graphs = {name: BoundedGraph(ActionLoop(model, mask=None if name == "full300" else mask, compiled=True)) for name in ARMS}
    timers = {name: TimedLoop(graph) for name, graph in graphs.items()}
    infer = adapt_infer(model, timers["full300"])
    assert graphs["full300"].loop.variant == "full"
    assert graphs["fixed68"].loop.mask == tuple(map(tuple, mask))
    records = []
    for index, state in enumerate(states):
        print("Preparing", state["task_name"], flush=True)
        kwargs = inputs(state)
        all_graphs = [visual.graph, *graphs.values()]
        for graph in all_graphs:
            graph.allow_capture = True
        expected = {}
        diagnostics = {}
        for name in ARMS:
            model._audit_runner = timers[name]
            for _ in range(3):
                action = infer(**kwargs)["action"]
            expected[name] = action.detach().float().cpu().clone()
            assert torch.isfinite(expected[name]).all()
            if index == 0:
                model._audit_runner = ActionLoop(model, mask=None if name == "full300" else mask)
                reference = infer(**kwargs)["action"].detach().float().cpu()
                error = expected[name] - reference
                diagnostics[name] = {"rmse": error.square().mean().sqrt().item(), "max_abs": error.abs().max().item()}
        torch.cuda.synchronize()
        for graph in all_graphs:
            graph.allow_capture = False
        from torch._dynamo.utils import counters
        before = (model.encode_prompt.calls, counters["stats"]["unique_graphs"])
        samples = {name: {"plan_ms": [], "action_ms": []} for name in ARMS}
        for metric in ("plan_ms", "action_ms"):
            for r in range(ROUNDS):
                for name in (ARMS if (r + index) % 2 == 0 else ARMS[::-1]):
                    timer = timers[name]
                    model._audit_runner = timer
                    timer.enabled = metric == "action_ms"
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    action = infer(**kwargs)["action"]
                    torch.cuda.synchronize()
                    wall = (time.perf_counter() - start) * 1000
                    value = timer.elapsed_ms() if timer.enabled else wall
                    timer.enabled = False
                    assert torch.equal(action.detach().float().cpu(), expected[name])
                    samples[name][metric].append(value)
        assert before == (model.encode_prompt.calls, counters["stats"]["unique_graphs"])
        medians = {name: {m: statistics.median(v) for m, v in series.items()} for name, series in samples.items()}
        row = dict(task=state["task_name"], state_id=state["state_id"], input_sha256=state["observation_sha256"],
                   medians=medians, samples=samples, eager_diagnostic=diagnostics)
        write(out / f"state_{index}.json", row)
        records.append(row)
        print(state["task_name"], medians, flush=True)
    means = {name: {m: statistics.mean(r["medians"][name][m] for r in records) for m in ("plan_ms", "action_ms")} for name in ARMS}
    ratios = {m: means["full300"][m] / means["fixed68"][m] for m in means["full300"]}
    result = dict(states=len(records), rounds_per_state_per_metric=ROUNDS, gpu=meta["gpu_inventory"], attempt=str(out),
                  aggregation="Mean of per-state medians; ratio of means", mask_sha256=record["mask_sha256"],
                  means=means, speedup=ratios, rows=[{k:v for k,v in r.items() if k!="samples"} for r in records])
    write(out / "result.json", result)
    write(ROOT / "RESULT.json", result)
    print("COMPLETE", means, ratios, flush=True)


if __name__ == "__main__":
    main()
