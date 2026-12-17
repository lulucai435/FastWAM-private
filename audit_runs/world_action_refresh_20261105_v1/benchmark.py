"""Small synthetic kernel/10-call sequence benchmark; no model/SR claim."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import torch
import partition_attention as pa

ROOT = Path(__file__).resolve().parent


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def err(out, ref):
    d = out.double() - ref.double()
    return dict(rmse=float(d.square().mean().sqrt()), max_abs=float(d.abs().max()),
                relative_l2=float(d.norm() / ref.double().norm().clamp_min(1e-20)))


def summary(x):
    x = sorted(x)
    return dict(median=statistics.median(x), minimum=x[0], maximum=x[-1],
                samples=x, units='ms per 10-step single-layer attention sequence')


def time_fn(fn, repeats=50, rounds=7):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    event, wall = [], []
    for _ in range(rounds):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        event.append(start.elapsed_time(end) / repeats)
        # This is per-request synchronous wall; separate from event batch.
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - t) * 1000)
    return dict(cuda_event_batch=summary(event), synchronous_wall=summary(wall))


def make_args(nv, seed=20261105):
    g = torch.Generator(device='cuda').manual_seed(seed + nv)
    def draw(shape):
        return torch.randn(shape, device='cuda', dtype=torch.float32, generator=g)
    # Synthetic correlated trajectories, not real model activations or action errors.
    q0, k0, v0 = [draw((1, 32, 3072)) for _ in range(3)]
    q = torch.stack([q0 + .05 * t * draw(q0.shape) for t in range(10)]).bfloat16()
    ak = torch.stack([k0 + .05 * t * draw(k0.shape) for t in range(10)]).bfloat16()
    av = torch.stack([v0 + .05 * t * draw(v0.shape) for t in range(10)]).bfloat16()
    wk, wv = [draw((1, nv, 3072)).bfloat16() for _ in range(2)]
    mask = torch.ones(32, nv + 32, dtype=torch.bool, device='cuda')
    assert bool(mask.all()), 'Flash branch path is only valid for all-visible attention'
    return q, wk, wv, ak, av, mask


@torch.inference_mode()
def run(out, compile_merge=True):
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    schema = str(torch.ops.aten._scaled_dot_product_flash_attention.default._schema)
    assert 'logsumexp' in schema, schema
    manifest = ROOT / 'MANIFEST.json'
    # If sealed by submitting parent, fail closed on all runner source changes.
    if manifest.exists():
        sealed = json.loads(manifest.read_text())
        for name, digest in sealed['files'].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(started=time.time(), torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), schema=schema,
        gpu_inventory=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total',
                                             '--format=csv,noheader'], text=True).strip(),
        pid=os.getpid(), merge_compiled=compile_merge,
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       (ROOT/'benchmark.py', ROOT/'partition_attention.py', ROOT/'PROTOCOL.json')},
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None,
        scope='Synthetic BF16 10-step attention sequence, one layer; excludes projections, FFN, model, SR',
        limitation='CUDA Graph captured whole sequence. Only merge is torch.compile fused; not whole-model compilation. Fixed arm order can be thermally biased; marginal 5% differences require interleaved repeat.')
    dump(out/'RUNTIME.json', meta)
    if compile_merge:
        pa.merge = torch.compile(pa.merge, fullgraph=True, dynamic=False,
                                  options={'triton.cudagraphs': False})
    rows = []
    for nv in (120, 480):
        args = make_args(nv)
        for interval in (2, 4):
            refresh = tuple(t % interval == 0 for t in range(10))
            native = pa.AttentionSequence('native_joint', refresh)(*args)
            no_mask = pa.AttentionSequence('joint_no_mask', refresh)(*args)
            fresh = pa.AttentionSequence('fresh_split', refresh)(*args)
            split_gate = err(fresh, native)
            unmask_gate = err(no_mask, native)
            # FP32 explicit reference is independent of both fused attention paths.
            fp32_args = tuple(x.float() if x.dtype != torch.bool else x for x in args)
            reference = pa.AttentionSequence('fresh_split', refresh, backend='reference')(*fp32_args)
            native_reference, split_reference = err(native, reference), err(fresh, reference)
            assert split_gate['relative_l2'] < .01 and split_gate['max_abs'] < .05, split_gate
            assert unmask_gate['relative_l2'] < .01 and unmask_gate['max_abs'] < .05, unmask_gate
            assert native_reference['relative_l2'] < .01 and split_reference['relative_l2'] < .01
            for mode in ('native_joint', 'joint_no_mask', 'fresh_split', 'world_cache', 'attention_cache'):
                counted = pa.AttentionSequence(mode, refresh, count=True)
                observed = counted(*args)
                expected_counts = ({'joint':10} if mode in ('native_joint','joint_no_mask') else
                    {'world':10,'action':10} if mode == 'fresh_split' else
                    {'world':sum(refresh),'action':10,'world_cache_hit':10-sum(refresh)} if mode == 'world_cache' else
                    {'joint':sum(refresh),'attention_cache_hit':10-sum(refresh)})
                assert counted.counts == expected_counts, (counted.counts, expected_counts)
                loop = pa.AttentionSequence(mode, refresh)
                call = lambda: loop(*args)
                eager = call()
                assert torch.equal(eager, observed)
                assert torch.equal(eager, call()), 'Per-invocation cache must reset'
                eager_timing = time_fn(call, repeats=10)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        call()
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                captured_at = time.perf_counter()
                with torch.cuda.graph(graph, stream=stream):
                    static_out = call()
                torch.cuda.synchronize()
                capture_seconds = time.perf_counter() - captured_at
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(static_out, eager), 'Graph versus eager mismatch'
                graph_timing = time_fn(graph.replay)
                row = dict(world_tokens=nv, query_tokens=32, action_tokens=32, heads=24, head_dim=128,
                    interval=interval, refresh=list(refresh), mode=mode, counts=expected_counts,
                    fresh_split_gate=split_gate, unmask_gate=unmask_gate,
                    native_vs_fp32=native_reference, split_vs_fp32=split_reference,
                    synthetic_attention_difference=err(eager, native),
                    eager=eager_timing, cuda_graph=graph_timing,
                    graph_capture_seconds=capture_seconds, graph_count=1,
                    graph_eager_exact=True, cache_reset_exact=True)
                rows.append(row)
                dump(out/'RESULTS.json', dict(runtime=meta, rows=rows, complete=False))
                print('ARM', nv, interval, mode, 'graph_ms',
                      graph_timing['cuda_event_batch']['median'], flush=True)
                del graph, static_out, loop, counted
    dump(out/'RESULTS.json', dict(runtime=meta, rows=rows, complete=True, finished=time.time()))
    lines = ['# 世界读取缓存：实际省计算的最小内核验证', '',
        '合成相关 Q/K/V，BF16；一层10步attention。数字不是动作RMSE、SR或整模型加速。',
        '原生路径保留全True mask及KV拼接；无mask联合计算作为额外的精确优化对照。',
        'fresh split和缓存分支使用PyTorch原生FlashAttention的LSE，缓存命中不运行world分支。',
        '表中为整个10步序列CUDA Graph测量；merge编译融合，非完整模型编译。固定臂顺序可能受温度影响，5%左右边界差异须交错复测。', '',
        '| world tokens | 刷新间隔 | 分支 | world / action / joint 实算 | graph event ms | 同步wall ms | 相对原生event降幅 |',
        '|---:|---:|---|---|---:|---:|---:|']
    for row in rows:
        base = next(r for r in rows if r['world_tokens']==row['world_tokens'] and
                    r['interval']==row['interval'] and r['mode']=='native_joint')
        event = row['cuda_graph']['cuda_event_batch']['median']
        wall = row['cuda_graph']['synchronous_wall']['median']
        gain = 1-event/base['cuda_graph']['cuda_event_batch']['median']
        c=row['counts']
        lines.append(f"| {row['world_tokens']} | {row['interval']} | {row['mode']} | "
                     f"{c.get('world',0)} / {c.get('action',0)} / {c.get('joint',0)} | {event:.5f} | {wall:.5f} | {gain:.2%} |")
    lines += ['', '120 tokens对应当前单观测RoboTwin配置；480仅是规模敏感性对照。',
        '若world_cache未优于精确joint_no_mask，先停止整模型扩展；不能用弱mask基线解释缓存贡献。',
        '若内核有益，下一阶段必须纳入投影、FFN、文本/本体cross-attention和video prefill，再测模型wall及真实状态误差。']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    dump(out/'COMPLETE.json', dict(completed=time.time(), rows=len(rows),
        results_sha256=hashlib.sha256((out/'RESULTS.json').read_bytes()).hexdigest(),
        report_sha256=hashlib.sha256((out/'REPORT_ZH.md').read_bytes()).hexdigest()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--no-compile-merge', action='store_true')
    a=p.parse_args()
    try:
        run(a.output, not a.no_compile_merge)
    except BaseException as exc:
        if a.output.is_dir():
            dump(a.output/'FAILED.json', dict(time=time.time(), error=repr(exc)))
        raise


if __name__=='__main__':
    main()
