"""Independent, stdlib-only review of the completed attention microbenchmark."""
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'world_action_refresh_20261105_v1'
RUN = SOURCE / 'attempts/attempt1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(name, value):
    (ROOT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def main():
    result = json.loads((RUN/'RESULTS.json').read_text())
    receipt = json.loads((RUN/'COMPLETE.json').read_text())
    manifest = json.loads((SOURCE/'MANIFEST.json').read_text())
    assert result['complete'] and len(result['rows']) == receipt['rows'] == 20
    assert sha(RUN/'RESULTS.json') == receipt['results_sha256']
    assert sha(RUN/'REPORT_ZH.md') == receipt['report_sha256']
    assert sha(SOURCE/'MANIFEST.json') == result['runtime']['manifest_sha256']
    for path, digest in manifest['files'].items():
        assert sha(path) == digest, path
    for name, digest in result['runtime']['source_sha256'].items():
        assert sha(SOURCE/name) == digest, name
    assert (SOURCE/'jobs/attempt1/exit_code.txt').read_text().strip() == '0'
    modes = {'native_joint','joint_no_mask','fresh_split','world_cache','attention_cache'}
    combinations = {(n, i, m) for n in (120,480) for i in (2,4) for m in modes}
    assert {(r['world_tokens'], r['interval'], r['mode']) for r in result['rows']} == combinations
    timing_spreads = []
    for row in result['rows']:
        assert row['graph_eager_exact'] and row['cache_reset_exact']
        assert (row['query_tokens'],row['action_tokens'],row['heads'],row['head_dim']) == (32,32,24,128)
        fresh = sum(row['refresh']); hits = 10-fresh
        expected = ({'joint':10} if row['mode'] in ('native_joint','joint_no_mask') else
                    {'world':10,'action':10} if row['mode']=='fresh_split' else
                    {'world':fresh,'action':10,'world_cache_hit':hits} if row['mode']=='world_cache' else
                    {'joint':fresh,'attention_cache_hit':hits})
        assert row['counts'] == expected
        for name in ('fresh_split_gate','unmask_gate'):
            assert row[name]['relative_l2'] < .01 and row[name]['max_abs'] < .05
        for name in ('native_vs_fp32','split_vs_fp32'):
            assert row[name]['relative_l2'] < .01
        spreads = {}
        for timing in ('eager','cuda_graph'):
            for measure in ('cuda_event_batch','synchronous_wall'):
                value = row[timing][measure]; samples = value['samples']
                assert len(samples)==7 and all(s>0 for s in samples)
                assert statistics.median(samples) == value['median']
                assert min(samples) == value['minimum'] and max(samples) == value['maximum']
                spreads[f'{timing}/{measure}'] = (max(samples)-min(samples))/value['median']
        timing_spreads.append(dict(world_tokens=row['world_tokens'], interval=row['interval'],
                                   mode=row['mode'], relative_full_ranges=spreads))
    comparisons = []
    for tokens in (120,480):
        for interval in (2,4):
            rows = {r['mode']:r for r in result['rows'] if r['world_tokens']==tokens and r['interval']==interval}
            for mode, baseline in (('joint_no_mask','native_joint'),('fresh_split','joint_no_mask'),
                                   ('world_cache','joint_no_mask'),('attention_cache','joint_no_mask')):
                stats = {}
                for measure in ('cuda_event_batch','synchronous_wall'):
                    a,b = [rows[m]['cuda_graph'][measure]['median'] for m in (mode,baseline)]
                    stats[measure] = dict(baseline_ms=b, candidate_ms=a,
                                         latency_reduction_fraction=1-a/b, speedup_factor=b/a)
                comparisons.append(dict(world_tokens=tokens,interval=interval,mode=mode,baseline=baseline,**stats))
    sources = {str(p):sha(p) for p in (RUN/'RESULTS.json',RUN/'COMPLETE.json',
               RUN/'REPORT_ZH.md',SOURCE/'MANIFEST.json',Path(__file__))}
    audit = dict(status='verified_completed',job='pt-1iu7fafn',runtime=result['runtime'],
        source_manifest_entries=len(manifest['files']), verified_rows=20,
        elapsed_runner_seconds=result['finished']-result['runtime']['started'],
        comparisons=comparisons,timing_spreads=timing_spreads,
        largest_fresh_split_relative_l2=max(r['fresh_split_gate']['relative_l2'] for r in result['rows']),
        largest_fresh_split_max_abs=max(r['fresh_split_gate']['max_abs'] for r in result['rows']),
        source_sha256=sources,
        limitations=['Synthetic attention, no action RMSE or SR.',
          'One device/attempt, fixed arm order, 7 timing samples are not independent hardware replicates.',
          'No-mask is mathematically equivalent for all-visible masks but BF16 results are not bitwise identical.',
          'attention_cache uses masked native path and is not the strongest whole-attention-cache control.',
          'Only merge is compiled; complete attention sequence is CUDA Graph captured; not compiled whole model.'])
    write('AUDIT.json',audit)
    dataset_path=ROOT.parent/'dynamic_budget_value_20261103_v1/development_dataset/DATASET.json'
    metadata=json.loads(dataset_path.read_text()); seen=set(); cohort=[]
    for state in metadata['states']:
        if state['task_name'] not in seen:
            seen.add(state['task_name'])
            cohort.append({k:state[k] for k in ('state_id','id','task_name','task_index','episode_index','frame_index','file')})
        if len(cohort)==8:
            break
    proposal=dict(status='design_only_not_submitted', purpose='Whole-model mechanism and latency screening; no predictor or SR expansion',
        cohort_selection='First state of each of the first eight distinct tasks in frozen development metadata order; no error label selection.',
        cohort=cohort,metadata_sha256=sha(dataset_path),
        primary_arms=['native_joint_full','joint_no_mask_full','world_cache_interval2_terminal_fresh','world_cache_interval4_terminal_fresh'],
        refresh_steps_zero_based={'interval2':[0,2,4,6,8,9], 'interval4':[0,4,8,9]},
        rationale='Final step stays fresh because earlier repair experiments identified terminal sensitivity. This differs from the microbenchmark, so do not transfer its exact speedup.',
        fresh_split_gate='Run fresh split at a separate gate state before approximate arms; preserve existing model numeric gate thresholds and record action RMSE8/RMSE32/maxabs.',
        stages=['First prove all-visible no-mask joint end-to-end numerical behavior and latency as an independent exact-execution optimization.',
                'Then compare actual world_cache interval2/4 against that stronger same-run baseline. Fresh split is a separate preflight gate.'],
        reference_arms=['global50 frozen whole-layer residual schedule','exchange1 frozen138 whole-layer residual schedule'],
        references='Run full/global50/exchange on the same device and states, rather than borrowing timing from old hardware. Four primary mechanism arms plus two deployment reference arms; no new schedules or predictors.',
        whole_layer_policy='Primary mechanism arms keep all layer projections/context/FFN fresh to isolate attention. Existing global50/exchange references use their original residual runtime.',
        reuse_runtime={'model_io':'action_residual_acs_20261019_v1/model_io.py: load_model, inputs',
          'input_capture':'world_read_diagnostic_20261020_v1/run_diagnostic.py: Capture + legacy_runtime.adapt_infer provides latents/context/context_mask/vk/vv/mask/ts/ds',
          'attention_insertion':'action_residual_acs_20261019_v1/runtime.py: ActionLoop.make_step; preserve mot._build_expert_attention_io and mot._apply_expert_post_block_tensor around attention',
          'kernels':'world_action_refresh_20261105_v1/partition_attention.py: flash_branch and merge, pinned as a source dependency',
          'non_reusable_for_speed':'world_read_diagnostic ProbeLoop always computes native attention before perturbation; it is only an algebra/order reference, not the accelerated implementation'},
        implementation_risks=['No-mask path only if every current action attention entry is visible; validate once before capture and never silently drop a nontrivial mask.',
          'World output and LSE caches must be per layer and reset per planning invocation; world KV freshness also follows the native per-observation prefill.',
          'Carry cached tensors explicitly through compiled step closures with stable shapes/addresses; step0 always refreshes before any reuse. Preserve scheduler deltas, casts and gate order.',
          'Measure prefill/input staging/cache reset/merge overhead in end-to-end wall; do not multiply single-layer microbenchmark timing by30 as a model estimate.',
          'Private aten FlashAttention schema is version-sensitive; keep pinned image/PyTorch and fail closed on gate/schema mismatch.'],
        timing='Same model/noise/state, frozen masks, compiled + CUDA Graph. Interleave arm order across 7 rounds. Report full action loop and observation-to-action wall including video prefill; initialization separately.',
        outputs='RMSE8/RMSE32 versus native, per-state all arms, actual branch counts, peak memory, median/P95 latency, numeric-floor no-mask comparison.',
        continue_if='World-cache improves full action-loop wall over exact no-mask baseline with acceptable per-state action error. Position it against same-device G50/exchange error-wall references before extending; a later matched-wall no-mask whole-attention-cache control remains needed for a component-specific paper claim.',
        stop_if='No material full-model wall gain, large action-error outliers, or no plausible benefit relative to established G50/exchange tradeoffs; do not expand merely because the kernel was faster.')
    write('NEXT_SMALL_EXPERIMENT.json',proposal)
    lines=['# 世界读取微基准独立复核（2026-11-07）','',
        '作业 pt-1iu7fafn 已成功完成。H100 80GB，PyTorch 2.7.1+cu128；20个组合全部通过数值门禁、实际分支调用计数、CUDA Graph/eager逐位一致及缓存重置检查。17项封存来源与结果/报告哈希均核验，worker退出码0。', '',
        '当前120世界token配置下，应以去掉全True mask的精确联合计算为强基线。下表时延是单层10步attention序列，不是整模型。', '',
        '| world刷新间隔 | 精确联合event ms | world缓存event ms | event时延下降 | 同步wall时延下降 |',
        '|---:|---:|---:|---:|---:|']
    for c in comparisons:
        if c['world_tokens']==120 and c['mode']=='world_cache':
            e,w=c['cuda_event_batch'],c['synchronous_wall']
            lines.append(f"| {c['interval']} | {e['baseline_ms']:.5f} | {e['candidate_ms']:.5f} | {e['latency_reduction_fraction']:.2%} | {w['latency_reduction_fraction']:.2%} |")
    lines += ['',
        'world缓存相对强基线仍有约11%/21%的attention event收益，已经通过原先的停止门槛，值得做小规模整模型筛查。仅去掉全True mask本身就让attention event下降约31.6%；这部分属于精确执行优化，不能算成缓存贡献。', '',
        'fresh split在120 tokens上比no-mask联合计算慢约12.8%–13.1%，说明拆分有成本，world缓存的收益来自跳过部分world分支后覆盖该成本。完整attention缓存更快，但它的合成误差不同，且本次仍使用带mask的路径，尚不能作为最强缓存对照。', '',
        '数学等价不等于BF16逐位等价：no-mask与native存在小数值差异，fresh split相对native最大relative L2约0.0030，均通过事先设置的1%门禁。缓存后的合成attention relative L2约0.218/0.231，不能据此推断真实动作质量好或坏。', '',
        '7次graph event样本波动小，120tokens world_cache的全距/中位数约0.04%–0.05%；这只能说明本次计时稳定，不能排除固定臂顺序、温度、频率或单卡单次实验的偏差。不得据此给出泛化置信区间。', '',
        '当前尚未验证投影、FFN、上下文注意力、video prefill、完整模型编译后的速度，也没有新的动作RMSE或SR。世界QK/PV仅占所列核心FLOPs约3.37%，但内核调度/访存使FLOPs份额不等于时延份额。', '',
        '下一步分两层：先验证整模型精确no-mask联合计算的数值行为与wall；再比较world缓存间隔2/4相对这个强基线的增量收益。用8个已有development状态，4个主臂为原生full、no-mask full、world缓存2、world缓存4；fresh split作为单独门禁。额外在同机同状态跑global50和exchange两个已有部署参考，不能借旧硬件的速度。', '',
        '保留末步fresh：间隔2为[0,2,4,6,8,9]，间隔4为[0,4,8,9]。在完整模型中交错测量wall、前8/全部32动作误差。刷新表与当前微基准不同，不能直接搬用其加速数字。该筛查先隔离attention机制，其他层运算保持fresh；它不会自动成为global50的替代方法。若有效，之后还需同wall的no-mask整attention缓存对照，并验证能否与global50/exchange共同使用。', '',
        '可复用已有model_io加载和legacy_runtime.adapt_infer输入捕获，在frozen ActionLoop.make_step的原attention位置替换真实分支，保留前后投影、门控、FFN和scheduler次序。旧ProbeLoop先计算完整native再替换，不能作为速度实现。逐层缓存必须每次planning reset，CUDA Graph输入/缓存地址固定，全True mask条件显式检查。详细入口、风险与8个明确状态见 NEXT_SMALL_EXPERIMENT.json。', '',
        '复核脚本：`python audit_runs/world_action_refresh_20261107_review_v1/audit.py`。完整数据见 AUDIT.json。','']
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(lines))
    print(json.dumps(dict(status=audit['status'],verified_rows=20,proposal_states=len(cohort)),ensure_ascii=False))


if __name__=='__main__':
    main()
