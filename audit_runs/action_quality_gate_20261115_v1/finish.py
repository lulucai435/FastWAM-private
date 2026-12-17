"""Summarize collection costs and record completion without choosing a model."""
import statistics
from quality_common import ROOT, read, write, sha


def main():
    collected = read(ROOT / 'features/COMPLETE.json')
    results = read(ROOT / 'results/RESULTS.json')
    cases = read(ROOT / 'CASES.json')['rows']
    assert results['states'] == collected['states'] == len(cases)
    profiles, errors = [], []
    for row in cases:
        folder = ROOT / 'features' / row['state_id']
        receipt = read(folder / 'COMPLETE.json')
        assert receipt['native_eager_exact'] == {'97': True, '165': True}
        metadata = read(folder / 'METADATA.json')
        if metadata['profile']:
            profiles.append(metadata['profile'])
        errors.extend(metadata['source_action_replay'].values())
    summary = dict(states=len(cases), candidate_actions=len(errors),
        native_split_whole_eager_exact=True,
        source_action_exact_count=sum(e['exact'] for e in errors),
        source_replay_max_rmse=max(e['rmse'] for e in errors),
        source_replay_max_abs=max(e['max_abs'] for e in errors),
        primary_labels_remain_bound_to_recorded_source_actions=True,
        timing_states=len(profiles),
        timing_scope=profiles[0]['scope'] if profiles else None,
        mean_low_pool_overhead_ms=statistics.mean(p['low_pool_overhead_ms'] for p in profiles) if profiles else None,
        mean_pair_pool_overhead_ms=statistics.mean(p['pair_pool_overhead_ms'] for p in profiles) if profiles else None,
        mean_path_wall_ms={key:statistics.mean(p['means_ms'][key] for p in profiles)
                          for key in profiles[0]['means_ms']} if profiles else {},
        fresh_calls=dict(low=97, high_direct=165, low_then_high=232),
        classifier_latency_measured=False,
        full_rollout_speed_or_sr_measured=False)
    write(ROOT / 'results/COLLECTION_SUMMARY.json', summary)
    write(ROOT / 'jobs/COMPLETE.json', dict(status='offline_feasibility_complete',
        states=len(cases), models=len(results['models']), new_rollouts=0,
        manifest_sha256=sha(ROOT / 'MANIFEST.json'),
        results_sha256=sha(ROOT / 'results/RESULTS.json'),
        collection_summary_sha256=sha(ROOT / 'results/COLLECTION_SUMMARY.json')))
    print('QUALITY_EXPERIMENT_COMPLETE', len(cases), len(results['models']), flush=True)


if __name__ == '__main__':
    main()
