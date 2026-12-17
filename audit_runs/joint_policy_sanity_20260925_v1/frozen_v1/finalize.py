import argparse
import json
from pathlib import Path

from preflight import sha, save
from summarize import summarize, render


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    rows, runtimes = [], []
    for method in ('baseline', 'joint'):
        root = args.output / method
        manifest = json.loads((root / 'COMPLETE.json').read_text())
        assert sha(root / 'runtime.json') == manifest['runtime_sha256']
        runtime = json.loads((root / 'runtime.json').read_text())
        assert runtime['inputs_sha256'] == sha(here / 'MATCHED_INPUTS.json')
        assert runtime['harness_sha256'] == sha(here / 'MANIFEST.json')
        assert len(manifest['episodes']) == 36
        runtimes.append(runtime)
        for item in manifest['episodes']:
            assert Path(item['file']).name == item['file']
            assert sha(root / item['file']) == item['sha256']
            row = json.loads((root / item['file']).read_text())
            assert row['method'] == method
            assert row['control_steps'] == sum(len(p['executed_actions']) for p in row['plans'])
            limit = 700 if row['suite'] == 'libero_10' else 400
            assert 0 < row['control_steps'] <= limit
            assert row['success'] or row['control_steps'] == limit
            for i, p in enumerate(row['plans']):
                n = len(p['executed_actions'])
                assert 1 <= n <= 16 and (i == len(row['plans'])-1 or n == 16)
                import numpy as np
                assert np.array_equal(np.asarray(p['executed_actions'], dtype=np.float32),
                                      np.asarray(p['execution_action'][:n], dtype=np.float32))
            rows.append(row)
    assert runtimes[0]['settings'] == runtimes[1]['settings']
    assert all(r['gpu'] == runtimes[0]['gpu'] and r['torch'] == runtimes[0]['torch'] for r in runtimes)
    result = summarize(rows, json.loads((here / 'MATCHED_INPUTS.json').read_text())['episodes'],
                       runtimes[0]['settings'], max_success_count_gap=1, max_disagreements=2)
    save(args.output / 'SUMMARY.json', result)
    timing = json.loads((here / 'TIMING_REUSED.json').read_text())
    (args.output / 'RESULTS.md').write_text(render(result, timing))
    save(args.output / 'COLLECTION_COMPLETE.json', dict(episodes=72, summary_sha256=sha(args.output / 'SUMMARY.json'),
         report_sha256=sha(args.output / 'RESULTS.md'), policy_sanity=result['policy_sanity']))
    print('COLLECTION_COMPLETE', result['policy_sanity'], flush=True)


if __name__ == '__main__':
    main()
