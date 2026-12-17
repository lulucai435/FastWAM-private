"""Final requirement/evidence audit after human-readable scientific review."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = Path('/data/ckpt/FastWAM/audits/20260927_prior_guided_compute_v1')
OBJECTIVE = Path('/data/codex-persistent/home/attachments/49f3c165-9aa9-4175-bbc3-570d6c12b0dc/pasted-text-1.txt')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    independent = read(ROOT / 'INDEPENDENT_REVIEW.json')
    numerical = read(ROOT / 'verified_analysis_v1/NUMERICAL_REVIEW.json')
    summary = read(ROOT / 'verified_analysis_v1/SUMMARY.json')
    job = read(ROOT / 'JOB_COMPLETE.json')
    assert job['name'] == 'pt-6s9idvd9' and job['state'] == 'SUCCEEDED'
    assert job['lme']['current_retries'] == 0
    assert independent['independent_review_complete'] and numerical['complete']
    assert independent['scientific_verdict'] == 'PARTIAL'
    assert (summary['states'], summary['tasks']) == (772, 28)
    assert summary['execution']['measured_nfe'] == 42460
    assert summary['execution']['total_nfe'] == 42490
    assert summary['execution']['compiled_graph_additions'] == 0
    assert numerical['raw_completion_sha256'] == sha(RAW / 'SWEEP_COMPLETE.json')
    for name, digest in numerical['artifacts'].items():
        assert sha(ROOT / 'verified_analysis_v1' / name) == digest, name
    report = (ROOT / 'RESULTS.md').read_text()
    for required in ('Single-scalar compute allocation: PARTIAL', 'Setting and implementation',
                     'Oracle results', 'N=1..10 error curves', 'Signal bins and task dependence',
                     'Non-monotonicity', 'Runtime evidence and limits'):
        assert required in report
    # Check every primary/secondary oracle table number, not only a prose summary.
    plain = report.replace('**', '')
    for row in summary['thresholds']:
        expected = (f"| {row['delta']} | {row['mean_nstar']:.3f} | {row['median_nstar']:.0f} | "
            f"{100*row['theoretical_action_nfe_reduction']:.2f}% | {row['rho']:.3f} | "
            f"{row['task_demeaned_rho']:.3f} | {row['signs']['positive']} / {row['signs']['negative']} |")
        assert expected in plain, expected
        counts = ', '.join(map(str, row['distribution_n1_to_n10']))
        assert f"| {row['delta']} | {counts} |" in report
    for row in summary['per_n_errors'][:-1]:
        expected = f"| {row['N']} | {row['mean']:.6f} | {row['median']:.6f} | {row['p90']:.6f} |"
        assert expected in report, expected
    primary = summary['thresholds'][0]
    for row in primary['bins']:
        histogram = ','.join(map(str, row['distribution_n1_to_n10']))
        expected = (f"| {row['signal_min']:.5f}–{row['signal_max']:.5f} | {row['states']} | "
                    f"{histogram} | {row['mean_nstar']:.3f} | {row['median_nstar']:.0f} |")
        assert expected in report, expected
    import re
    for target in re.findall(r'\]\(([^)]+)\)', report):
        assert (ROOT / target).is_file(), target
    names = ['RESULTS.md', 'INDEPENDENT_REVIEW.json', 'JOB_COMPLETE.json', 'FROZEN_RECORD.json',
             'scientific_review.py', 'finalize_audit.py', 'COMPLETION_CHECKLIST.md']
    audit = dict(scientific_review_complete=True, goal_requirements_complete=True,
        verdict='PARTIAL', objective_sha256=sha(OBJECTIVE), job='pt-6s9idvd9',
        states=772, tasks=28, episodes=84, thresholds=[.01, .005, .02, .04],
        measured_nfe=42460, warmup_nfe_metadata=30, total_nfe=42490,
        raw=str(RAW), numerical_review_sha256=sha(ROOT / 'verified_analysis_v1/NUMERICAL_REVIEW.json'),
        report_tables_checked=True, report_links_checked=True,
        artifacts={name: sha(ROOT / name) for name in names})
    (ROOT / 'REVIEW_COMPLETE.json').write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n')
    print('PRIOR_COMPUTE_FINAL_COMPLETION_AUDIT_PASSED', audit['verdict'])


if __name__ == '__main__':
    main()
