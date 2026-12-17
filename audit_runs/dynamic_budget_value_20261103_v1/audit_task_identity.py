"""Read-only task identity audit; writes only a new evidence report, no decoding."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DATA = REPO/'data/robotwin_h64_assets/extracted_dataset/robotwin2.0'
TEMPLATES = REPO/'third_party/RoboTwin/description/task_instruction'
BASE = REPO/'audit_runs/action_residual_acs_20261019_v1'
PREVIOUS = REPO/'audit_runs/acs_allocation_20261101_v1'
POOLS = [
    REPO/'audit_runs/global_dynamic_cache_20261025_v1/jobs/development/inputs/INPUTS.json',
    REPO/'audit_runs/global_dynamic_cache_20261025_v1/jobs/test/inputs/INPUTS.json',
    REPO/'audit_runs/control_feature_budget_20261027_v1/jobs/development/inputs/INPUTS.json',
    REPO/'audit_runs/control_feature_budget_20261027_v1/jobs/test/inputs/INPUTS.json',
    REPO/'audit_runs/budget_indicators_20261028_v1/jobs/world/development/inputs/INPUTS.json',
    REPO/'audit_runs/budget_indicators_20261028_v1/jobs/world/test/inputs/INPUTS.json',
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    pins = {}
    def read(path):
        pins[str(path)] = sha(path)
        return json.loads(Path(path).read_text())
    names = sorted(p.stem for p in TEMPLATES.glob('*.json'))
    assert len(names) == 50
    patterns = []
    for tid, name in enumerate(names):
        source = read(TEMPLATES/f'{name}.json')
        for template in set(source.get('seen', [])+source.get('unseen', [])):
            pieces = re.split(r'(\{[^{}]+\})', template)
            literal = ''.join(p for p in pieces if not (p.startswith('{') and p.endswith('}')))
            pattern = ''.join('.+?' if p.startswith('{') and p.endswith('}') else re.escape(p) for p in pieces)
            prefix = pieces[0]
            patterns.append((len(literal), tid, prefix, re.compile(pattern)))
    patterns.sort(key=lambda p: -p[0])

    source_rows = read(BASE/'INPUTS.json')['states']
    calibration = [r for r in source_rows if r['episode_rank'] == 0]
    prior = read(PREVIOUS/'COHORT.json')
    screening = [r for r in prior['rows'] if r['evaluation_role'] == 'screen']
    history_eids = {eid for r in prior['historical_manifest_audit'] for eid in r['episode_indices']}
    history_eids.update(r['episode_index'] for r in screening)
    pool = {}
    for path in POOLS:
        for row in read(path):
            pool.setdefault((row['episode_index'], row['frame_index']), dict(row, source_inputs=str(path)))
            history_eids.add(row['episode_index'])
    # Candidate identities come from ordinal unused task names only, never model outputs.
    candidate_ids = [6, 7, 11, 12, 13, 14]
    candidate_eids = {tid*550+offset for tid in candidate_ids for offset in (37, 137)}
    boundary_eids = {tid*550+offset for tid in range(50) for offset in (0, 549)}
    wanted = history_eids | candidate_eids | boundary_eids | {r['episode_index'] for r in source_rows}
    metadata = {}
    meta_path = DATA/'meta/episodes.jsonl'
    pins[str(meta_path)] = sha(meta_path)
    with meta_path.open() as stream:
        for line in stream:
            entry = json.loads(line)
            if entry['episode_index'] in wanted:
                metadata[entry['episode_index']] = entry
    assert wanted <= set(metadata)

    identities = {}
    for eid in sorted(wanted):
        instructions = metadata[eid]['tasks'][:12]
        scores = [0]*50
        matched = [0]*50
        for instruction in instructions:
            per_task = [0]*50
            for weight, tid, prefix, pattern in patterns:
                if weight > per_task[tid] and instruction.startswith(prefix) and pattern.fullmatch(instruction):
                    per_task[tid] = weight
            for tid, value in enumerate(per_task):
                scores[tid] += value
                matched[tid] += int(value > 0)
        ranked = sorted(range(50), key=lambda tid: (-scores[tid], tid))
        best, second = ranked[:2]
        entry = dict(episode_index=eid, task_index=best, task_name=names[best],
            score=scores[best], runner_up_task=names[second], runner_up_score=scores[second],
            matched_instructions=matched[best], checked_instructions=len(instructions),
            inferred_550_index=eid//550, agrees_with_550=(best==eid//550),
            instruction_example=instructions[0], episode_length=metadata[eid]['length'])
        identities[str(eid)] = entry
        if not (scores[best] > scores[second] and matched[best] >= .75*len(instructions) and best==eid//550):
            print('IDENTITY_REVIEW_REQUIRED', entry, flush=True)

    def mapping(rows):
        return [dict(id=r['id'], episode_index=r['episode_index'], frame_index=r['frame_index'],
                     legacy_task_index=r['task_index'], legacy_task_block=r.get('task_block'),
                     task_index=identities[str(r['episode_index'])]['task_index'],
                     task_name=identities[str(r['episode_index'])]['task_name']) for r in rows]
    exposed = sorted({identities[str(eid)]['task_index'] for eid in history_eids})
    by_task = {}
    for row in pool.values():
        tid = identities[str(row['episode_index'])]['task_index']
        by_task.setdefault(tid, {}).setdefault(row['episode_index'], []).append(row)
    availability = []
    selected = []
    for tid, episodes in sorted(by_task.items()):
        eligible = sorted(eid for eid, rr in episodes.items() if len(rr) >= 3)
        availability.append(dict(task_index=tid, task_name=names[tid],
                                 episodes={str(eid):len(rr) for eid, rr in sorted(episodes.items())},
                                 eligible_episodes=eligible))
        if len(eligible) >= 3:
            selected.append(dict(task_index=tid, task_name=names[tid], train_episodes=eligible[:2],
                                 validation_episode=eligible[2]))
    candidates = []
    for tid in candidate_ids:
        episodes = []
        for offset in (37,137):
            eid = tid*550+offset
            files = [DATA/f'data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet'] + [
                DATA/f'videos/chunk-{eid//1000:03d}/observation.images.{c}/episode_{eid:06d}.mp4'
                for c in ('cam_high','cam_left_wrist','cam_right_wrist')]
            episodes.append(dict(episode_index=eid, length=metadata[eid]['length'],
                                 assets_present=all(p.is_file() for p in files)))
        candidates.append(dict(task_index=tid, task_name=names[tid], historically_exposed=tid in exposed,
                               episodes=episodes))
    ambiguous = [v for v in identities.values() if not (v['score'] > v['runner_up_score'] and
                 v['matched_instructions'] >= .75*v['checked_instructions'] and v['agrees_with_550'])]
    out = dict(method='Match actual metadata instructions against pinned simulator task templates. Winner maximizes summed literal-template specificity over first12 instruction variants. 550 arithmetic is a cross-check, not the primary classifier.',
        raw_filename_field_available=False, schema_checked='episode metadata and representative parquet contain only task_index language-instruction IDs, not task_name/raw_file_name.',
        task_names=names, episode_identities=identities, boundary_episodes=sorted(boundary_eids),
        identities_requiring_review=ambiguous, calibration36=mapping(calibration), prior_screen24=mapping(screening),
        historical_episode_count=len(history_eids), historical_true_task_ids=exposed,
        historical_true_task_names=[names[t] for t in exposed], development_availability=availability,
        proposed_development_tasks=selected, proposed_test_tasks=candidates,
        proposed_counts=dict(train=len(selected)*6, validation=len(selected)*3, test=24,
                             total=len(selected)*9+24, new_decodes=24),
        impact='Legacy500 groups can mix true task families. Statewise actions and call counts are unchanged; task-grouped summaries, task-bootstrap uncertainty and unseen-task claims require re-evaluation. Closed-loop SR runs keyed by explicit simulator task_name are not directly relabeled by this offline issue.',
        source_pins=pins)
    out['source_pins'][str(Path(__file__).resolve())] = sha(__file__)
    (ROOT/'TASK_IDENTITY_AUDIT.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:out[k] for k in ('identities_requiring_review','historical_true_task_names','proposed_development_tasks','proposed_test_tasks','proposed_counts')},indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
