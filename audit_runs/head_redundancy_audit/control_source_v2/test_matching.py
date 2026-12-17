"""Tiny synthetic checks; no model inference or experiment-data analysis."""
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def check(root, *, mixed=False, confirmation=False):
    root.mkdir()
    def edge(head, modality):
        return {'layer': 5, 'head': head, 'modality': modality}
    second = 'action' if mixed else 'video'
    candidate = {'pair_id': 'P0', 'kind': 'candidate',
                 'edge_i': edge(0, 'video'), 'edge_j': edge(1, second)}
    alternative = {'edge_i': edge(2, 'video'), 'edge_j': edge(3, second)}
    candidate_path = root / 'candidates.json'
    candidate_path.write_text(json.dumps({'status': 'frozen_before_pairwise_inference',
                                         'development_state_ids': [0], 'pairs': [candidate]}))
    edges = [candidate['edge_i'], candidate['edge_j'], alternative['edge_i'], alternative['edge_j']]
    pool_path = root / 'pool.json'
    pool_path.write_text(json.dumps({
        'status': 'random_pool_frozen_before_relevance_screen',
        'candidate_pairs_path': str(candidate_path),
        'candidate_pairs_sha256': hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        'screen_edges': edges, 'pool': [{'match_id': 'P0', 'alternatives': [alternative]}]}))
    screen_path = root / 'screen.csv'
    with screen_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['layer', 'head', 'modality', 'state_id', 'whole_rmse'])
        writer.writeheader()
        for item, value in zip(edges, [1, 100, 100, 1]):
            writer.writerow({**item, 'state_id': 1 if confirmation else 0, 'whole_rmse': value})
    output = root / 'matched.json'
    result = subprocess.run([sys.executable, str(Path(__file__).with_name('match_controls.py')),
                             '--pool', str(pool_path), '--screen', str(screen_path),
                             '--output', str(output)], text=True, capture_output=True)
    if mixed or confirmation:
        assert result.returncode != 0 and not output.exists(), result.stdout
        expected = 'Confirmation states' if confirmation else 'No relevance-matched control'
        assert expected in result.stderr, result.stderr
    else:
        assert result.returncode == 0, result.stderr
        control = json.loads(output.read_text())['pairs'][1]
        assert control['edge_i']['head'] == 3 and control['edge_j']['head'] == 2


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        check(root / 'same')
        check(root / 'mixed', mixed=True)
        check(root / 'confirmation', confirmation=True)
    print('PASS: same-modality swap; mixed-modality mismatch rejected; confirmation leakage rejected')
