"""Inventory all28 held-out tasks and hash fixed initial states before any GPU run."""
import ast

from common import (HERE, LIBERO, REFERENCE, SUITES, DEVELOPMENT_INPUT_SHA, read, save, sha)


def main():
    task_map_path = LIBERO / 'benchmark/libero_suite_task_map.py'
    tree = ast.parse(task_map_path.read_text())
    task_map = next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'libero_task_map' for t in node.targets))
    assert sha(REFERENCE / 'INPUTS.json') == DEVELOPMENT_INPUT_SHA
    development = read(REFERENCE / 'INPUTS.json')
    dev_tasks = {tuple(e['key'][:2]) for e in development['episodes']}
    assert dev_tasks == {(s, t) for s in SUITES for t in range(3)}
    import torch
    tasks = []
    for suite in SUITES:
        assert len(task_map[suite]) == 10
        for task_id in range(3, 10):
            name = task_map[suite][task_id]
            init = LIBERO / 'init_files' / suite / (name + '.pruned_init')
            bddl = LIBERO / 'bddl_files' / suite / (name + '.bddl')
            states = torch.load(init, map_location='cpu', weights_only=False)
            assert len(states) >= 3
            selected = [torch.as_tensor(states[i]).double().tolist() for i in range(3)]
            tasks.append(dict(suite=suite, task=task_id, name=name, initial_state_indices=[0, 1, 2],
                initial_states=selected, initial_states_file=str(init), initial_states_sha256=sha(init),
                bddl_file=str(bddl), bddl_sha256=sha(bddl)))
    assert len(tasks) == 28 and not ({(x['suite'], x['task']) for x in tasks} & dev_tasks)
    save(HERE / 'COHORT.json', dict(tasks=tasks, episodes=84, task_order_index=0,
        development_tasks=sorted([list(t) for t in dev_tasks]), development_input_sha256=DEVELOPMENT_INPUT_SHA,
        task_map_sha256=sha(task_map_path), benchmark_code_sha256=sha(LIBERO / 'benchmark/__init__.py'),
        signal=dict(layer=19, feature='V', metric='relative_l2', sign='positive_error', seeds=[71,72,73,74], aggregation='mean_of_scalar_distances'),
        H=32, N=10, E=16, seed=42, reliable_threshold_strict_lt=0.1))
    (HERE / 'tasks.csv').write_text(''.join(f"{r['suite']},{r['task']}\n" for r in tasks))
    print('HELDOUT_COHORT_READY: 28 disjoint tasks, 84 fixed initial states')


if __name__ == '__main__':
    main()
