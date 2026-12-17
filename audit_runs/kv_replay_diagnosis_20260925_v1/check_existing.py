"""Recompute the historical cross-run precedent from original archived tensors."""
import torch

from diagnostic_helpers import HERE, archive, compare_kv, difference, read, save, sha
from pathlib import Path


def main():
    torch.set_num_threads(2)
    original = Path('/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_v1')
    diagnostic = Path('/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_diagnosis_v1')
    manifest = read(original / 'RUN_RESULT.json')
    state = next(s for s in manifest['states'] if s['key'] == ['libero_10', 0, 0, 0])
    item = next(m for m in state['modes'] if m['compiled'])
    p = original / item['tensor_file']
    assert sha(p) == item['tensor_sha256']
    historical = torch.load(p, map_location='cpu', weights_only=True)
    report = read(diagnostic / 'DIAGNOSIS_RESULT.json')
    files = {x['file']: x['sha256'] for x in report['artifacts']}
    tensors = {}
    for name in ('joint71', 'joint71_repeat', 'joint72', 'base'):
        p = diagnostic / (name + '.pt')
        assert sha(p) == files[p.name]
        tensors[name] = torch.load(p, map_location='cpu', weights_only=True)

    def packed(cache):
        return torch.stack([torch.stack([k[0], v[0]]) for k, v in zip(cache['video_k'], cache['video_v'])])

    joint = tensors['joint71']
    inputs_equal = {field: torch.equal(joint['video_probe_cache'][field], historical['joint_current'][field])
                    for field in ('context', 'context_mask', 'first_frame_latents')}
    inputs_equal.update({field: torch.equal(joint['sampling'][field], historical['sampling'][field])
                         for field in ('initial_noise', 'initial_flow_state', 'timesteps', 'deltas')})
    inputs_equal['future_noise'] = torch.equal(joint['future_video_cache']['input_noise'], historical['future']['input_noise'])
    assert all(inputs_equal.values()), inputs_equal
    checks = dict(
        cross_run_joint_action=difference(joint['action'], historical['joint_action']),
        cross_run_joint_current_kv=compare_kv(packed(joint['video_probe_cache']), packed(historical['joint_current'])),
        cross_run_current_only_action=difference(tensors['base']['action'], historical['baseline_action']),
        repeat_action=difference(tensors['joint71_repeat']['action'], joint['action']),
        repeat_current_kv=compare_kv(packed(tensors['joint71_repeat']['video_probe_cache']), packed(joint['video_probe_cache'])),
        noise72_action=difference(tensors['joint72']['action'], joint['action']),
        noise72_current_kv=compare_kv(packed(tensors['joint72']['video_probe_cache']), packed(joint['video_probe_cache'])))
    expected = report['phases']['reproduction']['joint_action_vs_historical']
    assert checks['cross_run_joint_action']['rmse'] == expected['rmse']
    assert checks['repeat_action']['exact'] and checks['repeat_current_kv']['all_exact']
    save(HERE / 'EXISTING_EVIDENCE.json', dict(state=state['key'], checks=checks, cross_run_input_equality=inputs_equal,
        historical_tensor_sha256=item['tensor_sha256'], diagnostic_tensor_hashes={k+'.pt': files[k+'.pt'] for k in tensors},
        interpretation='Historical precedent only. Failed 20260925 replay tensors were not saved; present cause remains unproven.'))
    print({k: ({x:v for x,v in value.items() if x!='layers'}) for k,value in checks.items()})


if __name__ == '__main__':
    main()
