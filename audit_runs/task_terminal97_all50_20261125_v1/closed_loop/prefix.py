"""Validate equal observations and actions until the executed plan prefixes diverge."""


def verify_control_prefix(control_episode, already_diverged, index, mask_sha256,
                          input_hash, action_hash, executed_hash):
    checked = control_episode is not None and not already_diverged
    if not checked:
        return dict(prefix_checked=False, same_mask=None, executed_prefix_changed=None)
    control = control_episode['plans'][index]
    assert control['budget'] == 97
    assert control['input_sha256'] == input_hash, f'Input prefix changed at plan {index}'
    same_mask = control['mask_sha256'] == mask_sha256
    if same_mask:
        assert control['action_sha256'] == action_hash, f'Same mask changed action at plan {index}'
    changed = control['executed_prefix_action_sha256'] != executed_hash
    assert not (same_mask and changed)
    return dict(prefix_checked=True, same_mask=same_mask, executed_prefix_changed=changed)
