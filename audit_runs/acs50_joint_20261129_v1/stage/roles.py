"""Thirty additional RoboTwin tasks, using actor names and points from their native setup."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Role:
    actor: str
    target: str = ''
    # Contact points localize gripper approach; targets localize placement or tool use.
    points: tuple = ()
    fixed_interaction: bool = False


def ranking():
    return tuple(Role(f'block{i}', f'@block{i}_target_pose') for i in (1, 2, 3))


def stack(kind, count):
    out = [Role(f'{kind}1', f'@{kind}1_target_pose')]
    for i in range(2, count + 1):
        reference = f'{kind}{i-1}' + (':f1' if kind == 'block' else ':above5')
        out.append(Role(f'{kind}{i}', reference))
    return tuple(out)


def two_bottles():
    return (Role('bottle1', '@left_target_pose'), Role('bottle2', '@right_target_pose'))


ROLES = {
    'beat_block_hammer': (Role('hammer', 'block:f1'),),
    'blocks_ranking_rgb': ranking(), 'blocks_ranking_size': ranking(),
    'click_alarmclock': (Role('alarm', points=(0,), fixed_interaction=True),),
    'click_bell': (Role('bell', points=(0,), fixed_interaction=True),),
    'dump_bin_bigbin': (Role('deskbin', 'dustbin:pour'),),
    'grab_roller': (Role('roller', points=(0, 1)),),
    'lift_pot': (Role('pot', points=(0, 1)),),
    'move_playingcard_away': (Role('playingcards', '@card_edge'),),
    'open_laptop': (Role('laptop', points=(0, 1), fixed_interaction=True),),
    'open_microwave': (Role('microwave', points=(0, 1), fixed_interaction=True),),
    'pick_diverse_bottles': two_bottles(), 'pick_dual_bottles': two_bottles(),
    'place_bread_basket': (Role('bread[]', 'breadbasket:f0'),),
    'place_burger_fries': (Role('hamburg', 'tray:f0'), Role('frenchfries', 'tray:f1')),
    'place_can_basket': (Role('can', 'basket:nearest01'), Role('basket')),
    'place_cans_plasticbox': (Role('object1', 'plasticbox:f1'), Role('object2', 'plasticbox:f0')),
    'place_dual_shoes': (Role('left_shoe', 'shoe_box:left_shoe'), Role('right_shoe', 'shoe_box:right_shoe')),
    'place_object_basket': (Role('object', 'basket:nearest01'), Role('basket')),
    'press_stapler': (Role('stapler', points=(2,), fixed_interaction=True),),
    'put_bottles_dustbin': (Role('bottles[]', 'dustbin:release'),),
    'put_object_cabinet': (Role('object', 'cabinet:f0'), Role('cabinet', points=(0,), fixed_interaction=True)),
    'scan_object': (Role('object', 'scanner:f0'), Role('scanner', 'object:f1')),
    'shake_bottle': (Role('bottle'),), 'shake_bottle_horizontally': (Role('bottle'),),
    'stack_blocks_three': stack('block', 3), 'stack_blocks_two': stack('block', 2),
    'stack_bowls_three': stack('bowl', 3), 'stack_bowls_two': stack('bowl', 2),
    'turn_switch': (Role('switch', points=(0,), fixed_interaction=True),),
}
