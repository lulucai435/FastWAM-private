"""Restore native success-check state that is normally initialized by the expert."""
def restore_native_state(task,env,episode_info):
    if task!='open_laptop':return {}
    from envs.open_laptop import get_face_prod,ArmTag
    # Exactly the initialization at the start of native open_laptop.play_once().
    face_prod=get_face_prod(env.laptop.get_pose().q,[1,0,0],[1,0,0])
    arm_tag=ArmTag('left' if face_prod>0 else 'right')
    assert str(arm_tag)==episode_info['{a}'],'Canonical expert arm disagrees with current laptop pose'
    env.arm_tag=arm_tag
    return {'arm_tag':str(arm_tag),'source':'native play_once orientation rule + canonical episode_info check'}
