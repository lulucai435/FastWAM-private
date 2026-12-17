"""Recognize two observed RoboTwin failures without changing scored scenes."""
import linecache
import re
import signal


def empty_failed_dustbin_grasp(task, env, error):
    if task != 'put_bottles_dustbin' or not isinstance(error, IndexError):
        return False
    if getattr(env, 'plan_success', None) is not False or error.__traceback__ is None:
        return False
    trace = error.__traceback__
    while trace.tb_next is not None:
        trace = trace.tb_next
    frame = trace.tb_frame
    code = frame.f_code
    if code.co_name != 'play_once' or not code.co_filename.endswith('/envs/put_bottles_dustbin.py'):
        return False
    if frame.f_locals.get('self') is not env:
        return False
    # grasp_actor returns exactly (None, []) if an earlier expert move failed.
    line = linecache.getline(code.co_filename, trace.tb_lineno).strip()
    variable = {
        'left_action[1][0].target_pose[2] -= delta_dis': 'left_action',
        'right_action[1][0].target_pose[2] += delta_dis': 'right_action',
    }.get(line)
    if variable is None:
        return False
    result = frame.f_locals.get(variable)
    return (isinstance(result, tuple) and len(result) == 2 and result[0] is None
            and isinstance(result[1], list) and not result[1])


def camera_setup_crashed(code, log, start_offset):
    if code != -signal.SIGSEGV:
        return False
    with log.open('rb') as stream:
        stream.seek(max(start_offset, log.stat().st_size - 128 * 1024))
        tail = stream.read()
    return bool(re.search(rb'Current thread [^\n]+\n  File "[^"\n]*/sapien/wrapper/scene\.py", '
                          rb'line \d+ in add_camera\n', tail))
