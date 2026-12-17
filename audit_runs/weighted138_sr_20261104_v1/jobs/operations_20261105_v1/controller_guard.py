"""Controller-only cancellation guard; the sealed worker program is untouched."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

OPS = Path(__file__).resolve().parent
sys.path.insert(0, str(OPS))
import operations as operation

CANCELLATION_STATES = frozenset({'STOPPED', 'CANCELLED', 'CANCELED'})
ORIGINAL_INSPECT = operation.inspect


class CancellationGuard(RuntimeError):
    pass


def guarded_inspect(shard, number, job=None):
    status = ORIGINAL_INSPECT(shard, number, job)
    if status['state'] in CANCELLATION_STATES:
        raise CancellationGuard(
            f"{status['job']} is {status['state']}; possible manual cancellation. "
            "Automatic continuation is disabled without an explicit platform preemption reason.")
    return status


def verify_guard():
    manifest = operation.common.read(OPS / 'CONTROLLER_GUARD_MANIFEST.json')
    for filename, expected in manifest['files'].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == expected, filename
    operation.verify()


def install_guard():
    # FAILED must still pass all of the original abrupt-loss, OOM, explicit
    # exit, same-shard activity and three-attempt checks before submission.
    operation.RETRYABLE = {'FAILED'}
    operation.inspect = guarded_inspect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    verify_guard()
    if args.check:
        print('CONTROLLER_CANCELLATION_GUARD_VERIFIED', flush=True)
        return
    install_guard()
    try:
        operation.controller()
    except BlockingIOError:
        print('ANOTHER_MONITOR_OWNS_THE_RUN', flush=True)
        raise SystemExit(75)
    except BaseException as error:
        failure = dict(state='HALTED', utc=operation.now(), error=repr(error), traceback=traceback.format_exc(),
            operation=str(OPS), no_further_automatic_submissions=True,
            cancellation_guard=isinstance(error, CancellationGuard),
            controller_source=str(Path(__file__).resolve()),
            controller_guard_manifest_sha256=operation.common.sha(OPS / 'CONTROLLER_GUARD_MANIFEST.json'))
        operation.common.write(OPS / 'MONITOR.json', failure)
        operation.common.write(operation.ROOT / 'jobs/MONITOR.json', failure)
        raise


if __name__ == '__main__':
    main()
