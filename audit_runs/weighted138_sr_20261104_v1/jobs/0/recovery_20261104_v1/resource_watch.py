"""Bounded stdlib memory telemetry; never inspect environment or command lines."""
import argparse
import datetime
import json
import os
from pathlib import Path, PurePosixPath
import re
import signal
import threading
import time


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_text(path):
    try:
        return Path(path).read_text()
    except OSError:
        return None


def scalar(path):
    value = read_text(path)
    if value is None:
        return None
    value = value.strip()
    return int(value) if value.isdigit() else value


def counters(path):
    value = read_text(path)
    if value is None:
        return None
    result = {}
    for line in value.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].isdigit():
            result[fields[0]] = int(fields[1])
    return result


def unescape_mount(value):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), value)


def cgroup_directories(membership, mountinfo):
    """Resolve memory controller paths, including namespaced cgroup roots."""
    members = {}
    for line in (membership or '').splitlines():
        parts = line.split(':', 2)
        if len(parts) != 3:
            continue
        if parts[1] == '':
            members[2] = parts[2]
        elif 'memory' in parts[1].split(','):
            members[1] = parts[2]
    result = []
    for line in (mountinfo or '').splitlines():
        before, separator, after = line.partition(' - ')
        left, right = before.split(), after.split()
        if not separator or len(left) < 5 or len(right) < 3:
            continue
        version = 2 if right[0] == 'cgroup2' else 1 if right[0] == 'cgroup' and 'memory' in right[2].split(',') else None
        if version not in members:
            continue
        root, mountpoint = unescape_mount(left[3]), Path(unescape_mount(left[4]))
        member = members[version]
        try:
            relative = PurePosixPath(member).relative_to(PurePosixPath(root))
        except ValueError:
            # In a cgroup namespace membership may be '/' while mountinfo's
            # root still names the host hierarchy; the mountpoint is our root.
            relative = PurePosixPath(member.lstrip('/'))
        result.append((version, mountpoint / relative))
    return result


def cgroup_memory():
    paths = cgroup_directories(read_text('/proc/self/cgroup'), read_text('/proc/self/mountinfo'))
    result = []
    for version, path in paths:
        if version == 2:
            row = dict(version=2, path=str(path), current_bytes=scalar(path / 'memory.current'),
                       max_bytes=scalar(path / 'memory.max'), peak_bytes=scalar(path / 'memory.peak'),
                       events=counters(path / 'memory.events'), local_events=counters(path / 'memory.events.local'))
        else:
            row = dict(version=1, path=str(path), current_bytes=scalar(path / 'memory.usage_in_bytes'),
                       max_bytes=scalar(path / 'memory.limit_in_bytes'), peak_bytes=scalar(path / 'memory.max_usage_in_bytes'),
                       events=dict(failcnt=scalar(path / 'memory.failcnt'), oom_control=counters(path / 'memory.oom_control')))
        stats = counters(path / 'memory.stat') or {}
        row['selected_stat_bytes'] = {key: stats[key] for key in
            ('anon', 'file', 'kernel', 'slab', 'rss', 'cache', 'total_rss', 'total_cache') if key in stats}
        row['memory_counter_readable'] = isinstance(row['current_bytes'], int)
        result.append(row)
    return result


def process_info(directory):
    status = read_text(directory / 'status')
    stat = read_text(directory / 'stat')
    if status is None or stat is None:
        return None
    values = {}
    for line in status.splitlines():
        key, delimiter, value = line.partition(':')
        if delimiter:
            values[key] = value.strip()
    try:
        rest = stat[stat.rfind(')') + 2:].split()
        return dict(pid=int(values['Pid']), ppid=int(values['PPid']), name=values['Name'],
                    state=values['State'].split()[0], start_ticks=int(rest[19]),
                    namespace_pids=[int(value) for value in values.get('NSpid', values['Pid']).split()],
                    rss_bytes=int(values.get('VmRSS', '0 kB').split()[0]) * 1024,
                    peak_rss_bytes=int(values.get('VmHWM', '0 kB').split()[0]) * 1024,
                    threads=int(values.get('Threads', '0')))
    except (KeyError, ValueError, IndexError):
        return None  # Process may have exited between the two /proc reads.


def procfs_pid(pid):
    """Map our own/parent PID when /proc is mounted from a parent namespace."""
    if pid not in (os.getpid(), os.getppid()):
        return pid
    info = process_info(Path('/proc/self'))
    if info is None:
        return pid
    return info['pid'] if pid == os.getpid() else info['ppid']


def process_tree(root_pid, expected_start_ticks=None, proc=Path('/proc')):
    requested_root_pid = root_pid
    if proc == Path('/proc'):
        root_pid = procfs_pid(root_pid)
    rows = {}
    for directory in proc.iterdir():
        if directory.name.isdigit():
            row = process_info(directory)
            if row is not None:
                rows[row['pid']] = row
    root = rows.get(root_pid)
    root_alive = root is not None and (expected_start_ticks is None or root['start_ticks'] == expected_start_ticks)
    selected = {root_pid} if root_alive else set()
    while True:
        extra = {pid for pid, row in rows.items() if row['ppid'] in selected} - selected
        if not extra:
            break
        selected.update(extra)
    processes = [rows[pid] for pid in sorted(selected)]
    return dict(root_pid=root_pid, requested_root_pid=requested_root_pid, root_alive=root_alive,
                root_start_ticks=root['start_ticks'] if root_alive else None,
                process_count=len(processes), descendant_count=max(0, len(processes) - 1),
                rss_sum_bytes=sum(row['rss_bytes'] for row in processes), processes=processes,
                rss_scope='Sum of wrapper and descendants, including this monitor; shared pages may be counted repeatedly. Not cgroup physical memory usage.')


def run(root_pid, output, interval=10., max_seconds=21600.):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    stop = threading.Event()
    received = []
    original_handlers = {}
    requested_root_pid = root_pid
    root_pid = procfs_pid(root_pid)
    initial = process_tree(root_pid)
    expected_start = initial['root_start_ticks']

    def handle(signum, frame):
        received.append(dict(signal=int(signum), name=signal.Signals(signum).name, utc=utc_now()))
        stop.set()

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        original_handlers[signum] = signal.signal(signum, handle)
    try:
        # Exclusive creation protects every earlier recovery attempt's telemetry.
        with output.open('x') as stream:
            def emit(kind):
                tree = process_tree(root_pid, expected_start)
                row = dict(schema_version=1, kind=kind, utc=utc_now(), elapsed_seconds=time.monotonic() - started,
                           watcher_pid=os.getpid(), watcher_procfs_pid=procfs_pid(os.getpid()),
                           requested_root_pid=requested_root_pid, received_signals=list(received),
                           cgroup_memory=cgroup_memory(), process_tree=tree,
                           interval_seconds=interval, max_seconds=max_seconds)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                return tree

            tree = emit('start')
            while tree['root_alive'] and not stop.is_set():
                remaining = max_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    break
                if stop.wait(min(interval, remaining)):
                    break
                tree = emit('sample')
            if received:
                emit('signal')
                reason = 'received_signal'
            elif not tree['root_alive']:
                reason = 'root_process_exited'
            else:
                reason = 'maximum_duration'
            emit('exit_' + reason)
    finally:
        for signum, previous in original_handlers.items():
            signal.signal(signum, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root-pid', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--interval', type=float, default=10.)
    parser.add_argument('--max-seconds', type=float, default=21600.)
    args = parser.parse_args()
    if args.root_pid <= 0 or not 0 < args.interval <= 60 or not 0 < args.max_seconds <= 21600:
        parser.error('Require positive pid, 0 < interval <= 60 and 0 < max-seconds <= 21600')
    run(args.root_pid, args.output, args.interval, args.max_seconds)


if __name__ == '__main__':
    main()
