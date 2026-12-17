"""Authorized bounded continuation; frozen SR math and scenarios are untouched."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

OPS = Path(__file__).resolve().parent
ROOT = OPS.parents[1]
sys.path.insert(0, str(ROOT))
import run_common as common
import submit as original
import gpu_preflight as preflight

METHOD = 'qfixed_weighted_b138_cg'
MAX_ATTEMPTS = 3
MAX_SECONDS = 86400
TERMINAL = {'SUCCEEDED', 'FAILED', 'STOPPED', 'CANCELLED', 'CANCELED'}
RETRYABLE = {'FAILED', 'STOPPED', 'CANCELLED', 'CANCELED'}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def verify():
    for filename, expected in common.read(OPS / 'MANIFEST.json')['files'].items():
        assert common.sha(filename) == expected, filename


def attempt_dir(shard, number):
    assert shard in range(3) and 1 <= number <= MAX_ATTEMPTS
    return OPS / f'shard{shard}' / f'attempt{number}'


def workspace_jobs():
    plan = common.read(attempt_dir(0, 1) / 'plan.json')
    raw = original.call(['acp', 'jobs', 'list', '--workspace-name', plan['workspace'], '-o', 'json'])
    return [] if raw.strip() == 'No jobs found' else json.loads(raw)


def no_active_same_shard(shard):
    prefix = f'fastwam-weighted138-sr-s{shard}-'
    active = [dict(job=j['name'], state=j['state'], display_name=j['display_name']) for j in workspace_jobs()
              if j['display_name'].startswith(prefix) and j['state'] not in TERMINAL]
    assert not active, ('Another active or suspended attempt exists', active)


def completed_inventory(shard):
    protocol = common.read(ROOT / 'PROTOCOL.json')
    protected, completed, pending = {}, [], []
    for task in protocol['shard_tasks'][str(shard)]:
        for index in range(protocol['episodes_per_task_method']):
            row = common.load_episode(task, METHOD, index)
            if row is None:
                pending.append((task, index))
                continue
            completed.append(dict(task=task, episode_id=index, success=row['success']))
            paths = [common.episode_path(task, METHOD, index), Path(row['pair_path']), Path(row['video_path'])]
            trace = common.episode_path(task, METHOD, index).with_suffix('.plans.jsonl')
            if trace.exists():
                paths.append(trace)
            paths += [Path(p) for p in row['runtime_files']]
            paths += [Path(p['warmup_gate_path']) for p in row['plans']]
            for path in paths:
                protected[str(path)] = common.sha(path)
    return completed, pending, protected


def verify_inventory(directory):
    seal = common.read(directory / 'ATTEMPT_SEAL.json')
    assert seal['operations_manifest_sha256'] == common.sha(OPS / 'MANIFEST.json')
    assert seal['inventory_sha256'] == common.sha(directory / 'INVENTORY.json')
    value = common.read(directory / 'INVENTORY.json')
    for group in ('protected_files', 'archived_files'):
        for filename, digest in value[group].items():
            assert common.sha(filename) == digest, filename
    return value


def prepare_attempt(shard, number):
    directory = attempt_dir(shard, number)
    if (directory / 'ATTEMPT_SEAL.json').exists():
        verify_inventory(directory)
        return
    assert not (directory / 'CREATE_ATTEMPT.json').exists(), 'Cannot prepare after creation started'
    no_active_same_shard(shard)
    completed, pending, protected = completed_inventory(shard)
    assert len(completed) < 40, 'Shard already has all40 valid episodes; no GPU needed'
    archive = directory / 'prior_incomplete'
    archive_plan_path = directory / 'ARCHIVE_PLAN.json'
    if archive_plan_path.exists():
        moves = common.read(archive_plan_path)['moves']
    else:
        sources = []
        if shard == 0:
            if (ROOT / 'gpu_preflight/COMPLETE.json').exists():
                preflight.check_complete()
            else:
                for probe in preflight.PROBES:
                    folder = ROOT / 'gpu_preflight/runs' / probe
                    if not folder.exists():
                        continue
                    if (folder / 'PASS.json').exists() and (folder / 'EXIT.json').exists():
                        preflight.check_probe(probe)
                        continue
                    sources.append(folder)
        for task, index in pending:
            out = ROOT / 'runs' / task / METHOD
            paths = [out / 'episodes' / f'{index:04d}.plans.jsonl', *out.glob(f'episode{index}_*.mp4'), out / f'episode{index}.mp4']
            sources.extend(path for path in paths if path.exists())
        moves = []
        for source in sources:
            destination = archive / source.relative_to(ROOT)
            files = list(source.rglob('*')) if source.is_dir() else [source]
            pins = {str(destination / path.relative_to(source) if source.is_dir() else destination): common.sha(path)
                    for path in files if path.is_file()}
            moves.append(dict(source=str(source), destination=str(destination), archived_files=pins))
        common.write(archive_plan_path, dict(created_utc=now(), moves=moves, outcome_filtering=False))
    archived = {}
    for move in moves:
        source, destination = Path(move['source']), Path(move['destination'])
        if destination.exists():
            assert not source.exists(), 'Both original and archived partial output exist'
        else:
            assert source.exists(), source
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.rename(destination)
        for filename, digest in move['archived_files'].items():
            assert common.sha(filename) == digest, filename
            archived[filename] = digest
    inventory = dict(created_utc=now(), shard=shard, attempt=number, completed_episodes=completed,
        pending_episodes=[dict(task=t, episode_id=i) for t,i in pending], protected_files=protected, archived_files=archived,
        existing_worker_attempt_dirs=[p.name for p in (ROOT / f'jobs/{shard}/attempts').glob('*') if p.is_dir()],
        existing_failure_sha256=common.sha(ROOT / f'jobs/{shard}/FAILURE.json') if (ROOT / f'jobs/{shard}/FAILURE.json').exists() else None,
        scope='Hash-verified completed records retained; only incomplete preflight/episode artifacts archived without filtering outcomes.')
    common.write(directory / 'INVENTORY.json', inventory)
    common.write(directory / 'ATTEMPT_SEAL.json', dict(inventory_sha256=common.sha(directory / 'INVENTORY.json'),
        operations_manifest_sha256=common.sha(OPS / 'MANIFEST.json')))
    verify_inventory(directory)


def inspect(shard, number, job=None):
    directory = attempt_dir(shard, number)
    plan = common.read(directory / 'plan.json')
    if job is None:
        matches = original.matching(plan)
        assert len(matches) == 1, 'Reconcile ambiguous cloud creation; never duplicate'
        job = matches[0]['name']
    status = original.inspect(shard, plan, job)
    verified = common.read(ROOT / f'jobs/{shard}/job_verified.json')
    common.write(directory / 'job_verified.json', verified)
    status.update(operation=str(OPS), operation_attempt=number, attempt_directory=str(directory))
    common.write(directory / 'STATUS.json', status)
    current = common.read(ROOT / 'CURRENT_ATTEMPTS.json') if (ROOT / 'CURRENT_ATTEMPTS.json').exists() else dict(jobs={})
    current['jobs'][str(shard)] = status
    current['complete'] = len(current['jobs']) == 3 and all(v['state'] == 'SUCCEEDED' for v in current['jobs'].values())
    common.write(ROOT / 'CURRENT_ATTEMPTS.json', current)
    return status


def launch(shard, number):
    verify()
    directory = attempt_dir(shard, number)
    plan = common.read(directory / 'plan.json')
    matches = original.matching(plan)
    if matches:
        assert len(matches) == 1
        return inspect(shard, number, matches[0]['name'])
    assert not (directory / 'CREATE_ATTEMPT.json').exists(), 'Ambiguous creation marker: no automatic second create'
    if shard != 0:
        preflight.check_complete()
    prepare_attempt(shard, number)
    no_active_same_shard(shard)
    args = ['acp','jobs','create','--workspace-name',plan['workspace'],'--aec2-name',plan['pool'],
        '--job-name',plan['name'],'--container-image-url',plan['image'],'--training-framework','pytorch',
        '--worker-spec',plan['spec'],'--worker-nodes','1','--priority','NORMAL','--quota-type','spot',
        '--enable-fault-tolerance=false','--retry-times','0','--storage-mount',plan['mounts'],
        '--env','NVIDIA_DRIVER_CAPABILITIES:all','--command',plan['command']]
    common.write(directory / 'CREATE_ATTEMPT.json', dict(created_utc=now(), args=args,
        attempt_seal_sha256=common.sha(directory / 'ATTEMPT_SEAL.json'), bounded_authorization=common.sha(OPS/'AUTHORIZATION.json')))
    (directory / 'create_response.txt').write_text(original.call(args))
    matches = original.matching(plan)
    assert len(matches) == 1, 'Creation response needs reconciliation; no blind duplicate'
    common.write(directory / 'submission.json', matches[0])
    return inspect(shard, number, matches[0]['name'])


def failure_classification(directory):
    """Conservative evidence classification, never a fabricated platform reason."""
    inventory = common.read(directory / 'INVENTORY.json')
    shard = inventory['shard']
    evidence, reasons = {}, []
    def pin(path):
        evidence[str(path)] = common.sha(path)
    if (directory/'FINISH.json').exists():
        pin(directory/'FINISH.json')
        finish = common.read(directory/'FINISH.json')
        if finish['worker_exit_code'] != 0:
            reasons.append('explicit_nonzero_wrapper_exit')
    if (directory/'exit_code.txt').exists():
        pin(directory/'exit_code.txt')
        if int((directory/'exit_code.txt').read_text().strip()) != 0:
            reasons.append('explicit_nonzero_wrapper_exit')
    worker_dirs = [p for p in (ROOT/f'jobs/{shard}/attempts').glob('*')
                   if p.is_dir() and p.name not in inventory['existing_worker_attempt_dirs']]
    if len(worker_dirs) > 1:
        reasons.append('ambiguous_multiple_worker_instances')
    texts = []
    for path in [directory/'wrapper.log', *[p/'worker.log' for p in worker_dirs]]:
        if path.exists():
            pin(path)
            texts.append(path.read_bytes().replace(b'\0',b'').decode(errors='replace'))
    for worker in worker_dirs:
        exit_path = worker/'exit_code.txt'
        if exit_path.exists():
            pin(exit_path)
            if int(exit_path.read_text().strip()) != 0:
                reasons.append('explicit_nonzero_worker_exit')
        for path in (ROOT/'runs').glob(f'*/{METHOD}/EXIT_{worker.name}.json'):
            pin(path)
            if common.read(path)['returncode'] != 0:
                reasons.append('explicit_nonzero_evaluator_exit')
    failure = ROOT/f'jobs/{shard}/FAILURE.json'
    if failure.exists() and common.sha(failure) != inventory['existing_failure_sha256']:
        pin(failure)
        reasons.append('python_rollout_failure_receipt')
    if shard == 0:
        for folder in (ROOT/'gpu_preflight/runs').glob('*'):
            if (folder/'FAILURE.json').exists():
                pin(folder/'FAILURE.json'); reasons.append('python_preflight_failure_receipt')
            if (folder/'EXIT.json').exists():
                pin(folder/'EXIT.json')
                if common.read(folder/'EXIT.json')['returncode'] != 0:
                    reasons.append('explicit_nonzero_preflight_exit')
            if (folder/'console.log').exists():
                pin(folder/'console.log');texts.append((folder/'console.log').read_bytes().replace(b'\0',b'').decode(errors='replace'))
    for text in texts:
        if re.search(r'Traceback \(most recent call last\)|AssertionError|CUDA error|CUDA out of memory|OutOfMemoryError|RuntimeError:|MemoryError|Segmentation fault|Fatal Python error', text, re.I):
            reasons.append('explicit_python_cuda_or_native_error_log')
    samples, malformed = [], 0
    for path in (directory/'telemetry').glob('*.jsonl'):
        pin(path)
        lines = path.read_bytes().splitlines()
        for index, line in enumerate(lines):
            try:
                samples.append(json.loads(line))
            except ValueError:
                malformed += 1
                if index != len(lines)-1:
                    reasons.append('corrupt_nonterminal_telemetry')
    for sample in samples:
        for memory in sample.get('cgroup_memory',[]):
            for name in ('events','local_events'):
                events = memory.get(name) or {}
                oom = events.get('oom_control') or {}
                if any(events.get(k,0) for k in ('oom','oom_kill','oom_group_kill')) or oom.get('oom_kill',0):
                    reasons.append('explicit_cgroup_oom')
    started = (directory/'WORKER_STARTED.json').exists()
    if not started:
        reasons.append('no_evidence_worker_started')
    if (directory/'FINISH.json').exists() or (directory/'exit_code.txt').exists():
        reasons.append('worker_recorded_an_exit_not_whole_worker_abrupt_loss')
    permitted = not reasons
    return dict(classification='preemption-consistent' if permitted else 'not_eligible_for_automatic_continuation',
        retry_permitted=permitted, exclusion_reasons=sorted(set(reasons)), telemetry_records=len(samples),
        incomplete_final_telemetry_lines=malformed, source_sha256=evidence, created_utc=now(),
        provenance='User confirmed both earlier failures were resource preemption. New failures are conservatively classified from local evidence; no platform termination reason is invented.')


def worker_event(directory, event, code=0):
    verify()
    directory = Path(directory).resolve()
    assert directory.parent.parent == OPS
    verify_inventory(directory)
    if event == 'start':
        assert not (directory/'WORKER_STARTED.json').exists(), 'Attempt must start at most once'
        common.write(directory/'WORKER_STARTED.json',dict(utc=now(), operations_manifest_sha256=common.sha(OPS/'MANIFEST.json')))
    else:
        common.write(directory/'FINISH.json',dict(utc=now(),worker_exit_code=int(code),protected_and_archived_files_unchanged=True))


def bootstrap():
    verify()
    with (ROOT/'jobs/MONITOR.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for job in ('pt-2vt5mjih','pt-xrpv886q'):
            plan=common.read(attempt_dir(0,1)/'plan.json')
            value=json.loads(original.call(['acp','jobs','describe',job,'--workspace-name',plan['workspace']]))
            assert value['state'] in RETRYABLE
            common.write(OPS/f'legacy_{job}.json',value)
        assert not original.matching(common.read(ROOT/'jobs/1/plan.json'))
        assert not original.matching(common.read(ROOT/'jobs/2/plan.json'))
        epoch=OPS/'EPOCH.json'
        if not epoch.exists():
            common.write(epoch,dict(started_utc=now(),deadline_epoch=time.time()+MAX_SECONDS,max_seconds=MAX_SECONDS))
        status=launch(0,1)
        print('PILOT_SUBMITTED',json.dumps(status),flush=True)


def controller():
    verify()
    with (ROOT/'jobs/MONITOR.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=common.read(OPS/'EPOCH.json')['deadline_epoch']
        common.write(OPS/'CONTROLLER_STARTED.json',dict(pid=os.getpid(),utc=now(),deadline_epoch=deadline))
        while time.time()<deadline:
            active={}
            released=(ROOT/'gpu_preflight/COMPLETE.json').exists()
            if released:
                preflight.check_complete()
            for shard in ((0,1,2) if released else (0,)):
                attempts=[n for n in range(1,MAX_ATTEMPTS+1) if (attempt_dir(shard,n)/'CREATE_ATTEMPT.json').exists()]
                number=max(attempts) if attempts else 1
                if not attempts:
                    active[str(shard)]=launch(shard,number)
                    continue
                status=inspect(shard,number)
                active[str(shard)]=status
                if status['state']=='SUCCEEDED':
                    completed,_,_=completed_inventory(shard)
                    assert len(completed)==40, 'Successful cloud job lacks all40 validated episodes'
                elif status['state'] in RETRYABLE:
                    directory=attempt_dir(shard,number)
                    diagnosis=failure_classification(directory)
                    common.write(directory/'CONTINUATION_CLASSIFICATION.json',diagnosis)
                    assert diagnosis['retry_permitted'], diagnosis
                    assert number<MAX_ATTEMPTS, f'Shard{shard} exhausted3 attempts'
                    no_active_same_shard(shard)
                    active[str(shard)]=launch(shard,number+1)
                elif status['state']=='SUSPENDED':
                    raise RuntimeError('Suspended worker may resume; do not create a duplicate automatically')
            progress=dict(state='RUNNING_ROLLOUTS' if released else 'WAITING_FOR_GPU_PREFLIGHT',
                pid=os.getpid(),utc=now(),jobs=active,operation=str(OPS),max_attempts_per_shard=MAX_ATTEMPTS,
                deadline_epoch=deadline,remaining_seconds=max(0,int(deadline-time.time())),
                continuation_only='preemption-consistent abrupt worker loss; explicit errors stop')
            common.write(OPS/'MONITOR.json',progress)
            common.write(ROOT/'jobs/MONITOR.json',progress)
            print(progress['state'],{k:v['state'] for k,v in active.items()},flush=True)
            if len(active)==3 and all(v['state']=='SUCCEEDED' for v in active.values()):
                subprocess.run([sys.executable,str(ROOT/'analyze.py'),'--final'],check=True,timeout=max(1,deadline-time.time()))
                receipt=common.read(ROOT/'results/COMPLETE.json')
                assert receipt['complete']
                for filename,digest in receipt['files'].items():
                    assert common.sha(ROOT/'results'/filename)==digest
                done=dict(progress,state='COMPLETE',complete=True,results_receipt_sha256=common.sha(ROOT/'results/COMPLETE.json'))
                common.write(OPS/'COMPLETE.json',done)
                common.write(OPS/'MONITOR.json',done)
                common.write(ROOT/'jobs/MONITOR_COMPLETE.json',done)
                common.write(ROOT/'jobs/MONITOR.json',done)
                return
            time.sleep(min(45,max(0,deadline-time.time())))
        raise TimeoutError('24h operation deadline reached; no additional GPU submission or stop performed')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('check','bootstrap','controller','worker-start','worker-finish'))
    parser.add_argument('--attempt',type=Path)
    parser.add_argument('--exit-code',type=int,default=0)
    args=parser.parse_args()
    if args.mode=='check':
        verify();print('OPERATIONS_MANIFEST_VERIFIED',flush=True)
    elif args.mode.startswith('worker-'):
        worker_event(args.attempt,'start' if args.mode=='worker-start' else 'finish',args.exit_code)
    elif args.mode=='bootstrap':
        bootstrap()
    else:
        try:
            controller()
        except BlockingIOError:
            print('ANOTHER_MONITOR_OWNS_THE_RUN',flush=True)
            raise SystemExit(75)
        except BaseException as error:
            failure=dict(state='HALTED',utc=now(),error=repr(error),traceback=traceback.format_exc(),
                         operation=str(OPS),no_further_automatic_submissions=True)
            common.write(OPS/'MONITOR.json',failure)
            common.write(ROOT/'jobs/MONITOR.json',failure)
            raise
