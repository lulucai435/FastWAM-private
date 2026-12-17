"""Pin collection inputs without freezing the independently developed analysis."""
from run_common import ROOT, read, sha, write


def main():
    target = ROOT / 'MANIFEST.json'
    if target.exists():
        raise RuntimeError('Collection already sealed; never reseal a running experiment')
    old = ROOT.parent / 'action_quality_gate_20261115_v1'
    files = dict(read(old / 'MANIFEST.json')['files'])
    for file, expected in read(ROOT / 'SUPPLEMENT_CASES.json')['source_files'].items():
        if file in files and files[file] != expected:
            raise RuntimeError(('Conflicting frozen source', file))
        files[file] = expected
    additions = [old / 'MANIFEST.json', ROOT / 'COLLECT_PROTOCOL.json',
        ROOT / 'SUPPLEMENT_CASES.json', ROOT / 'build_supplement.py',
        ROOT / 'collect_supplement.py', ROOT / 'run_common.py',
        ROOT / 'launch_local.py', ROOT / 'worker.sh', ROOT / 'seal_collection.py',
        ROOT.parents[1] / 'data/robotwin_h64_assets/nvidia_graphics_580_95_05_local_v1/env.sh']
    for path in additions:
        files[str(path)] = sha(path)
    for file, expected in files.items():
        if sha(file) != expected:
            raise RuntimeError(('Frozen input changed', file))
    write(target, dict(stage='supplement_collection', files=files,
        parent_manifest_sha256=sha(old / 'MANIFEST.json'),
        analysis_stage='Separately sealed in ANALYSIS_MANIFEST.json before fitting'))
    print('COLLECTION_SEALED', len(files), sha(target), flush=True)


if __name__ == '__main__':
    main()
