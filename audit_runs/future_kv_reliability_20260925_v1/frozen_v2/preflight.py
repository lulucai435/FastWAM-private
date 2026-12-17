import hashlib
import json
from pathlib import Path
from prepare import sha


def verify():
    here=Path(__file__).resolve().parent
    manifest=json.loads((here/'MANIFEST.json').read_text())
    for item in manifest['files']:
        assert sha(here/item['path'])==item['sha256'],item['path']
    inputs=json.loads((here/'INPUTS.json').read_text())
    source=Path(inputs['production_source'])
    m=json.loads((source/'SOURCE_MANIFEST.json').read_text())
    assert hashlib.sha256(json.dumps(m['files'],sort_keys=True).encode()).hexdigest()==inputs['production_source_sha256']
    for item in m['files']:
        assert sha(source/item['path'])==item['sha256']
    for s in inputs['states']:
        assert sha(s['file'])==s['sha256']
    assert len(inputs['states'])==408 and len(inputs['transitions'])==372
    print('CPU_PREFLIGHT_PASS',flush=True)


if __name__=='__main__': verify()
