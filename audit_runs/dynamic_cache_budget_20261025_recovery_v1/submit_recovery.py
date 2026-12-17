"""Use the audited submission helper with a separate immutable recovery plan."""
import importlib.util
import json
from recovery import ROOT,SOURCE,verify


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('prior_submit',SOURCE/'submit.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    previous=json.loads(mod.call(['acp','jobs','describe','pt-88q9ivn7','--workspace-name','share-space-01e']))
    assert previous['state']=='FAILED','Original attempt is not terminal; do not duplicate'
    oldplan=json.loads((SOURCE/'plan.json').read_text())
    peers=mod.listing(mod.call(['acp','jobs','list','--workspace-name','share-space-01e',
        '--display-name',oldplan['name'],'-o','json']))
    assert not any(j['state'] in ('INIT','QUEUEING','STARTING','RUNNING') for j in peers)
    mod.ROOT=ROOT;mod.verify=verify
    mod.main()
