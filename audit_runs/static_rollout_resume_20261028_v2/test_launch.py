"""Dependency handoff must fail closed before launching a consumer."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import launch

def check(name,fail=False,incomplete=False):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);original=root/'parent';calls=[]
        class Process:
            def __init__(self,args,**kwargs):
                self.args=args;calls.append(args);self.pid=123456
                self.code=1 if fail and 'producer_worker.sh' in args[1] else 0
                if self.code==0 and 'producer_worker.sh' in args[1] and not incomplete:
                    p=original/'pairs/put_bottles_dustbin';p.mkdir(parents=True)
                    for i in range(20):(p/f'{i:04d}.json').write_text('{}')
            def wait(self,timeout):return self.code
            def poll(self):return self.code
        with patch.object(launch,'ROOT',root),patch.object(launch,'ORIGINAL',original),patch.object(launch,'verify',lambda:None),patch.object(launch.subprocess,'Popen',Process),patch.object(launch.signal,'signal',lambda *a:None):
            error=None
            try:launch.main(name)
            except AssertionError as e:error=e
        if fail or incomplete:
            assert error is not None and len(calls)==1
            assert json.loads((root/'jobs/global25/FAILURE.json').read_text())['phase']=='canonical_full'
            assert not (root/'jobs/global25/COMPLETE.json').exists()
        else:
            assert error is None
            assert len(calls)==(2 if name=='global25' else 1)
            assert (root/'jobs'/name/'COMPLETE.json').exists()
            if name=='global75':assert all('producer_worker.sh' not in c[1] for c in calls)

if __name__=='__main__':
    check('global25');check('global25',fail=True);check('global25',incomplete=True);check('global75')
    launch.write(launch.ROOT/'LOCAL_VALIDATION.json',dict(passed=True,checks=[
        'Global25 consumer launched only after producer success AND all20 canonical pair paths exist',
        'Producer failure stops consumer and emits explicit dependency failure',
        'Successful producer exit with incomplete canonical pairs also blocks consumer',
        'Global75 launches only its own fixed arm and never writes canonical scenes']))
    print('DEPENDENCY_HANDOFF_TESTS_PASSED')
