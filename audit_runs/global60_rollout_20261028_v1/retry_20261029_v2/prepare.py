"""Pin unchanged evaluation and finite dependency-aware resume orchestration."""
import ast
from retry_common import *

def main():
    assert not (ROOT/'MANIFEST.json').exists()
    # Only orchestration time allowance differs; no evaluator or policy changes.
    for name,old,replacement in [
        ('producer_resume.py',SOURCE/'producer_run_shard.py',"Dependency producer exceeded6hours"),
        ('global60_resume.py',PARENT/'run_shard.py',"Task/method exceeded6hours")]:
        expected=old.read_text().replace("if time.time()-start>10800:raise TimeoutError('Task/method exceeded3hours')",
             f"if time.time()-start>21600:raise TimeoutError('{replacement}')")
        assert (ROOT/name).read_text()==expected,name
    for p in ROOT.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    from launch import phases
    assert [v[0] for v in phases(2)]==['global60']
    assert [v[0] for v in phases(3)]==['canonical_full','global60']
    preserve={};counts={}
    for task in read(PARENT/'PROTOCOL.json')['tasks']:
        files=sorted((PARENT/'runs'/task/'global60_cg/episodes').glob('*.json'))
        counts[task]=len(files)
        for p in files:preserve[str(p)]=sha(p)
    assert sum(counts.values())==191,counts
    for p in (CANONICAL/'pairs/put_bottles_dustbin').glob('*.json'):preserve[str(p)]=sha(p)
    for p in (CANONICAL/'runs/put_bottles_dustbin/full_cg/episodes').glob('*.json'):preserve[str(p)]=sha(p)
    write(ROOT/'RESUME.json',dict(completed_global60=191,remaining_global60=49,
        completed_by_task=counts,remaining_by_task=dict(open_microwave=9,open_laptop=20,put_bottles_dustbin=20),
        preserved_records=preserve,dependency='shard3 produces missing canonical dustbin Full then runs Global60',
        host_timeout_change='Per task timeout3h to6h; overall job12h; inference/evaluator/admission unchanged',
        no_global25_or75_evaluation=True,automatic_retries=0))
    write(ROOT/'LOCAL_VALIDATION.json',dict(passed=True,checks=[
        'Source exact comparison: only host task timeout changed; evaluator and inference unchanged',
        'Python source syntax and phase ordering: shard2 only continuation; shard3 producer before consumer',
        '191completed Global60 records and existing dustbin records preserved by SHA',
        'Existing admission loader verified dustbin pairs and Full record/video hashes']))
    pins={};seen=set()
    def pin(p,h=None):
        p=Path(p);actual=sha(p);assert h is None or h==actual,p
        assert str(p) not in pins or pins[str(p)]==actual,p
        pins[str(p)]=actual
    def expand(path):
        path=Path(path)
        if path in seen:return
        seen.add(path);pin(path);m=read(path)
        for p,h in m['files'].items():
            assert p not in pins or pins[p]==h,p
            pins[p]=h
        for p in m.get('dependency_manifests',[]):expand(p)
    expand(PARENT/'MANIFEST.json');expand(SOURCE/'MANIFEST.json')
    for p in [*ROOT.glob('*.py'),*ROOT.glob('*.sh'),*ROOT.glob('*.json'),*ROOT.glob('jobs/*/plan.json')]:pin(p)
    for p,h in preserve.items():pin(p,h)
    write(ROOT/'MANIFEST.json',dict(files=pins))
    print('SEALED_RETRY',len(pins),'files',flush=True)

if __name__=='__main__':main()
