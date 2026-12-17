import json
from datetime import datetime,timezone
from run_common import RECOVERY as ROOT,read,write
from submit import call

def main():
    result=dict(checked_at=datetime.now(timezone.utc).isoformat(),jobs={},complete=(ROOT.parent/'results/COMPLETE.json').exists())
    for i in (0,2,3):
        p=ROOT/'jobs'/str(i)
        if not (p/'submission.json').exists():result['jobs'][str(i)]={'state':'NOT_SUBMITTED'};continue
        jid=read(p/'submission.json')['name']
        j=json.loads(call(['acp','jobs','describe',jid,'--workspace-name','share-space-01e']))
        row=dict(job=jid,state=j['state'])
        for f in ('PROGRESS.json','FAILURE.json','COMPLETE.json'):
            if (p/f).exists():row[f]=read(p/f)
        logs=sorted((p/'attempts').glob('*/worker.log'),key=lambda f:f.stat().st_mtime)
        if logs:row['tail']=logs[-1].read_text(errors='replace').splitlines()[-4:]
        result['jobs'][str(i)]=row
    write(ROOT/'STATE.json',result);print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
