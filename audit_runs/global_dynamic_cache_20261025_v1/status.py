import json
from datetime import datetime,timezone
from common import ROOT,read,dump,checked
from submit import call


def main():
    result=dict(checked_at=datetime.now(timezone.utc).isoformat(),jobs={},selector_ready=bool(checked(ROOT/'selector')),
        experiment_complete=bool(checked(ROOT/'results')))
    for group in ('development','test'):
        p=ROOT/'jobs'/group
        if not (p/'submission.json').exists():result['jobs'][group]=dict(state='NOT_SUBMITTED');continue
        jid=read(p/'submission.json')['name']
        j=json.loads(call(['acp','jobs','describe',jid,'--workspace-name','share-space-01e']))
        value=dict(job=jid,state=j['state'])
        if (p/'PROGRESS.json').exists():value['progress']=read(p/'PROGRESS.json')
        if (p/'RESULT.json').exists():value['result']=read(p/'RESULT.json')
        logs=sorted((p/'logs').glob('*.log'),key=lambda f:f.stat().st_mtime)
        if logs:value['tail']=logs[-1].read_text(errors='replace').splitlines()[-6:]
        result['jobs'][group]=value
    dump(ROOT/'STATE.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
