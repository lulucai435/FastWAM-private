import json
from datetime import datetime,timezone
from common import ROOT,read,dump
from submit import call


def main():
    jid=read(ROOT/'submission.json')['name']
    job=json.loads(call(['acp','jobs','describe',jid,'--workspace-name','share-space-01e']))
    state=dict(job=jid,state=job['state'],checked_at=datetime.now(timezone.utc).isoformat())
    logs=sorted((ROOT/'logs').glob('*.log'),key=lambda p:p.stat().st_mtime)
    if logs:
        lines=logs[-1].read_text(errors='replace').splitlines()
        state['log']=str(logs[-1])
        state['progress']=[s for s in lines if s.startswith(('MANIFEST_','DATA_EPISODE','WARMED',
            'PAIRED_SWEEP','CAUSAL_FEATURES','COLLECTION_COMPLETE','ANALYSIS_COMPLETE'))][-5:]
        state['tail']=lines[-8:]
    if (ROOT/'RESULT.json').exists():state['result']=read(ROOT/'RESULT.json')
    dump(ROOT/'STATE.json',state)
    print(json.dumps(state,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
