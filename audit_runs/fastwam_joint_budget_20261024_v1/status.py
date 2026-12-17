"""Read only this run's exact jobs, saving a concise non-secret status record."""
import subprocess
import json
from datetime import datetime, timezone
from job_support import ROOT, read, dump
from submit import SCO


def main():
    states = {}
    for kind in ('full','global25','global50'):
        folder = ROOT/'jobs'/kind
        if not (folder/'submission.json').exists():
            states[kind] = dict(state='NOT_SUBMITTED')
            continue
        jid = read(folder/'submission.json')['name']
        result = subprocess.run([SCO,'--profile','loop','acp','jobs','describe',jid,
                                 '--workspace-name','share-space-01e'],
                                capture_output=True,text=True,timeout=90,check=True)
        job = json.loads(result.stdout)
        value = dict(job=jid, state=job['state'], display_name=job['display_name'])
        logs = sorted((folder/'logs').glob('*.log'),key=lambda p:p.stat().st_mtime)
        if logs:
            lines = logs[-1].read_text(errors='replace').splitlines()
            value['progress'] = [s for s in lines if s.startswith(('NATIVE_REFERENCE','OPTIMIZED_REFERENCE',
                               'METHOD_DONE','COARSE_DONE','COMPLETE','ANALYSIS_'))][-3:]
            value['log'] = str(logs[-1])
        else:
            value['progress'] = []
        if (folder/'RESULT.json').exists():
            value['result'] = read(folder/'RESULT.json')
        states[kind] = value
    data = dict(checked_at=datetime.now(timezone.utc).isoformat(), jobs=states,
                analysis_ready=(ROOT/'RESULTS.json').exists())
    dump(ROOT/'STATE.json',data)
    print(json.dumps(data,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
