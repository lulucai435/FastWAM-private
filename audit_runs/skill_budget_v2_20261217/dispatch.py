"""Four identical independent workers drain the same AFS queue under file locks."""
import fcntl, os, subprocess, sys, time
from common import *
ORDER=('handover_mic','click_alarmclock','place_mouse_pad','put_bottles_dustbin',
       'handover_block','click_bell','hanging_mug','press_stapler','rotate_qrcode','place_fan')
assert set(ORDER)==set(START)
QUEUE=ROOT/'queue'
def complete(t,start):
    return QUEUE/f'{t}-{start}.done'
def verify(t,start):
    rows=[]
    for i in ([PILOT] if start==PILOT else range(start,start+5)):
        for a in ARMS:
            path=receipt(a,t,i)
            if not path.exists(): return False
            ep=read(path)
            assert (ep['task'],ep['arm'],ep['episode_id'])==(t,a,i)
            validate(ep)
            rows.append(dict(scene=i,arm=a,entered=any(p['decision']['eligible'] for p in ep['plans']),
                             high=sum(p['budget']>68 for p in ep['plans']),sha256=sha(path)))
    write(complete(t,start),rows)
    return True

def ready(t):
    if not complete(t,PILOT).exists(): return False
    return any(complete(k,PILOT).exists() and read(complete(k,PILOT))[0]['entered']
               for k in SKILLS[SKILL[t]])

def run():
    QUEUE.mkdir(exist_ok=True)
    for start in [PILOT,*range(0,100,5)]:
        for t in ORDER:
            done=complete(t,start)
            if done.exists() or (start!=PILOT and not ready(t)): continue
            with done.with_suffix('.lock').open('a') as lock:
                try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError: continue
                if done.exists() or verify(t,start): continue
                print(time.ctime(),'START',t,start,flush=True)
                out=Path(os.environ['SR_OUTPUT'])/f'{t}-{start}'
                out.mkdir(exist_ok=True)
                env=dict(os.environ,SR_TASK=t,SR_OUTPUT=str(out),SR_ARM='fixed68')
                for trial in range(2):
                    with (out/f'run{trial}.log').open('w') as log:
                        rc=subprocess.call(['bash','runtime_env.sh',str(ROOT/'run.py'),str(start)],
                              env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                    if verify(t,start): break
                    print('attempt failed',t,start,rc,flush=True)
                else:
                    write(done.with_suffix('.error'),dict(log=str(out),rc=rc))
                    raise RuntimeError((t,start,'see',str(out)))
                print(time.ctime(),'VERIFIED',t,start,flush=True)
    for skill,tasks in SKILLS.items():
        if all(complete(t,PILOT).exists() for t in tasks) and not any(ready(t) for t in tasks):
            raise RuntimeError('No pilot entered '+skill)
if __name__=='__main__': run()
