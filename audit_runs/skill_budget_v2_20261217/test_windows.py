from intervention import Window
from common import *
def state(*hands,d=.10,opening=False):
    return dict(objects=[dict(xyz=[0,0,.8 if h else .7],support=not h,hands=list(h),distance=d) for h in hands],
                opened=dict(left=opening,right=False))
def trace(task,seq):
    w=Window(task)
    return [i for i,s in enumerate(seq) if w.update(i,s)['eligible']]
def test():
    for task in START:
        for arm in ARMS: bank(task,arm)
        if SKILL[task]=='press':
            f=lambda d: dict(dist=dict(left=d,right=.4))
            assert trace(task,[f(.2),f(.11),f(.09),f(.05),f(.14),f(.16),f(.1)])==[1,2,3,4]
        elif SKILL[task]=='align':
            assert trace(task,[state([]),state(['right'],d=.22),state(['right']),state(['right']),state([]),state(['right'])])==[2,3]
        else:
            l,r,b=['left'],['right'],['left','right']
            assert trace(task,[state([],[]),state(l,r)]+[state(b,r)]*6+[state(r,r),state(b,r)])==list(range(2,8))
            assert trace(task,[state([],[]),state(l,r),state(l,r),state([],[])])==[]
            assert trace(task,[state([]),state(l),state(b),state(b,opening=True)])==[2]
    print('10 task window checks passed')
if __name__=='__main__': test()
