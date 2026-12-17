"""Causal first-attempt detector. A single read per plan, never advance physics."""
import math
import random
from common import BUDGET,SKILL,read,receipt,sha
from stage_observer import entity_id,name_of,vector

PRESS={'click_alarmclock':('alarm',0),'press_stapler':('stapler',2),'click_bell':('bell',0)}
OBJECT={'handover_block':'box','handover_mic':'microphone','hanging_mug':'mug',
        'place_mouse_pad':'mouse','rotate_qrcode':'qrcode','place_fan':'fan'}
SIDES=('left','right')

def contacts(env,objects):
    roles={entity_id(env.table):'table'}
    for a in env.scene.get_all_actors():
        if name_of(a)=='ground': roles[entity_id(a)]='ground'
    for side in SIDES:
        robot=env.robot
        ids={entity_id(j.child_link) for j,*_ in getattr(robot,side+'_gripper')}
        names=getattr(robot,side+'_fix_gripper_name',[])
        names={names} if isinstance(names,str) else set(names)
        for link in getattr(robot,side+'_entity').get_links():
            if entity_id(link) in ids or name_of(link) in names:
                roles[entity_id(link)]=side
        assert side in roles.values()
    hits={entity_id(o):set() for o in objects}
    assert len(hits)==len(objects)
    for c in env.scene.get_contacts():
        if not c.points: continue
        a,b=(entity_id(x.entity) for x in c.bodies)
        for i,j in ((a,b),(b,a)):
            if i in hits and j in roles: hits[i].add(roles[j])
    return [hits[entity_id(o)] for o in objects]

def snapshot(env,task):
    if task in PRESS:
        key,k=PRESS[task]
        point=vector(getattr(env,key).get_contact_point(k)[:3],3)
        return dict(target=point,dist={s:math.dist(point,getattr(env.robot,'get_'+s+'_tcp_pose')()[:3]) for s in SIDES})
    objects=env.bottles if task=='put_bottles_dustbin' else [getattr(env,OBJECT[task])]
    rows=[]
    for obj,hit in zip(objects,contacts(env,objects)):
        p=vector(obj.get_pose().p,3)
        row=dict(xyz=p,hands=sorted(hit.intersection(SIDES)),support=bool(hit.intersection(('table','ground'))))
        if SKILL[task]=='align':
            if task=='hanging_mug':
                target=env.rack.get_functional_point(0)[:3]
                current=obj.get_functional_point(0)[:3]
            else:
                target=env.target_pose[:3]
                current=p
            row.update(distance=math.dist(target,current),target=vector(target,3),quat=vector(obj.get_pose().q,4))
        rows.append(row)
    return dict(objects=rows,opened={s:bool(getattr(env,'is_'+s+'_gripper_open')()) for s in SIDES})

class Window:
    def __init__(self,task):
        self.task=task
        self.skill=SKILL[task]
        self.entry=self.exit=self.side=self.obj=self.initial=self.prev=None
        self.holders={}
        self.transferred=self.dropped=False
        self.reason=None

    def update(self,i,state,terminal=False):
        if self.initial is None: self.initial=state
        reason=None
        if self.skill=='press':
            d=state['dist']
            side=self.side or min(d,key=d.get)
            if self.entry is None and not terminal and i and d[side]<=.12 and self.prev['dist'][side]-d[side]>=.002:
                self.side,self.entry=side,i
            if self.entry is not None and d[side]>.15: reason='withdrawn'
        else:
            for j,row in enumerate(state['objects']):
                if self.obj is not None and j!=self.obj: continue
                hands=row['hands']
                free=not row['support']
                lifted=free and row['xyz'][2]-self.initial['objects'][j]['xyz'][2]>=.02
                if self.skill=='handover':
                    if self.entry is None:
                        if not free: self.holders.pop(j,None)
                        if lifted and len(hands)==1: self.holders[j]=hands[0]
                        if not terminal and i and free and len(hands)==2 and j in self.holders:
                            self.obj,self.side,self.entry=j,self.holders[j],i
                    if self.entry is not None:
                        if lifted and len(hands)==1 and self.side not in hands: self.transferred=True
                        if not free and not self.transferred: self.dropped=True
                        if not free: reason='support'
                        elif len(hands)!=2: reason='dual_contact_ended'
                        elif state['opened'][self.side]: reason='giver_open'
                else:
                    if self.entry is None and i and not terminal and lifted and len(hands)==1:
                        side=hands[0]
                        if self.task=='hanging_mug' and side!='right': continue
                        if row['distance']<=.15 and not state['opened'][side]:
                            self.obj,self.side,self.entry=j,side,i
                    if self.entry is not None:
                        if state['opened'][self.side]: reason='release'
                        elif self.side not in hands: reason='lost_contact'
                        elif row['distance']>.19: reason='withdrawn'
        if self.entry is not None and self.exit is None and i>self.entry and (reason or terminal):
            self.exit,self.reason=i,reason or 'terminal'
        self.prev=state
        return dict(skill=self.skill,eligible=self.entry is not None and self.exit is None and not terminal,
                    entry=self.entry,exit=self.exit,exit_reason=self.reason,side=self.side,
                    object_index=self.obj,receiver_only_lifted=self.transferred,
                    drop_before_transfer=self.dropped,state=state)

def reference(task,scene,pair_hash):
    path=receipt('local300',task,scene)
    other=read(path)
    assert other['pair_sha256']==pair_hash
    count=sum(p['budget']==300 for p in other['plans'])
    start=random.Random('skill-v2/'+pair_hash).randint(1,other['replans']-count)
    return dict(sha256=sha(path),indices=list(range(start,start+count)),horizon=other['replans'])

class Controller:
    def __init__(self,arm,task,scene,pair_hash,env):
        self.arm,self.task,self.env,self.n=arm,task,env,0
        self.window=Window(task)
        self.reference=reference(task,scene,pair_hash) if arm=='random300' else None
    def decide(self,index):
        assert self.n==index
        self.n+=1
        row=self.window.update(index,snapshot(self.env,self.task))
        high=index in self.reference['indices'] if self.reference else row['eligible']
        return dict(**row,arm=self.arm,plan_index=index,budget=BUDGET[self.arm] if high else 68)
    def finish(self):
        return self.window.update(self.n,snapshot(self.env,self.task),True)
