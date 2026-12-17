import random
from common import read, receipt, sha
from stage_observer import StageObserver

class Controller:
    def __init__(self,arm,task,scene,pair_hash,env):
        self.arm = arm
        self.env = env
        self.observer = StageObserver(task)
        self.holder = None
        self.z0 = None
        self.entry = None
        self.ended = False
        self.reference = None
        self.transferred = False
        self.dropped = False
        if arm == 'random300':
            path = receipt('local300',task,scene)
            other = read(path)
            assert other['pair_sha256']==pair_hash
            count = sum(p['budget']==300 for p in other['plans'])
            start = random.Random('handover-v1/'+pair_hash).randint(1,other['replans']-count)
            self.reference = dict(sha256=sha(path),indices=list(range(start,start+count)),horizon=other['replans'])

    def observe(self,index):
        state = self.observer.observe(self.env)
        assert state["valid"] and state["contact_observation"]["complete"]
        roles = set(state["object_contact_roles"])
        hands = [s for s in ("left","right") if s+"_gripper" in roles]
        free = not roles.intersection({"ground","table","target"})
        z = state["object"]["pose"]["p"][2]
        if self.z0 is None:
            self.z0=z
        if self.holder is None and free and len(hands)==1 and z>=self.z0+.02:
            self.holder=hands[0]
        dual = len(hands)==2 and free
        if self.holder and self.entry is None and dual:
            self.entry=index
        if self.entry is not None:
            if not dual:
                self.ended=True
            if len(hands)==1 and self.holder not in hands and free and z>=self.z0+.02:
                self.transferred=True
            if not self.transferred and ('table' in roles or 'ground' in roles):
                self.dropped=True
        eligible = self.entry is not None and not self.ended and index<self.entry+3
        return dict(eligible=eligible,entry=self.entry,holder=self.holder,hands=hands,z=z,
                    roles=sorted(roles),receiver_only_lifted=self.transferred,drop_before_transfer=self.dropped)

    def decide(self,index):
        item=self.observe(index)
        budget=68
        if self.reference:
            if index in self.reference['indices']:
                budget=300
        elif self.arm.startswith('local') and item['eligible']:
            budget=int(self.arm[5:])
        return dict(**item, arm=self.arm,plan_index=index,budget=budget)

    def finish(self):
        return self.observe(self.env.take_action_cnt//8+1)
