import sys
from common import ARMS,receipt,read,validate

task,start=sys.argv[1],int(sys.argv[2])
for scene in range(start,start+5):
    for arm in ARMS:
        p=receipt(arm,task,scene)
        if not p.exists():
            sys.exit(1)
        validate(read(p))
print("verified",task,start,start+4)
