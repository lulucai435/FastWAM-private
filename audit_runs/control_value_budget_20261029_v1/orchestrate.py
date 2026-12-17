"""Finite per-lane workflow; selection freezes before exploratory test processing."""
import argparse
import subprocess
import sys
from trial import ROOT, LANES, checked, dump, progress, seal, sha, verify


def run(script, *args):
    subprocess.run([sys.executable, '-u', str(ROOT/script), *args], check=True)


def main(lane):
    verify()
    job=ROOT/'jobs'/lane
    if checked(job):
        assert checked(ROOT/'evaluation'/lane)
        print('LANE_ALREADY_COMPLETE',lane,flush=True)
        return
    if lane=='functional':
        run('functional_collect.py','calibrate')
        run('functional_collect.py','development')
    else:
        run('readout.py','development')
    run('analyze.py','fit',lane)
    assert checked(ROOT/'fit'/lane)
    run('functional_collect.py' if lane=='functional' else 'readout.py','test')
    run('analyze.py','evaluate',lane)
    assert checked(ROOT/'evaluation'/lane)
    progress(lane,stage='complete',evaluation=str(ROOT/'evaluation'/lane/'RESULTS.json'))
    dump(job/'RESULT_POINTER.json',dict(evaluation=str(ROOT/'evaluation'/lane/'RESULTS.json'),
         selection_sha256=sha(ROOT/'fit'/lane/'SELECTION.json'),
         evaluation_receipt_sha256=sha(ROOT/'evaluation'/lane/'COMPLETE.json'),
         reused_exploratory_test=True,sr_measured=False,deployment_latency_measured=False))
    seal(job,['RESULT_POINTER.json'],state_receipts={str(ROOT/'evaluation'/lane/'COMPLETE.json'):sha(ROOT/'evaluation'/lane/'COMPLETE.json')})
    print('LANE_COMPLETE',lane,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('lane',choices=LANES)
    main(p.parse_args().lane)
