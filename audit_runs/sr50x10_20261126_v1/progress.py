"""Report validated static and dynamic rollouts for the expanded 500-scene suite."""
import argparse
from collections import Counter
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from worker import ROOT, ACS, BAC, DYNAMIC, TOTAL_SHARDS

NAMES = {'full300':'原版 FastWAM', 'bac75':'完整 BAC75，每任务单独建表',
         'shared50':'ACS97，50 任务共享表', 'task97':'ACS97，每任务单独建表',
         'fixed97':'动态预算对照，原固定 97', 'action_budget':'动作＋本体动态预算',
         'rgb_action_budget':'RGB＋动作＋本体动态预算'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_report(scope):
    folder = ROOT/'jobs'/scope
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'progress.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        branches = []
        if scope in ('static','both'):
            branches.extend([ACS, BAC])
        if scope in ('dynamic','both'):
            branches.append(DYNAMIC)
        keys = {}
        total, won, reused = Counter(), Counter(), Counter()
        for path in branches:
            spec=json.loads((path/'PROTOCOL.json').read_text())
            manifest=digest(path/'MANIFEST.json')
            for a in spec['arms']:
                keys[a] = {}
            for receipt in (path/'runs').glob('*/search/episodes/[0-9][0-9][0-9][0-9].json'):
                r=json.loads(receipt.read_text())
                task,sc,a=r['task'],r['canonical_scene_id'],r['case']['arm']
                assert a in spec['arms'] and task in spec['tasks'] and 0<=sc<10
                key=(task,sc)
                assert key not in keys[a] and r['manifest_sha256']==manifest and type(r['success']) is bool
                assert r['pair_sha256']==digest(ACS/'pairs'/task/f'{sc:04d}.json')
                keys[a][key]=r['success']
                total[a]+=1
                won[a]+=r['success']
                reused[a]+=int(bool(r.get('imported_from') or r.get('reused_from')))
        lines=['# RoboTwin 50 任务 × 10 场景闭环评估','',dt.datetime.now().astimezone().isoformat(timespec='seconds'),
               '', '每种方法覆盖同一批 500 个初始场景。前两场的已有回执在场景与策略校验后计入。其余计数随闭环完成而更新。',
               '', '| 方法 | 已完成 / 500 | 复用历史 | 新增完成 | 成功 / 已完成 |','|---|---:|---:|---:|---:|']
        for a,name in NAMES.items():
            if a in keys:
                rate=f'{won[a]}/{total[a]}（{won[a]/total[a]:.1%}）' if total[a] else '—'
                lines.append(f'| {name} | {total[a]}/500 | {reused[a]} | {total[a]-reused[a]} | {rate} |')
        if 'shared50' in keys and 'fixed97' in keys:
            shared = json.loads((ACS/'SCHEDULES.json').read_text())['shared50']['mask']
            bank = json.loads((DYNAMIC/'SCHEDULES.json').read_text())['arms']
            assert shared == next(m['mask'] for m in bank if m['calls'] == 97)
            static_control, dynamic_control = keys['shared50'], keys['fixed97']
            overlap = static_control.keys() & dynamic_control.keys()
            conflicts = sum(static_control[k] != dynamic_control[k] for k in overlap)
            lines.extend(['', '**共享固定 97 基线。** 静态和动态两轮共用这项策略。七个执行分组对应六种策略。'])
            if conflicts:
                lines.append(f'两轮在 {len(overlap)} 个共同场景中有 {conflicts} 个成功判定不同，分别保留各轮的配对结果。')
            else:
                merged = static_control | dynamic_control
                if merged:
                    lines.append(f'按当前已完成场景去重，基线成功 {sum(merged.values())}/{len(merged)}'
                                 f'（{sum(merged.values())/len(merged):.1%}），含 {len(overlap)} 个已重复执行的场景。')
        for label, arms in [('静态四组',('full300','bac75','shared50','task97')),
                            ('动态三组',('fixed97','action_budget','rgb_action_budget'))]:
            if all(a in keys for a in arms):
                common=set.intersection(*(set(keys[a]) for a in arms))
                lines.extend(['',f'**{label}**已有 {len(common)}/500 个共同场景。'])
                if common:
                    lines.append('按共同场景计，'+'，'.join(f'{NAMES[a]} {sum(keys[a][k] for k in common)}/{len(common)}' for a in arms)+'。')
        lines += ['', '| SCO 分片 | 作业号 | 最近一次查询状态 |','|---|---|---|']
        for i in range(TOTAL_SHARDS):
            status=folder/f's{i}/STATUS.json'
            job=json.loads(status.read_text()) if status.is_file() else {}
            lines.append(f'| s{i} | {job.get("job","—")} | {job.get("state","—")} |')
        with NamedTemporaryFile(mode='w',dir=folder,delete=False) as tmp:
            tmp.write('\n'.join(lines)+'\n')
        os.replace(tmp.name,folder/'REPORT_ZH.md')
        print(json.dumps({'completed':total,'reused':reused,'success':won},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scope',choices=['static','dynamic','both'])
    make_report(p.parse_args().scope)
