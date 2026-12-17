"""Join all three analyses by exact source episodes and verify evidence links."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def read(name):return json.loads((ROOT/name).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    catalog=read('CATALOG.json')
    cold=read('cold_start_events.json')['cases']
    mid=read('mid_events.json')['cases']
    actions=read('action_geometry.json')['representatives']
    cold_map={(str(Path(x['baseline']).resolve()),str(Path(x['upgrade']).resolve())):x for x in cold}
    mid_map={(str(Path(x['low_path']).resolve()),str(Path(x['high_path']).resolve())):x for x in mid}
    action_map={(str(Path(x['source_control']).resolve()),str(Path(x['source_intervention']).resolve())):x for x in actions}
    lines=['# 11个救回案例的视频与事件证据','',
           '每组左／baseline为全程97，右／upgrade为局部升到165。图中帧号按高层动作命令对齐；不同分支未必处于同一物理时刻或同一任务阶段。', '',
           '视频结束后的黑块明确表示没有后续画面，没有用末帧伪造延续。', '']
    joined=[]
    for row in catalog['rescues']:
        rep=row['representative']
        key=(str(Path(rep['control_path']).resolve()),str(Path(rep['intervention_path']).resolve()))
        assert key in action_map and ((key in cold_map) != (key in mid_map))
        for p,h in ((key[0],rep['control_sha256']),(key[1],rep['intervention_sha256'])):
            assert sha(p)==h
        for video in row['videos'].values():
            assert Path(video['path']).is_file() and sha(video['path'])==video['sha256']
        tag=f"{row['rescue_id']} · {row['task']} · {row['source_root']}/scene{row['canonical_scene_id']}"
        lines += [f'## {tag}', '',
            f"升级位置：{[i+1 for i in rep['high_indices0']]}；全97失败，升级后成功。", '',
            f"[全97视频]({row['videos']['baseline']['path']}) · [局部升级视频]({row['videos']['upgrade']['path']})", '']
        if key in cold_map:
            data=cold_map[key]
            source='cold_start_events.json'
            prefix=data['evidence_prefix']
            candidates=sorted((ROOT/'evidence/cold_start').glob(str(prefix)+'*.jpg'))
            # Add the refined event sheets for each non-alarm task.
            candidates+=sorted((ROOT/'evidence/cold_start').glob(row['task']+'_event*.jpg'))
            candidates=list(dict.fromkeys(candidates))
            lines.append('[首plan事件分析](cold_start_events.md)')
        else:
            data=mid_map[key]
            source='mid_events.json'
            candidates=sorted((ROOT/'evidence/mid').glob(data['id']+'*.jpg'))
            lines.append('[中途／前两plan事件分析](mid_events.md)')
        assert candidates, tag
        lines += ['', ' · '.join(f'[{p.stem}]({p.relative_to(ROOT)})' for p in candidates), '']
        joined.append(dict(rescue_id=row['rescue_id'],task=row['task'],scene_key=row['scene_key'],
            source_root=row['source_root'],canonical_scene_id=row['canonical_scene_id'],
            representative_source_paths=list(key),event_record_source=source,
            event_evidence=data,action_metrics=action_map[key]['first_upgrade_metrics'],
            evidence_images=[str(p.relative_to(ROOT)) for p in candidates]))
    assert len(joined)==11
    (ROOT/'EVIDENCE_INDEX_ZH.md').write_text('\n'.join(lines)+'\n')
    summary=dict(tasks=7,scenes=11,cold_start_only_scenes=5,first_two_plan_scenes=1,later_plan_scenes=5,
        first_upgrade_close_threshold_changed_cases=0,
        task_event_conclusion='Early local compute changes can precede much later task-event differences; upgrade phase is not a label of failure phase.',
        not_established=['unique physical cause','online budget signal','late failure-adjacent upgrade effectiveness','unbiased population SR'],
        cases=joined)
    (ROOT/'ANALYSIS_SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    manifest={str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*'))
              if p.is_file() and '__pycache__' not in p.parts and p.name!='MANIFEST.json' and p.suffix!='.log'}
    (ROOT/'MANIFEST.json').write_text(json.dumps(dict(files=manifest),ensure_ascii=False,indent=2)+'\n')
    print(f'VERIFIED: {len(joined)} scene pairs; {len(manifest)} artifacts; all source episodes and 22 videos hashed')


if __name__=='__main__':main()
