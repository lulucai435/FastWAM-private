"""Predict previously untested windows before running their interventions."""
import hashlib
import json
from pathlib import Path

from evaluate import ROOT, read, write, select_rule, apply_rule, fit_ridge, ridge_predict
from features import extract_features


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    experiment = ROOT.parent/'rescue_timing_contrast_20261119_v1'
    cases = read(experiment/'CASES.json')
    dataset = read(ROOT/'PAIRS.json')
    metadata = read(ROOT/'RESULTS.json')
    training_pool = [r for r in dataset if len(r['high_indices0']) == 1
                     and r['plan_index0'] > 0 and r['has_physics']]
    predictions=[]
    groups=metadata['feature_groups']
    for task, task_cases in cases['tasks'].items():
        for case in task_cases:
            source=case['source_control']
            path=source['path']
            assert digest(path)==source['sha256']
            control=read(path)
            scene=f"{task}:{control['pair_sha256']}"
            index=case['start']
            assert not any(r['scene_key']==scene and r['high_indices0']==[index] for r in dataset), 'Window already tested'
            train=[r for r in training_pool if r['scene_key'] != scene]
            values=extract_features(control['plans'], index)
            values['plan_number1']=float(index+1)
            models={}
            for name, names in groups.items():
                rule=select_rule(train,names)
                models['threshold_'+name]=dict(select=apply_rule(rule,values),rule=rule)
            for name in ('history_proprio','geometry','local_alignment','all_signals_without_plan_index'):
                model=fit_ridge(train, groups[name])
                score=ridge_predict(model,values)
                models['ridge_'+name]=dict(select=score>0.05,score=score,model=model)
            predictions.append(dict(task=task,case_id=case['case_id'],scene_key=scene,plan_number1=index+1,
                source_control=source,input_sha256=control['plans'][index]['input_sha256'],
                features=values,models=models,train_scene_count=len({r['scene_key'] for r in train}),
                train_pair_ids=[r['pair_id'] for r in train]))
    result=dict(
        purpose='Freeze exploratory predictions for NEW window interventions before GPU execution',
        scope='Previously exposed initial scenes; exclude all old labels from target scene when fitting each model',
        not_claimed='Not a new-scene generalization test or a deployed budget policy; all windows run regardless of predictions',
        source_hashes={str(p):digest(p) for p in [experiment/'CASES.json', ROOT/'PAIRS.json',
            ROOT/'features.py', ROOT/'evaluate.py', Path(__file__)]}, predictions=predictions)
    output=experiment/'FROZEN_PREDICTIONS.json'
    if output.exists():
        assert read(output)==result,'Refusing to overwrite different frozen predictions'
    else:
        write(output,result)
    print(json.dumps({'windows':len(predictions),'output':str(output),'sha256':digest(output)},ensure_ascii=False))


if __name__=='__main__':
    main()
