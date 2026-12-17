"""Scene-held-out physical-stage classification from existing policy inputs."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent/'stage_timing_shift_20261118_v1/runs'
TASKS = ('handover_block', 'hanging_mug')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def cohort():
    records = []
    for task in TASKS:
        for path in sorted((SOURCE/task/'search/episodes').glob('[0-9][0-9][0-9][0-9].json')):
            row = json.loads(path.read_text())
            if row['case']['arm'] == 'fixed97':
                records.append(dict(task=task, scene=row['case']['scene_id'],
                                    file=str(path), sha256=sha(path), plans=len(row['plans'])))
    assert len(records) == 12 and sum(r['plans'] for r in records) == 803
    return records


def motion_features(old, p, last_p):
    past, announced = old[:8], old[8:16]
    return np.concatenate([p, p-last_p, past[0]-last_p, past[-1]-past[0], announced[-1]-p,
                           announced.mean(axis=0)-p, past.std(axis=0), announced.std(axis=0)])


def rgb_features(image):
    assert image.shape == (1, 3, 384, 320) and np.isfinite(image).all()
    picture = image[0]
    views = (picture[:, :256], picture[:, 256:, :160], picture[:, 256:, 160:])
    return np.concatenate([v.reshape(3, 4, v.shape[1]//4, 4, v.shape[2]//4).mean((2,4)).ravel()
                           for v in views])


def labels(row):
    decision = row['decision']
    if not decision['state_known'] or not decision['metrics']:
        return None
    return [int(decision['eligible'][key]) for key in ('acquire_once','transport_once')]


def load_features(records, limit=None):
    rows, x_motion, x_rgb, targets = [], [], [], []
    feature_times = []
    for record in records:
        assert sha(record['file']) == record['sha256']
        episode = json.loads(Path(record['file']).read_text())
        previous = None
        for i, row in enumerate(episode['plans'][:limit]):
            assert row['planning_index'] == i and row['budget'] == 97
            assert sha(row['inputs_path']) == row['inputs_sha256']
            with np.load(row['inputs_path'],allow_pickle=False) as data:
                image = data['input_image']
                proprio = data['proprio'].reshape(14)
                action = data['action'].reshape(32,14)
            np.testing.assert_array_equal(action, np.asarray(row['action'], dtype=action.dtype))
            np.testing.assert_array_equal(proprio, np.asarray(row['proprio'], dtype=proprio.dtype).reshape(14))
            t0 = time.perf_counter()
            pooled = rgb_features(image)
            target = labels(row)
            if previous is not None and target is not None:
                old, last_p, last_rgb = previous
                motion = motion_features(old,proprio,last_p)
                x_motion.append(motion)
                x_rgb.append(np.concatenate([motion, pooled, pooled-last_rgb]))
                targets.append(target)
                rows.append(dict(task=record['task'],scene=record['scene'],plan=i))
                feature_times.append(1000*(time.perf_counter()-t0))
            previous = action, proprio, pooled
    return rows, (np.array(x_motion),np.array(x_rgb)), np.array(targets), feature_times


def model(x, y):
    mean, std = x.mean(0), x.std(0).clip(.01)
    x = (x-mean)/std
    def objective(weights):
        linear = x@weights[:-1]+weights[-1]
        err = expit(linear)-y
        penalty = .05*weights[:-1]
        loss = np.mean(np.logaddexp(0,linear)-y*linear)+.5*(penalty@weights[:-1])
        grad = np.r_[x.T@err/len(x)+penalty, err.mean()]
        return loss, grad
    fit = minimize(objective,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B')
    assert fit.success, fit.message
    w = fit.x
    return lambda v: expit(((v-mean)/std)@w[:-1]+w[-1])


def ap(y, scores):
    order = np.argsort(-scores,kind='stable')
    ys, ps = y[order],scores[order]
    ends = np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(y)-1]
    tp = np.cumsum(ys)[ends]
    return float(np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/tp[-1]) if tp[-1] else None


def evaluate(rows, features, targets, feature_times):
    scenes = np.array([r['scene'] for r in rows])
    names = ('approach_or_contact', 'transport_proxy')
    diagnostics = dict(rows=len(rows),feature_ms_p50=float(np.median(feature_times)),
                       feature_ms_p95=float(np.percentile(feature_times,95)),heads={})
    predictions = [dict(row) for row in rows]
    for k, name in enumerate(names):
        y = targets[:,k]
        for i,p in enumerate(predictions):
            p[name] = int(y[i])
        head = diagnostics['heads'][name] = dict(positives=int(y.sum()),prevalence=float(y.mean()))
        if len(np.unique(y)) < 2:
            continue
        for mode, x in zip(('action_proprio','action_proprio_rgb'),features):
            score = np.empty(len(y))
            selected = np.zeros(len(y),bool)
            for scene in np.unique(scenes):
                test = scenes == scene
                train = ~test
                assert len(np.unique(y[train])) == 2
                predict = model(x[train],y[train])
                threshold = np.quantile(predict(x[train]),1-y[train].mean())
                score[test] = predict(x[test])
                selected[test] = score[test] >= threshold
            tp = int(y[selected].sum())
            head[mode] = dict(AP=ap(y,score), selected=int(selected.sum()), true_positives=tp,
                              precision=tp/int(selected.sum()) if selected.any() else None,
                              recall=tp/int(y.sum()))
            for i,p in enumerate(predictions):
                p[f'{name}_{mode}_probability'] = float(score[i])
                p[f'{name}_{mode}_selected'] = int(selected[i])
    return diagnostics,predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    records = json.loads((ROOT/'COHORT.json').read_text())
    assert records == cohort()
    rows, x, y, times = load_features(records, limit=3 if args.smoke else None)
    if args.smoke:
        print('RGB_INPUT_SMOKE',len(rows),[v.shape for v in x],y.sum(axis=0).tolist())
        return
    metrics,predictions = evaluate(rows,x,y,times)
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    write_json(out/'RESULTS.json',metrics)
    with (out/'OOF.csv').open('w') as stream:
        writer = csv.DictWriter(stream,fieldnames=predictions[0].keys())
        writer.writeheader()
        writer.writerows(predictions)
    lines = ['# RGB 与动作识别操作阶段', '',
             f"两个任务、12 个场景、803 个原始 plan。剔除无历史或无有效标签后保留 {len(rows)} 个 plan。",
             '按场景留出。输入使用当前本体状态、上一段动作及可选的当前与上一帧三路 RGB。', '',
             '| 仿真阶段代理 | 正例数 | 动作＋本体 AP | RGB＋动作＋本体 AP |',
             '|---|---:|---:|---:|']
    for name, r in metrics['heads'].items():
        precision = [r.get(m,{}).get('AP') for m in ('action_proprio','action_proprio_rgb')]
        ap_labels = ['–' if v is None else f'{v:.3f}' for v in precision]
        lines.append(f"| {name} | {r['positives']} | {' | '.join(ap_labels)} |")
    lines += ['', '标签来自仿真接近和搬运规则。评估目标是阶段可辨识性。']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    print('RGB_PHASE_COMPLETE',json.dumps(metrics),flush=True)


if __name__ == '__main__':
    main()
