"""Label-blind geometry and exact scene-preserving MI reference analysis.

This script never supplies its globally fitted standardization/PCA to a
classifier. Its coordinates and clusters describe the fixed development set.
Scene-preserving label configurations are enumerated without duplicate draws.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 20261115
EPS = 1e-12


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mutual_info(codes, target):
    """Empirical I(three-bin X; binary Y), one value per column, in bits."""
    codes = np.asarray(codes, dtype=int)
    target = np.asarray(target, dtype=int)
    if codes.ndim == 1:
        codes = codes[:, None]
    if not set(np.unique(target)).issubset({0, 1}):
        raise ValueError('Binary target required')
    n, d = codes.shape
    counts = np.stack([np.stack([((codes == b) & (target[:, None] == y)).sum(0)
                                for y in (0, 1)], -1) for b in range(3)], 1).astype(float)
    joint = counts / n
    denom = joint.sum(-1, keepdims=True) * joint.sum(1, keepdims=True)
    terms = np.zeros_like(joint)
    valid = joint > 0
    terms[valid] = joint[valid] * np.log2(joint[valid] / denom[valid])
    return terms.sum((1, 2))


def discrete_mi(x, y):
    """Description only: empirical cluster-label association, in bits."""
    x, y = np.asarray(x), np.asarray(y)
    value = 0.0
    for a in np.unique(x):
        for b in np.unique(y):
            p = np.mean((x == a) & (y == b))
            if p:
                value += p * np.log2(p / (np.mean(x == a) * np.mean(y == b)))
    return float(value)


def quantile_codes(x):
    """Keep <=3 unique categories; otherwise fixed terciles without splitting ties."""
    x = np.asarray(x, dtype=float)
    codes = np.zeros(x.shape, dtype=np.int8)
    edges = []
    for j in range(x.shape[1]):
        col = x[:, j]
        unique = np.unique(col)
        if len(unique) <= 3:
            # A rare binary event remains a category even when both terciles
            # land on its common value. The upper category values are the
            # right-sided search boundaries and exactly reproduce this coding.
            e = unique[1:]
        else:
            e = np.unique(np.quantile(col, [1 / 3, 2 / 3]))
            e = e[(e > col.min()) & (e < col.max())]
        codes[:, j] = np.searchsorted(e, col, side='right')
        edges.append(e.tolist())
    return codes, edges


def exact_scene_labels(rows):
    """All distinct binary label arrangements preserving each scene's count."""
    y = np.asarray([int(r['delta_sr'] > 0) for r in rows], dtype=int)
    groups = list(dict.fromkeys(r['group'] for r in rows))
    choices, indices, group_info = [], [], []
    for group in groups:
        idx = np.asarray([i for i, r in enumerate(rows) if r['group'] == group])
        count = int(y[idx].sum())
        positive_sets = list(itertools.combinations(idx.tolist(), count))
        choices.append(positive_sets)
        indices.append(idx)
        group_info.append(dict(group=group, states=len(idx), rescues=count,
                               unique_binary_arrangements=len(positive_sets)))
    total = int(np.prod([len(v) for v in choices]))
    if total > 100000:
        raise ValueError('Enumeration exceeds fixed bounded development scope')
    permutations = []
    for combination in itertools.product(*choices):
        v = np.zeros(len(rows), dtype=np.int8)
        for positive_set in combination:
            v[list(positive_set)] = 1
        permutations.append(v)
    permutations = np.stack(permutations)
    if len({tuple(v) for v in permutations}) != total:
        raise AssertionError('Duplicate label configurations')
    identity = np.where(np.all(permutations == y[None], axis=1))[0]
    if len(identity) != 1:
        raise AssertionError('Observed arrangement missing or duplicated')
    return y, permutations, dict(groups=group_info, configurations=total,
         observed_configuration_index=int(identity[0]),
         minimum_possible_exact_tail_fraction=1 / total,
         exchangeability_limit='Within-scene plans have phase dependence. These are scene-composition-preserving reference rearrangements, not an established randomization test or independent significance claim.')


def standardize_pca(x):
    mean, std = x.mean(0), x.std(0)
    active = std > EPS
    standardized = (x - mean) / np.where(active, std, 1.0)
    standardized[:, ~active] = 0.0
    u, singular, vt = np.linalg.svd(standardized, full_matrices=False)
    ncomp = min(3, len(singular))
    coord = u[:, :ncomp] * singular[:ncomp]
    loadings = vt[:ncomp].copy()
    for k in range(ncomp):
        pivot = int(np.argmax(np.abs(loadings[k])))
        if loadings[k, pivot] < 0:
            coord[:, k] *= -1
            loadings[k] *= -1
    variance = singular ** 2
    ratios = variance[:ncomp] / variance.sum() if variance.sum() > EPS else np.zeros(ncomp)
    return standardized, coord, dict(mean=mean.tolist(), std=std.tolist(),
         active_columns=int(active.sum()), zero_variance_columns=np.where(~active)[0].tolist(),
         components=ncomp, explained_variance_ratio=ratios.tolist(),
         total_explained_variance=float(ratios.sum()), loadings=loadings.tolist(),
         fitting_scope='All rows in this family/cohort, without labels, for visualization and descriptive geometry only. Never used as classifier preprocessing.')


def distances(x):
    squared = np.maximum(np.sum(x * x, 1)[:, None] + np.sum(x * x, 1)[None] - 2 * x @ x.T, 0)
    euclidean = np.sqrt(squared)
    np.fill_diagonal(euclidean, 0)
    norm = np.linalg.norm(x, axis=1)
    valid = (norm[:, None] > EPS) & (norm[None] > EPS)
    cosine = np.zeros_like(euclidean)
    cosine[valid] = (x @ x.T)[valid] / (norm[:, None] * norm[None])[valid]
    cosine = np.clip(cosine, -1, 1)
    return euclidean, cosine, valid


def kmeans(x, requested_k=3, starts=20, seed=SEED):
    k = min(requested_k, len(np.unique(x, axis=0)))
    rng = np.random.default_rng(seed)
    best = None
    for start in range(starts):
        selected = [int(rng.integers(len(x)))]
        for _ in range(1, k):
            d = np.min(((x[:, None, :] - x[selected][None, :, :]) ** 2).sum(-1), axis=1)
            selected.append(int(rng.choice(len(x), p=d / d.sum())))
        centers = x[selected].copy()
        for iteration in range(100):
            d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
            assignment = d.argmin(1)
            counts = np.bincount(assignment, minlength=k)
            for empty in np.flatnonzero(counts == 0):
                eligible = counts[assignment] > 1
                errors = np.where(eligible, d[np.arange(len(x)), assignment], -1)
                move = int(np.argmax(errors))
                counts[assignment[move]] -= 1
                assignment[move] = empty
                counts[empty] += 1
            updated = np.stack([x[assignment == j].mean(0) for j in range(k)])
            change = np.linalg.norm(updated - centers)
            centers = updated
            if change <= 1e-10 * (1 + np.linalg.norm(centers)):
                break
        inertia = float(((x - centers[assignment]) ** 2).sum())
        if best is None or inertia < best['inertia']:
            order = sorted(range(k), key=lambda j: tuple(centers[j]))
            remap = np.empty(k, int)
            remap[order] = np.arange(k)
            best = dict(labels=remap[assignment], centers=centers[order], inertia=inertia,
                        chosen_start=start, iterations=iteration + 1)
    best.update(requested_k=requested_k, actual_k=k, starts=starts, seed=seed,
                selection='Minimum within-cluster squared distance only; outcome labels never consulted')
    return best


def tally(rows, field):
    values = [r[field] for r in rows]
    return {str(v): values.count(v) for v in dict.fromkeys(values)}


def geometry(x, rows, feature_names):
    z, coord, pca = standardize_pca(x)
    distance, pcacos, valid_pca_cos = distances(coord)
    _, feature_cos, valid_feature_cos = distances(z)
    clusters = kmeans(coord)
    nearest = []
    for i, row in enumerate(rows):
        allowed = np.asarray([r['group'] != row['group'] for r in rows])
        order = np.argsort(np.where(allowed, distance[i], np.inf), kind='stable')
        neighbors = [int(j) for j in order if allowed[j]][:3]
        nearest.append(dict(state_id=row['state_id'], delta_sr=row['delta_sr'],
            neighbors=[dict(state_id=rows[j]['state_id'], task=rows[j]['task'], group=rows[j]['group'],
                index=rows[j]['index'], delta_sr=rows[j]['delta_sr'],
                pca_euclidean=float(distance[i, j]), standardized_feature_cosine=float(feature_cos[i, j]) if valid_feature_cos[i, j] else None) for j in neighbors]))
    composition = []
    for label in range(clusters['actual_k']):
        members = [r for i, r in enumerate(rows) if clusters['labels'][i] == label]
        composition.append(dict(cluster=label, size=len(members), labels=tally(members, 'delta_sr'),
            tasks=tally(members, 'task'), scenes=tally(members, 'group'),
            first_plan_count=sum(r['index'] == 0 for r in members),
            plan_indices=[r['index'] for r in members], state_ids=[r['state_id'] for r in members]))
    labels = clusters['labels']
    for key in ('labels', 'centers'):
        clusters[key] = clusters[key].tolist()
    clusters['composition'] = composition
    clusters['descriptive_label_mi_bits'] = discrete_mi(labels, [r['delta_sr'] for r in rows])
    clusters['descriptive_task_mi_bits'] = discrete_mi(labels, [r['task'] for r in rows])
    clusters['descriptive_scene_mi_bits'] = discrete_mi(labels, [r['group'] for r in rows])
    clusters['inference'] = 'No cluster significance claim; k fixed3, no label-selected k or cluster mapping'
    return dict(feature_names=feature_names, pca=pca, coordinates=coord.tolist(),
        state_ids=[r['state_id'] for r in rows], pca_euclidean=distance.tolist(),
        pca_cosine=np.where(valid_pca_cos, pcacos, 0).tolist(), pca_cosine_valid=valid_pca_cos.tolist(),
        standardized_feature_cosine=np.where(valid_feature_cos, feature_cos, 0).tolist(),
        standardized_feature_cosine_valid=valid_feature_cos.tolist(),
        neighbors_excluding_same_scene=nearest, clustering=clusters)


def run(root):
    metadata = read(root / 'DATASET.json')
    rows = metadata['rows']
    with np.load(root / 'DATASET.npz', allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    cohorts, families, flat = {}, {}, []
    for name, config in metadata['families'].items():
        cohort = config['cohort']
        indices = [i for i, row in enumerate(rows) if cohort == 'all' or row.get('history_valid', row.get('history_available', False))]
        current = [rows[i] for i in indices]
        x = np.asarray(arrays[config['array_key']][indices], dtype=float)
        if x.shape != (len(current), len(config['feature_names'])) or not np.isfinite(x).all():
            raise ValueError(('Bad family matrix', name, x.shape))
        if cohort not in cohorts:
            y, perm, info = exact_scene_labels(current)
            cohorts[cohort] = dict(y=y, perm=perm, info=info, rows=current,
                                  candidate_null_max=np.zeros(len(perm)))
        c = cohorts[cohort]
        nuisance = set(config.get('nuisance_columns', []))
        signals = [j for j in range(x.shape[1]) if j not in nuisance]
        selected = signals or list(range(x.shape[1]))
        codes, edges = quantile_codes(x)
        values = np.stack([mutual_info(codes, target) for target in c['perm']])
        observed = values[c['info']['observed_configuration_index']]
        family_max = values[:, signals].max(1) if signals else np.zeros(len(values))
        if signals:
            c['candidate_null_max'] = np.maximum(c['candidate_null_max'], family_max)
        mi_rows = []
        for j, feature in enumerate(config['feature_names']):
            actual = float(observed[j])
            item = dict(family=name, cohort=cohort, feature=feature, nuisance=j in nuisance,
                empirical_mi_bits=actual, quantile_edges=edges[j], bins_used=int(len(np.unique(codes[:, j]))),
                coding='unique_categories' if len(np.unique(x[:, j])) <= 3 else 'fixed_terciles',
                configurations=len(values), null_mean_bits=float(values[:, j].mean()),
                observed_minus_null_mean_bits=float(actual - values[:, j].mean()),
                exact_reference_tail_fraction=float(np.mean(values[:, j] >= actual - 1e-12)),
                within_family_max_tail_fraction=float(np.mean(family_max >= actual - 1e-12)) if signals and j not in nuisance else None)
            mi_rows.append(item)
            flat.append(item)
        families[name] = dict(cohort=cohort, states=len(current), scene_count=len(set(r['group'] for r in current)),
            outcomes=tally(current, 'delta_sr'), features=x.shape[1], signal_features=len(signals),
            geometry_input='Signal columns only; baseline uses all columns if no signals',
            mutual_information=mi_rows,
            geometry=geometry(x[:, selected], current, [config['feature_names'][j] for j in selected]))
    for row in flat:
        null = cohorts[row['cohort']]['candidate_null_max']
        row['within_cohort_all_candidate_max_tail_fraction'] = None if row['nuisance'] else float(np.mean(null >= row['empirical_mi_bits'] - 1e-12))
    result = dict(input_files={str(root / name): sha(root / name) for name in ('DATASET.json', 'DATASET.npz')},
        protocol=dict(target='binary rescue delta_sr>0; harm remains separately described in neighbors/clusters',
            binning='At most3 unique values are kept as categories; otherwise fixed tercile edges, ties/extreme edges removed. Edges reproduce codes by right-sided search. Fitted without labels within full cohort for descriptive MI',
            permutation='All unique binary label configurations preserving rescue count in each task/scene, including observed configuration once; no Monte Carlo duplication',
            multiplicity='Within-family and within-cohort maxima over signal candidate features; nuisance controls reported separately; not corrected for earlier exploratory rounds or selection of representations',
            p_value_interpretation='Exact tail fractions of a scene-composition-preserving reference enumeration. Phase/temporal exchangeability is not established; no independent significance claim.',
            history='Separate cohort, no missing-history zero fill',
            geometry='Global standardization and PCA3 label-blind for description only, never reused by classifier; nearest3 exclude same scene; kmeans k3/20 starts/seed20261115 selected only by SSE'),
        cohorts={key:dict(**c['info'], states=len(c['rows']), outcomes=tally(c['rows'], 'delta_sr'),
                         null_max_candidate_mi_bits=c['candidate_null_max'].tolist()) for key, c in cohorts.items()},
        families=families)
    out = root / 'explore'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'EXPLORATION.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    with (out / 'mi_features.csv').open('w') as stream:
        fields = list(flat[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in flat:
            writer.writerow({**row, 'quantile_edges': json.dumps(row['quantile_edges'])})
    coordinates = []
    for name, family in families.items():
        g = family['geometry']
        for sid, xyz, cluster in zip(g['state_ids'], g['coordinates'], g['clustering']['labels']):
            coordinates.append(dict(family=name, state_id=sid, pc1=xyz[0], pc2=xyz[1] if len(xyz)>1 else 0,
                                    pc3=xyz[2] if len(xyz)>2 else 0, cluster=cluster))
    with (out / 'pca_coordinates.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coordinates[0]));writer.writeheader();writer.writerows(coordinates)
    write_report(result, out)
    print(json.dumps(dict(families=len(families), features=len(flat), cohorts=result['cohorts']), indent=2))
    return result


def write_report(result, out):
    lines = ['# 互信息、相似度与聚类：开发集探索', '',
        '使用已有状态，不新增模型推理。下面的 PCA/聚类在完整队列上无标签拟合，只描述这些状态的几何结构；不供分类器交叉验证使用，也不代表泛化效果。', '',
        '## 互信息', '',
        '标量特征若至多三个不同值，直接按类别编码，保留稀少的二元事件；否则固定分成三个分位箱（不拆分相同值，重复边界去重）。计算与“加预算救回”的经验互信息，单位 bits。有害状态保留在邻居、聚类组成中。按 task/scene 保留救回数量，枚举全部不同标签配置，包含观测配置一次。', '',
        '|队列|状态数|可枚举配置|最小尾部比例|', '|---|---:|---:|---:|']
    for name, c in result['cohorts'].items():
        lines.append(f"|{name}|{c['states']}|{c['configurations']}|{c['minimum_possible_exact_tail_fraction']:.6f}|")
    lines += ['', '尾部比例不是独立显著性结论：同场景的不同 plan 存在时间/阶段关系，交换性未得到保证。最大值对照只覆盖本轮队列内候选特征，不覆盖此前探索次数或事后决定采用的表示。', '',
              '|特征组|队列|候选特征数|最高经验 MI（探索排名）|对应特征|队列候选最大值尾部比例|', '|---|---|---:|---:|---|---:|']
    for name, family in result['families'].items():
        candidate = [r for r in family['mutual_information'] if not r['nuisance']]
        if candidate:
            top = max(candidate, key=lambda r:r['empirical_mi_bits'])
            lines.append(f"|{name}|{family['cohort']}|{len(candidate)}|{top['empirical_mi_bits']:.6f}|{top['feature']}|{top['within_cohort_all_candidate_max_tail_fraction']:.6f}|")
        else:
            lines.append(f"|{name}|{family['cohort']}|0|—|控制组，仅逐列报告|—|")
    lines += ['', '上表列最高 MI 只为展示探索范围，不将它选成有效信号；完整逐列值和最大值对照见 mi_features.csv。', '', '## 相似度与聚类', '',
              '只对信号列做全队列标准化和 PCA3，纯控制组使用其全部列。近邻按 PCA 欧氏距离取 3 个，排除同 task/scene；同时给出完整标准化特征的 cosine。kmeans 固定 k=3、20 次起点、固定 seed，仅按最小 SSE 选起点；不按标签调 k。', '']
    for name, family in result['families'].items():
        g=family['geometry'];c=g['clustering']
        lines += [f'### {name}', '', f"PCA3 解释方差 {g['pca']['total_explained_variance']:.3%}；聚类与三类结果的描述性 MI={c['descriptive_label_mi_bits']:.6f} bits，与任务 MI={c['descriptive_task_mi_bits']:.6f} bits。", '',
                  '|簇|状态数|救回/不变/有害组成|任务组成|场景组成|plan indices|', '|---|---:|---|---|---|---|']
        for cluster in c['composition']:
            lines.append('|'+ '|'.join([str(cluster['cluster']),str(cluster['size']),json.dumps(cluster['labels']),json.dumps(cluster['tasks']),json.dumps(cluster['scenes']),str(cluster['plan_indices'])])+'|')
        lines += ['', '救回状态的跨场景最近邻：', '']
        for item in g['neighbors_excluding_same_scene']:
            if item['delta_sr']<=0:continue
            neighbors='；'.join(f"{n['state_id']}（δ={n['delta_sr']:+d}, p{n['index']}, d={n['pca_euclidean']:.4g}）" for n in item['neighbors'])
            lines.append(f"- {item['state_id']}：{neighbors}")
        lines.append('')
    lines += ['聚类相似不等于预算收益相似；任务、阶段、相机布局及场景也可形成簇。此处没有使用聚类标签训练选择器，没有新增 SR。', '']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines))


def self_test():
    assert np.allclose(mutual_info(np.array([0,0,1,1]),[0,0,1,1]),1)
    assert np.allclose(mutual_info(np.array([0,0,1,1]),[0,1,0,1]),0)
    codes,_=quantile_codes(np.ones((6,2)));assert np.all(codes==0)
    rare=np.asarray([0]*19+[1]);codes,edges=quantile_codes(rare[:,None])
    assert np.array_equal(codes[:,0],rare) and mutual_info(codes,rare)[0]>0
    assert np.array_equal(np.searchsorted(edges[0],rare,side='right'),rare)
    toy=[dict(group='a',delta_sr=y) for y in [1,0,0]]+[dict(group='b',delta_sr=y) for y in [1,0]]
    y,p,info=exact_scene_labels(toy);assert p.shape==(6,5) and info['configurations']==6
    assert np.all(p[:,:3].sum(1)==1) and np.all(p[:,3:].sum(1)==1)
    x=np.random.default_rng(4).normal(size=(20,8));z,coord,meta=standardize_pca(x)
    assert coord.shape==(20,3) and np.allclose(z.mean(0),0,atol=1e-12)
    first=kmeans(coord);second=kmeans(coord)
    assert np.array_equal(first['labels'],second['labels'])
    assert len(set(first['labels']))==3 and np.isfinite(first['inertia'])
    assert abs(discrete_mi([0,0,1,1],[0,0,1,1])-1)<1e-12
    print('MI, exact enumeration, constant-bin, PCA, deterministic kmeans checks passed')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test()
    else:run(args.root)
