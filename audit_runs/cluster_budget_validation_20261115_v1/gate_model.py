"""Fixed CPU inference for the full-development world/action cluster gate.

No training helper is imported here: the historical CPU analysis modules set
CUDA_VISIBLE_DEVICES, which must never happen inside an online GPU worker.
Feature arithmetic preserves the float64 order in the frozen build_dataset.py.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

EPS = 1e-12
BANDS = ((0, 10), (10, 20), (20, 30))
PAIRED_BANDS = ((0, 10), (10, 20), (20, 29))
CAMERA = (np.arange(80), np.array([y*10+x for y in range(8,12) for x in range(5)]),
          np.array([y*10+x for y in range(8,12) for x in range(5,10)]))


def feature_names():
    history = [f'history.{k}.band{b}' for k in ('q_novelty','k_novelty','v_novelty','attention_js',
               'routing_mismatch','content_mismatch','joint_mismatch') for b in range(3)]
    interaction = [f'interaction.{kind}.band{b}.head{h}.camera{c}'
                   for kind in ('joint','content','direct_v_novelty')
                   for b in range(3) for h in range(24) for c in range(3)]
    mi = [f'routing_mi.{reader}_{loc}.band{b}' for reader in ('query','head')
          for loc in ('token','camera') for b in range(3)]
    return history + interaction + mi


def asarray64(value, shape=None):
    """Accept a saved NumPy array or a live tensor without importing Torch."""
    if hasattr(value, 'detach'):
        value = value.detach()
        if str(value.dtype) == 'torch.bfloat16':
            value = value.float()
        value = value.cpu().numpy()
    value = np.asarray(value, dtype=np.float64)
    if shape is not None and value.shape != shape:
        raise ValueError(('Unexpected feature shape', value.shape, shape))
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite gate feature')
    return value


def pool(value, bands=BANDS):
    return np.stack([value[a:b].mean(0) for a,b in bands])


def routing_mi(weights):
    """I(reader;location) from actual joint world attention, in nats."""
    weights = asarray64(weights)
    if weights.ndim != 3 or weights.min() < 0:
        raise ValueError('Expected nonnegative [layer,reader,location]')
    mass = weights.sum((1,2))
    if np.any(mass <= EPS):
        raise ValueError('No world attention mass for routing MI')
    p = weights / mass[:,None,None]
    independent = p.sum(2,keepdims=True) * p.sum(1,keepdims=True)
    term = np.zeros_like(p)
    active = p > 0
    term[active] = p[active] * np.log(p[active] / independent[active])
    mi = term.sum((1,2))
    if mi.min() < -1e-10:
        raise ValueError('Negative mutual information')
    return np.maximum(mi,0.)


def build_history_features(video_features, action_features):
    """Return exactly the 681 non-nuisance history_world_action columns.

Natural prior observation must already have produced the video history maps.
    Missing history is an error; the caller handles its explicit cold-start budget.
No task name, plan index, previous budget or labels enter this function.
    """
    history = asarray64(video_features['history_band'], (7,3)).ravel()
    current_value = asarray64(video_features['current_value_mse_patch'], (30,120))
    head = asarray64(action_features['world_weights_by_head'], (30,24,120))
    query = asarray64(action_features['world_weights_by_query'], (30,8,120))
    if current_value.min() < 0 or head.min() < 0 or query.min() < 0:
        raise ValueError('Negative attention weight or value energy')
    denominator = np.sqrt(current_value[:29].mean(-1))
    if np.any(denominator <= EPS):
        raise ValueError('Current V normalization degenerate')
    weighted = head[1:30]
    interactions = []
    for kind in ('joint','content','direct_v_novelty'):
        linear = kind == 'direct_v_novelty'
        key = 'history_v_novelty_patch' if linear else 'history_'+kind+'_delta_mse_patch'
        change = asarray64(video_features[key], (30,120))
        if change.min() < 0:
            raise ValueError('Negative world-change energy/novelty')
        change = change[1:30] if linear else change[:29]
        spatial = np.stack([(weighted[:,:,idx] * change[:,None,idx]).sum(-1)
                            for idx in CAMERA], axis=-1)
        if not linear:
            spatial = np.sqrt(np.maximum(spatial,0)) / denominator[:,None,None]
        interactions.append(pool(spatial,PAIRED_BANDS).ravel())
    mi = []
    for weight in (query,head):
        camera_weights = np.stack([weight[:,:,idx].sum(-1) for idx in CAMERA],axis=-1)
        mi.extend([routing_mi(weight),routing_mi(camera_weights)])
    mi_bands = np.concatenate([pool(value) for value in mi])
    result = np.concatenate([history] + interactions + [mi_bands])
    if result.shape != (681,) or not np.isfinite(result).all():
        raise ValueError('Gate feature vector must contain 681 finite values')
    return result


class GateModel:
    """Immutable exported scaler/PCA/centroid rule, with a fixed .5 threshold."""
    def __init__(self, npz_path, metadata_path=None):
        npz_path = Path(npz_path)
        metadata_path = Path(metadata_path) if metadata_path is not None else npz_path.with_suffix('.json')
        self.metadata = json.loads(metadata_path.read_text())
        digest = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        if digest != self.metadata['artifact_sha256']:
            raise ValueError('Trained gate artifact checksum differs')
        if self.metadata['feature_names'] != feature_names():
            raise ValueError('Trained gate feature order differs')
        if self.metadata['threshold'] != .5 or self.metadata['input_dimensions'] != 681:
            raise ValueError('Unexpected gate dimensions or threshold')
        with np.load(npz_path,allow_pickle=False) as archive:
            self.mean = asarray64(archive['mean'],(681,))
            self.std = asarray64(archive['std'],(681,))
            self.loadings = asarray64(archive['loadings'],(3,681))
            self.centers = asarray64(archive['centers'],(3,3))
            self.scores = asarray64(archive['cluster_scores'],(3,))
        self.active = self.std > EPS
        self.scale = np.where(self.active,self.std,1.)
        if np.any(self.std < 0) or np.any(self.scores < 0) or np.any(self.scores > 1):
            raise ValueError('Invalid trained gate parameters')
        for array in (self.mean,self.std,self.loadings,self.centers,self.scores,self.active,self.scale):
            array.setflags(write=False)

    def predict(self, value):
        vector = asarray64(value,(681,))
        standardized = (vector-self.mean)/self.scale
        standardized[~self.active] = 0.
        coordinate = standardized @ self.loadings.T
        squared_distances = ((coordinate[None,:]-self.centers)**2).sum(-1)
        cluster = int(squared_distances.argmin())
        score = float(self.scores[cluster])
        return dict(budget=165 if score >= .5 else 97, score=score, cluster=cluster,
                    coordinate=coordinate.tolist(), squared_distances=squared_distances.tolist())
