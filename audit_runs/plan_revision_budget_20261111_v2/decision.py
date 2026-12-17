"""Small CPU score and frozen threshold; never sees current suffix labels."""
import numpy as np


def predict(model, features):
    x = np.asarray(features, dtype=float)
    assert x.shape == (len(model['mean']),)
    return float(((x - model['mean']) / model['std']) @ model['coefficient'] + model['intercept'])


def decide(model, threshold, features, history_valid):
    if not history_valid: return 165, None, 'first_plan_or_prompt_change'
    if not np.isfinite(features).all(): return 165, None, 'nonfinite_features'
    score = predict(model, features)
    if not np.isfinite(score): return 165, None, 'nonfinite_features'
    return (165 if score > threshold else 97), score, ''


def revision_summary(current8, previous_action):
    """Matching executed horizon: old plan8:16 aligns with new plan0:8."""
    a = (np.asarray(current8, np.float32) - np.asarray(previous_action, np.float32)[8:16]).astype(np.float32)
    arms = [i for i in range(14) if i not in (6, 13)]
    return np.asarray([np.sqrt(np.mean(a * a)), np.sqrt(np.mean(a * a, axis=-1)).max(),
                       np.abs(a[:, [6, 13]]).max(), np.sqrt(np.mean(a[:, arms] ** 2, axis=-1)).max()], np.float32)
