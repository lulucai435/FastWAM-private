"""Causal RGB and motion features, shared by model fitting and policy execution."""
import numpy as np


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


def input_vector(old_action, proprio, last_proprio, rgb=None, last_rgb=None):
    motion = motion_features(old_action, proprio, last_proprio)
    if rgb is None:
        return motion
    return np.concatenate([motion, rgb, rgb-last_rgb])


def predict(head, row):
    margin = ((row-head['mean'])/head['std'])@head['weights']+head['bias']
    return float(1./(1.+np.exp(-np.clip(margin,-700,700))))
