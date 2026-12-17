"""Small arithmetic checks only; no experiment inputs or model inference."""
import json

import numpy as np

from analyze_pairwise import fit_ridge, predict_ridge, rank, spearman


assert np.allclose(rank(np.array([2., 1., 2.])), [1.5, 0., 1.5])
assert spearman([1, 1, 1], [1, 2, 3]) is None
assert np.isclose(spearman([1, 2, 3], [3, 2, 1]), -1)
x = np.array([[0., 1.], [1., 1.], [2., 1.], [3., 1.]])
model = fit_ridge(x, np.full(4, 7.))
assert np.allclose(predict_ridge(model, np.array([[100., 1.], [-20., 1.]])), 7.)
model = fit_ridge(x, np.array([0., 1., 2., 3.]))
frozen = json.dumps(model)
prediction = predict_ridge(model, x)
assert prediction.shape == (4,) and np.isfinite(prediction).all()
assert np.all(np.diff(prediction) > 0)
assert json.dumps(model) == frozen
assert model['center'] == [1.5, 1.]
print('PASS: tied ranks, degenerate correlation, unpenalized intercept, fixed training transform')
