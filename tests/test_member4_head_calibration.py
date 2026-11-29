from types import SimpleNamespace

import numpy as np

from member4.head_calibration import output_adjustment
from member4.hidden_calibration import hidden_adjustment, lifecycle_adjustment


def test_missing_life_band_skips_before_forward():
    assert output_adjustment(None, None, np.zeros(100)) is None
    assert hidden_adjustment(None, None, np.zeros(100)) is None
    assert lifecycle_adjustment(None, None, np.zeros(100)) is None


def test_hidden_adjustment_bounds_training_change_and_leaves_checkpoint_intact():
    rng = np.random.default_rng(94)
    x = rng.normal(size=(20000, 5))
    y = rng.uniform(0, 400, len(x))
    w1 = rng.normal(size=(5, 8)) * .3
    w2 = rng.normal(size=(8, 1)) * .15
    def forward(data):
        h = np.tanh(data @ w1)
        return h, h @ w2
    model = SimpleNamespace(normalized=lambda data: data, forward=forward,
                            params={"w2": w2.copy()},
                            meta={"target_scale": 80., "target_mean": 145.})
    delta = hidden_adjustment(model, x, y)
    assert delta is not None and 0 < np.abs(delta).max() <= .12000001
    used = x[np.random.default_rng(42).choice(len(x), 16384, replace=False)]
    h, _ = forward(used)
    gradient = 80. * (1 - h**2) * w2[:, 0]
    change = ((used @ delta[:-1] + delta[-1]) * gradient).sum(axis=1)
    assert np.sqrt(np.mean(change**2)) <= 3.000001
    np.testing.assert_array_equal(w2, model.params["w2"])
    step = lifecycle_adjustment(model, x, y)
    assert step is not None and 0 < np.abs(step).max() <= .40000001
    change = ((used @ step[:-1] + step[-1]) * gradient).sum(axis=1)
    assert np.sqrt(np.mean(change**2)) <= 5.000001


def test_head_step_respects_training_band_and_prediction_limits():
    rng = np.random.default_rng(15)
    y = rng.uniform(0, 400, 6000)
    x = np.column_stack((y / 200 + rng.normal(0, 0.4, len(y)), rng.normal(size=len(y))))
    prediction = 155 + 40 * x[:, 0] + 19 * x[:, 1]
    model = SimpleNamespace(normalized=lambda data: data,
                            forward=lambda data: (data, ((prediction - 150) / 80)[:, None]),
                            meta={"target_scale": 80, "target_mean": 150})
    delta = output_adjustment(model, x, y)
    assert delta is not None
    change = (x @ delta[:-1] + delta[-1]) * 80
    assert 0 < np.sqrt(np.mean(change**2)) <= 6.000001
    before = np.maximum(0, prediction) - y
    after = np.maximum(0, prediction + change) - y
    for mask in (y <= 50, (y > 50) & (y <= 100), (y > 100) & (y <= 200),
                 (y > 200) & (y <= 300), y > 300,
                 (y <= 200) & (prediction >= 140) & (prediction - y > 40)):
        assert np.sqrt(np.mean(after[mask]**2)) <= np.sqrt(np.mean(before[mask]**2)) + 0.100001
