"""Constrained least squares for the existing C regression output layer."""
from __future__ import annotations

import numpy as np


def output_adjustment(model, inputs, targets):
    """Return a weight/bias increment in checkpoint units, or None for sparse data."""
    y = np.asarray(targets, dtype=np.float64)
    life_bands = (y <= 50, (y > 50) & (y <= 100), (y > 100) & (y <= 200),
                  (y > 200) & (y <= 300), y > 300)
    if any(mask.sum() < 64 for mask in life_bands):
        return None
    hidden, logits = model.forward(model.normalized(inputs))
    x = np.column_stack((hidden, np.ones(len(y))))
    target_scale = model.meta["target_scale"]
    prediction = logits[:, 0] * target_scale + model.meta["target_mean"]
    residual = y - prediction
    high_error = (y <= 200) & (prediction >= 140) & (residual < -40)
    if high_error.sum() < 64:
        return None
    bands = (*life_bands, high_error)

    matrices, gradients, allowances = [], [], []
    for mask in bands:
        h, error = x[mask], residual[mask]
        matrices.append(h.T @ h / len(h))
        gradients.append(h.T @ error / len(h))
        # Squared-error increase corresponding to 0.1 cycle of RMSE.
        allowances.append(0.2 * np.sqrt(np.mean(error**2)) + 0.01)
    matrices = np.stack(matrices)
    gradients = np.stack(gradients)
    allowances = np.asarray(allowances)
    gram = x.T @ x / len(x) + 0.02 * np.eye(x.shape[1]) + 0.1 * matrices[-1]
    rhs = x.T @ residual / len(x) + 0.1 * gradients[-1]
    multipliers = np.zeros(len(bands))

    def solve():
        return np.linalg.solve(gram + np.tensordot(multipliers, matrices, axes=1),
                               rhs + multipliers @ gradients)

    def excess(index, multiplier):
        multipliers[index] = multiplier
        d = solve()
        return d @ matrices[index] @ d - 2 * gradients[index] @ d - allowances[index]

    # Maximize the dual by bounded coordinate updates. The rescaling below
    # enforces all constraints even if the fixed iteration budget runs out.
    for _ in range(6):
        for index in range(len(bands)):
            if excess(index, 0.0) <= 0:
                continue
            lo, hi = 0.0, 1.0
            while hi < 1024 and excess(index, hi) > 0:
                hi *= 2
            for _ in range(9):
                mid = (lo + hi) / 2
                if excess(index, mid) > 0:
                    lo = mid
                else:
                    hi = mid
            multipliers[index] = hi
    d = solve()
    linear = gradients @ d
    quadratic = np.maximum(np.einsum("i,kij,j->k", d, matrices, d), 1e-12)
    limits = (linear + np.sqrt(linear**2 + quadratic * allowances)) / quadratic
    change = x @ d
    scale = min(1.0, float(limits.min()), 6.0 / max(np.sqrt(np.mean(change**2)), 1e-12))
    # The official predictor clips negative RUL. Verify that same output here.
    before = np.maximum(prediction, 0.0) - y
    for _ in range(8):
        after = np.maximum(prediction + scale * change, 0.0) - y
        if all(np.sqrt(np.mean(after[mask]**2)) <= np.sqrt(np.mean(before[mask]**2)) + 0.100001
               for mask in bands):
            return scale * d / target_scale
        scale *= 0.5
    return None
