"""One bounded linearized update of the existing C checkpoint's hidden layer."""
from __future__ import annotations

import numpy as np


CONSENSUS_STEP_SCALE = 1.5


def restrict_lifecycle_step(parent, model, train_x, train_y):
    """Extend only steps that descend on all three training RUL bands at the parent."""
    # At the parent, the sign of residual * output derivative is the local
    # descent direction for squared error. Common positive scale factors cancel.
    sums = {key: np.zeros((3, *value.shape)) for key, value in parent.params.items()}
    # Keep the narrow matrix products small on the two-core evaluation CPU.
    # Every training row still contributes to the same three gradient sums.
    chunk_size = 128
    for start in range(0, len(train_y), chunk_size):
        rows = slice(start, start + chunk_size)
        inputs = parent.normalized(train_x[rows])
        hidden, raw = parent.forward(inputs)
        y = train_y[rows]
        prediction = raw[:, 0] * parent.meta["target_scale"] + parent.meta["target_mean"]
        residual = ((y - prediction) * (prediction > 0))[:, None]
        hidden_grad = residual * (1. - hidden**2) * parent.params["w2"][:, 0]
        for i, mask in enumerate((y <= 200, (y > 200) & (y <= 300), y > 300)):
            sums["w1"][i] += inputs[mask].T @ hidden_grad[mask]
            sums["b1"][i] += hidden_grad[mask].sum(axis=0)
            sums["w2"][i] += hidden[mask].T @ residual[mask]
            sums["b2"][i] += residual[mask].sum(axis=0)

    steps = model.meta["steps"] - parent.meta["steps"]
    kept = 0
    for key, before in parent.params.items():
        delta = model.params[key] - before
        keep = np.all(sums[key] * delta > 0, axis=0)
        model.params[key][keep] = before[keep] + CONSENSUS_STEP_SCALE * delta[keep]
        kept += int(keep.sum())
        model.params[key][~keep] = before[~keep]
        # Frozen coordinates receive zero gradient during elapsed Adam steps.
        model.first[key][~keep] = .9**steps * parent.first[key][~keep]
        model.second[key][~keep] = .999**steps * parent.second[key][~keep]
    return kept


def lifecycle_adjustment(model, train_x, train_y):
    """Find a first-layer step with aligned training gradients across RUL bands."""
    y = np.asarray(train_y, dtype=float)
    indices = np.random.default_rng(42).choice(len(y), min(len(y), 16384), replace=False)
    y = y[indices]
    bands = (y <= 50, (y > 50) & (y <= 100), (y > 100) & (y <= 200),
             (y > 200) & (y <= 300), y > 300)
    if min(mask.sum() for mask in bands) < 32:
        return None
    inputs = model.normalized(train_x[indices])
    x = np.column_stack((inputs, np.ones(len(y))))
    hidden, raw = model.forward(inputs)
    scale = model.meta["target_scale"]
    residual = (y - (raw[:, 0] * scale + model.meta["target_mean"])) / scale
    derivative = (1 - hidden**2) * model.params["w2"][:, 0]
    # Bound allocations for wider migrated checkpoints and smaller CPU budgets.
    if x.shape[1] * hidden.shape[1] > 1024:
        return None
    jac = np.einsum("ij,ik->ijk", x, derivative).reshape(len(y), -1)
    gradients = np.column_stack([jac[mask].T @ residual[mask] / mask.sum() for mask in bands])
    gram = jac.T @ jac / len(y)
    gram.flat[::len(gram) + 1] += .0008
    basis = np.linalg.solve(gram, gradients)
    products = gradients.T @ basis
    if np.min(products.diagonal()) <= 1e-16:
        return None
    norms = np.sqrt(products.diagonal())
    correlation = products / np.outer(norms, norms)
    # Coordinate ascent in five dimensions balances the normalized gradients.
    multipliers = np.zeros(len(bands))
    for _ in range(80):
        for i in range(len(bands)):
            multipliers[i] = max(0., multipliers[i] + 1. - correlation[i] @ multipliers)

    def bounded(direction):
        predicted_change = scale * (jac @ direction)
        return direction * min(.4 / max(1e-12, np.max(np.abs(direction))),
                               5. / max(1e-8, np.sqrt(np.mean(predicted_change**2))))

    protected = bounded((basis / norms) @ multipliers)
    masses = np.array([mask.mean() for mask in bands]) + [.08, .08, 0., .08, .12]
    pooled = bounded(basis @ masses)
    return (.75 * protected + .25 * pooled).reshape(x.shape[1], hidden.shape[1])


def hidden_adjustment(model, train_x, train_y):
    """Fit first-layer increments using only the current model and training rows."""
    y = np.asarray(train_y, dtype=float)
    if len(y) > 16384:
        indices = np.random.default_rng(42).choice(len(y), 16384, replace=False)
        train_x, y = train_x[indices], y[indices]
    long_life = (y > 200) & (y <= 300)
    far_life = y > 300
    if min(long_life.sum(), far_life.sum()) < 32:
        return None
    inputs = model.normalized(train_x)
    hidden, logits = model.forward(inputs)
    scale = model.meta["target_scale"]
    prediction = logits[:, 0] * scale + model.meta["target_mean"]
    residual = y - prediction
    under = (y > 75) & (y <= 200) & (residual > 30)
    over = (y <= 200) & (prediction >= 140) & (residual < -40)
    severe_over = over & (prediction >= 200) & (residual < -60)
    if min(under.sum(), over.sum()) < 32:
        return None
    weights = np.where(y <= 200, 1., .55)
    for mask, mass in ((under, .15), (over, .12), (severe_over, .10),
                       (long_life, .05), (far_life, .08)):
        if mask.sum() >= 32:
            weights += mass * mask / mask.mean()
    weights /= weights.sum()

    # Linearize tanh at the selected checkpoint. Compute products with the
    # regularized normal matrix without materializing a row-by-parameter matrix.
    x = np.column_stack((inputs, np.ones(len(y))))
    jacobian = (1. - hidden**2) * model.params["w2"][:, 0]
    gradient = x.T @ (jacobian * (weights * residual / scale)[:, None])
    direction = gradient.copy()
    delta = np.zeros_like(gradient)
    for _ in range(16):
        norm_sq = np.sum(gradient**2)
        if norm_sq < 1e-20:
            break
        change = np.sum((x @ direction) * jacobian, axis=1)
        product = x.T @ (jacobian * (weights * change)[:, None]) + .012 * direction
        step = norm_sq / np.sum(direction * product)
        delta += step * direction
        gradient -= step * product
        direction = gradient + (np.sum(gradient**2) / norm_sq) * direction

    change = scale * np.sum((x @ delta) * jacobian, axis=1)
    delta *= min(1., .12 / max(np.abs(delta).max(), 1e-12),
                 3. / max(np.sqrt(np.mean(change**2)), 1e-12))
    return delta
