"""Training-only operating-condition normalization for the C task."""

from __future__ import annotations

import numpy as np


VERSION = "condition-sensor-scaling-v1"
SETTINGS_START = 21
FEATURE_COUNT = 24
A_BLOCK_VERSION = "gas-sensor-block-l2-v1"
A_FEATURE_COUNT = 128
A_BLOCKS = 16
A_BLOCK_SIZE = 8


def fit_bearing_normalizer(features: np.ndarray, *, first_round: bool = False) -> dict:
    """Fit a robust scale on training vibration snapshots for the B model."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 34 or not len(x):
        raise ValueError("bearing normalization requires 34 vibration features")
    if first_round:
        # The initial B search selects epochs in the v1 input space.
        lower, center, upper = np.percentile(x, [25, 50, 75], axis=0)
        scale = (upper - lower) / 1.349
        scale = np.where(scale > 1e-10, scale, np.maximum(x.std(axis=0), 1e-8))
        return {"version": "bearing-asinh-v1", "center": center.tolist(), "scale": scale.tolist()}
    # Compress amplitude and spectral-energy tails before estimating their
    # location. Signed channels such as skewness use the same monotone map.
    pivot = np.median(np.abs(x), axis=0)
    pivot = np.where(pivot > 1e-8, pivot, np.maximum(pivot + x.std(axis=0), 1e-8))
    compressed = np.arcsinh(x / pivot)
    lower, center, upper = np.percentile(compressed, [25, 50, 75], axis=0)
    scale = (upper - lower) / 1.349
    scale = np.where(scale > 1e-10, scale, np.maximum(compressed.std(axis=0), 1e-8))
    return {"version": "bearing-asinh-v2", "pivot": pivot.tolist(),
            "center": center.tolist(), "scale": scale.tolist()}


def _kmeans(settings: np.ndarray, clusters: int, seed: int = 42):
    """Small deterministic k-means implementation without a new runtime dependency."""

    unique = np.unique(np.round(settings, 8), axis=0)
    clusters = max(1, min(int(clusters), len(unique)))
    rng = np.random.default_rng(seed)
    centers = [unique[rng.integers(len(unique))]]
    for _ in range(1, clusters):
        distances = np.min(
            np.stack(
                [np.sum((unique - center) ** 2, axis=1) for center in centers]
            ),
            axis=0,
        )
        total = float(distances.sum())
        if total <= 1e-15:
            centers.append(unique[rng.integers(len(unique))])
        else:
            centers.append(unique[rng.choice(len(unique), p=distances / total)])
    centers = np.asarray(centers, dtype=np.float64)

    labels = None
    for _ in range(60):
        distances = ((settings[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        next_labels = distances.argmin(axis=1)
        if labels is not None and np.array_equal(labels, next_labels):
            break
        labels = next_labels
        for index in range(clusters):
            members = settings[labels == index]
            if len(members):
                centers[index] = members.mean(axis=0)
    return centers


def fit_condition_normalizer(
    features: np.ndarray,
    *,
    clusters: int = 8,
    seed: int = 42,
    sensor_clip: float = 0.0,
) -> dict:
    """Fit settings clustering and per-condition sensor statistics."""

    if (
        isinstance(sensor_clip, bool)
        or not isinstance(sensor_clip, (int, float))
        or sensor_clip < 0
    ):
        raise ValueError("sensor_clip must be a non-negative number")
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != FEATURE_COUNT:
        raise ValueError("C condition normalization requires 24 input features")
    settings = x[:, SETTINGS_START:]
    settings_mean = settings.mean(axis=0)
    settings_scale = settings.std(axis=0)
    settings_scale[settings_scale < 1e-12] = 1.0
    normalized_settings = (settings - settings_mean) / settings_scale
    centers = _kmeans(normalized_settings, clusters, seed)
    labels = ((normalized_settings[:, None, :] - centers[None, :, :]) ** 2).sum(
        axis=2
    ).argmin(axis=1)

    sensor_mean = np.zeros((len(centers), SETTINGS_START), dtype=np.float64)
    sensor_scale = np.ones_like(sensor_mean)
    for index in range(len(centers)):
        members = x[labels == index, :SETTINGS_START]
        if not len(members):
            continue
        sensor_mean[index] = members.mean(axis=0)
        scale = members.std(axis=0)
        scale[scale < 1e-12] = 1.0
        sensor_scale[index] = scale

    return {
        "version": VERSION,
        "feature_count": FEATURE_COUNT,
        "settings_start": SETTINGS_START,
        "settings_mean": settings_mean.tolist(),
        "settings_scale": settings_scale.tolist(),
        "centers": centers.tolist(),
        "sensor_mean": sensor_mean.tolist(),
        "sensor_scale": sensor_scale.tolist(),
        "sensor_clip": float(sensor_clip),
    }


def model_inputs(model, features: np.ndarray) -> np.ndarray:
    """Map raw inputs into the parent model's existing normalized input space."""

    x = np.asarray(features, dtype=np.float64)
    bearing = (getattr(model, "meta", {}) or {}).get("bearing_normalizer")
    if bearing and bearing.get("version") == "bearing-asinh-v2":
        compressed = np.arcsinh(x / np.asarray(bearing["pivot"]))
        transformed = (compressed - np.asarray(bearing["center"])) / np.asarray(bearing["scale"])
        return model.mean + model.scale * np.clip(transformed, -5.0, 5.0)
    if bearing and bearing.get("version") == "bearing-asinh-v1":
        transformed = np.arcsinh((x - np.asarray(bearing["center"])) / np.asarray(bearing["scale"]))
        return model.mean + model.scale * transformed
    if (
        (getattr(model, "meta", {}) or {}).get("gas_sensor_normalizer")
        or {}
    ).get("version") == A_BLOCK_VERSION:
        return gas_sensor_model_inputs(model, x)
    normalizer = (getattr(model, "meta", {}) or {}).get("condition_normalizer")
    if not isinstance(normalizer, dict) or normalizer.get("version") != VERSION:
        return x
    if x.ndim != 2 or x.shape[1] != FEATURE_COUNT:
        raise ValueError("C condition normalization requires 24 input features")

    settings_mean = np.asarray(normalizer["settings_mean"], dtype=np.float64)
    settings_scale = np.asarray(normalizer["settings_scale"], dtype=np.float64)
    centers = np.asarray(normalizer["centers"], dtype=np.float64)
    sensor_mean = np.asarray(normalizer["sensor_mean"], dtype=np.float64)
    sensor_scale = np.asarray(normalizer["sensor_scale"], dtype=np.float64)

    transformed = np.empty_like(x)
    transformed[:, SETTINGS_START:] = (
        x[:, SETTINGS_START:] - settings_mean
    ) / settings_scale
    labels = (
        (
            transformed[:, None, SETTINGS_START:]
            - centers[None, :, :]
        )
        ** 2
    ).sum(axis=2).argmin(axis=1)
    transformed[:, :SETTINGS_START] = (
        x[:, :SETTINGS_START] - sensor_mean[labels]
    ) / sensor_scale[labels]
    sensor_clip = float(normalizer.get("sensor_clip", 0.0))
    if sensor_clip > 0:
        transformed[:, :SETTINGS_START] = np.clip(
            transformed[:, :SETTINGS_START],
            -sensor_clip,
            sensor_clip,
        )

    # Model.predict/model.fit normalize by subtracting mean and dividing by scale.
    # This inverse mapping makes that unchanged parent state consume ``transformed``.
    return (
        np.asarray(model.mean, dtype=np.float64)
        + np.asarray(model.scale, dtype=np.float64) * transformed
    )


def fit_gas_sensor_normalizer(features: np.ndarray) -> dict:
    """Describe the fixed 16x8 sensor layout without fitting validation data."""

    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != A_FEATURE_COUNT:
        raise ValueError("gas sensor normalization requires 128 input features")
    return {
        "version": A_BLOCK_VERSION,
        "feature_count": A_FEATURE_COUNT,
        "blocks": A_BLOCKS,
        "block_size": A_BLOCK_SIZE,
    }


def gas_sensor_model_inputs(model, features: np.ndarray) -> np.ndarray:
    """L2-normalize each official eight-feature sensor block per sample."""

    x = np.asarray(features, dtype=np.float64)
    normalizer = (getattr(model, "meta", {}) or {}).get("gas_sensor_normalizer")
    if not isinstance(normalizer, dict) or normalizer.get("version") != A_BLOCK_VERSION:
        return x
    if x.ndim != 2 or x.shape[1] != A_FEATURE_COUNT:
        raise ValueError("gas sensor normalization requires 128 input features")
    transformed = (
        x - np.asarray(model.mean, dtype=np.float64)
    ) / np.asarray(model.scale, dtype=np.float64)
    blocks = transformed.reshape(len(x), A_BLOCKS, A_BLOCK_SIZE)
    norms = np.linalg.norm(blocks, axis=2, keepdims=True)
    blocks = blocks / np.maximum(norms, 1e-8)
    transformed = blocks.reshape(len(x), A_FEATURE_COUNT)
    return (
        np.asarray(model.mean, dtype=np.float64)
        + np.asarray(model.scale, dtype=np.float64) * transformed
    )


def long_life_training_weights(model, inputs, targets, original):
    """Balance missed long-life rows and false high predictions on training data.

    Inputs already use the checkpoint's per-condition normalization. Pool
    training residuals across settings to stabilize the estimate in rare regimes.
    """
    prediction = model.predict(inputs)
    high_prediction = np.clip((prediction - 150.0) / 40.0, 0.0, 1.0)
    underprediction = float(np.sum(high_prediction * (targets - prediction)) / (high_prediction.sum() + 64.0))
    strength = np.clip(underprediction / 40.0, 0.0, 1.0)
    long_life = strength * (targets > 200)
    # Give extra weight to late-life rows only when the same prediction
    # region overestimates them by more than 25 cycles.
    overestimate = np.clip((prediction - targets - 25.0) / 75.0, 0.0, 1.0)
    false_high = overestimate * (targets <= 200)
    return original + 0.25 * high_prediction * (long_life + false_high), underprediction


def predict(model, features: np.ndarray) -> np.ndarray:
    """Predict from raw public features while honoring checkpoint metadata."""

    return model.predict(model_inputs(model, features))
