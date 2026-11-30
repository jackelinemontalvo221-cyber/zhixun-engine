"""Create candidate industrial models from the verified parent checkpoint."""

from __future__ import annotations

from copy import deepcopy
import json
import math
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from member4 import conditioning
from member4.head_calibration import output_adjustment
from member4.hidden_calibration import (
    CONSENSUS_STEP_SCALE, hidden_adjustment, lifecycle_adjustment, restrict_lifecycle_step,
)
from member4.policy import POLICIES, candidate_plans, policy_hints
from member4.replay import load_buffer, update_buffer
from member4.strategy import (
    C_LATE_LIFE_POLICY_VERSION,
    POLICY_VERSION,
    should_stop_epoch,
    stable_round_streak,
)
from member4.validation import (
    LATE_LIFE_MAX_RUL,
    late_life_bundle,
    late_life_indices,
)
from zhixun_harness.contracts import CandidateModel, now_utc
from zhixun_harness.errors import BudgetExceeded, TrainingError
from zhixun_harness.hashing import sha256_bytes
from zhixun_harness.metrics import nasa_asymmetric_score
from zhixun_harness.official import import_baselines
from zhixun_harness.round_state import DEFAULT_WALL_RESERVE_SECONDS

# Fallback before a completed run has produced a measurement: 0.02 s per 1000
# rows per epoch, matching the original conservative constant.
DEFAULT_CPU_SECONDS_PER_ROW_EPOCH = 2e-5
CPU_ESTIMATE_SAFETY = 1.2
CPU_COST_STATS_FILE = "cost_stats.json"
# Member5 reports the worst 256-row batch; member4 mirrors it for epoch/plan
# selection.  A worst-batch gain is worth this fraction of a mean-RMSE gain.
WORST_BATCH_SIZE = 256
WORST_BATCH_BONUS = 0.2


def _selection_score(task, gain, parent_full, metrics, group, penalty, parent_batch, candidate_batch):
    if parent_full is not None:
        full_gain = parent_full["rmse"] - metrics["full_rmse"]
        return (gain + full_gain) / 2
    if group is not None:
        delta = group["degraded_delta"] if task == "B" else group["worst_delta"]
        gain -= penalty * max(0.0, -delta)
    if candidate_batch is not None:
        gain += WORST_BATCH_BONUS * (parent_batch - candidate_batch)
    return gain


def _metric_scores(task_type, targets, predictions, classes) -> dict[str, float]:
    targets = np.asarray(targets)
    if task_type == "classification":
        probabilities = np.asarray(predictions)
        labels = probabilities.argmax(axis=1) if probabilities.ndim == 2 else probabilities.reshape(-1)
        targets = targets.astype(np.int64)
        scores = []
        for label in range(len(classes)):
            true_positive = np.sum((targets == label) & (labels == label))
            predicted = np.sum(labels == label)
            actual = np.sum(targets == label)
            denominator = predicted + actual
            scores.append(0.0 if denominator == 0 else 2.0 * true_positive / denominator)
        return {
            "macro_f1": float(np.mean(scores)),
            "accuracy": float(np.mean(labels == targets)),
        }
    values = np.asarray(predictions, dtype=float).reshape(-1)
    targets = targets.astype(float).reshape(-1)
    if values.shape != targets.shape:
        raise TrainingError("model prediction count does not match validation rows")
    error = values - targets
    metrics = {
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae": float(np.mean(np.abs(error))),
    }
    return metrics


def _validation_metrics(model, bundle, *, predictions=None) -> dict[str, float]:
    if predictions is None:
        predictions = conditioning.predict(model, bundle.features)
    metrics = _metric_scores(
        bundle.task_type,
        bundle.targets,
        predictions,
        bundle.classes,
    )
    if str(getattr(bundle, "task_id", "")) == "C" and bundle.task_type == "regression":
        metrics["nasa_score"] = nasa_asymmetric_score(bundle.targets, predictions)
    return metrics


def _score_validation_views(model, inputs, full, validation, late_rows):
    """Score both C horizons from one forward pass over one checkpoint."""
    full_predictions = model.predict(inputs)
    if late_rows is None:
        return full_predictions, _validation_metrics(model, validation, predictions=full_predictions), None
    predictions = full_predictions[late_rows]
    late_metrics = _validation_metrics(model, validation, predictions=predictions)
    full_metrics = _metric_scores(full.task_type, full.targets, full_predictions, full.classes)
    return predictions, late_metrics, full_metrics


def _regression_group_deltas(candidate, parent, bundle, metric_name, direction,
                             candidate_predictions=None, parent_predictions=None):
    """Bincount-based per-group RMSE/MAE; avoids a Python loop over groups."""
    groups = np.asarray([str(item) for item in bundle.group_ids], dtype=object)
    labels, codes = np.unique(groups, return_inverse=True)
    targets = np.asarray(bundle.targets, dtype=float).reshape(-1)
    if candidate_predictions is None:
        candidate_predictions = conditioning.predict(candidate, bundle.features)
    if parent_predictions is None:
        parent_predictions = conditioning.predict(parent, bundle.features)
    candidate_predictions = np.asarray(candidate_predictions, dtype=float).reshape(-1)
    parent_predictions = np.asarray(parent_predictions, dtype=float).reshape(-1)
    if candidate_predictions.shape != targets.shape or parent_predictions.shape != targets.shape:
        return None
    counts = np.bincount(codes, minlength=len(labels)).astype(float)
    counts[counts == 0] = 1.0

    def scores(predictions):
        error = predictions - targets
        if metric_name == "mae":
            totals = np.bincount(codes, weights=np.abs(error), minlength=len(labels))
            return totals / counts
        totals = np.bincount(codes, weights=error * error, minlength=len(labels))
        return np.sqrt(totals / counts)

    candidate_scores = scores(candidate_predictions)
    parent_scores = scores(parent_predictions)
    deltas = (
        candidate_scores - parent_scores
        if direction == "maximize"
        else parent_scores - candidate_scores
    )
    worst_index = (
        int(np.argmin(candidate_scores))
        if direction == "maximize"
        else int(np.argmax(candidate_scores))
    )
    degraded_index = int(np.argmin(deltas))
    return {
        "worst_group": str(labels[worst_index]),
        "worst_score": float(candidate_scores[worst_index]),
        "worst_delta": float(deltas[worst_index]),
        "degraded_group": str(labels[degraded_index]),
        "degraded_delta": float(deltas[degraded_index]),
        "group_count": int(len(labels)),
    }


def _group_deltas(candidate, parent, bundle, metric_name, direction,
                  candidate_predictions=None, parent_predictions=None):
    """Worst absolute group of a candidate plus the most degraded group.

    The platform scores the worst batch/group, not the average group, so
    ``worst_group`` is the group with the worst absolute score under the
    candidate; ``worst_delta`` is how much that group improved over the parent.
    ``degraded_group`` records the group that lost the most, for the audit.
    """
    groups = list(bundle.group_ids)
    if not groups or len(groups) != bundle.sample_count:
        return None
    if bundle.task_type != "classification" and metric_name in ("rmse", "mae"):
        return _regression_group_deltas(
            candidate, parent, bundle, metric_name, direction,
            candidate_predictions=candidate_predictions,
            parent_predictions=parent_predictions,
        )
    buckets: dict[str, list[int]] = {}
    for index, value in enumerate(groups):
        buckets.setdefault(str(value), []).append(index)
    targets = np.asarray(bundle.targets)
    if candidate_predictions is None:
        candidate_predictions = conditioning.predict(candidate, bundle.features)
    if parent_predictions is None:
        parent_predictions = conditioning.predict(parent, bundle.features)
    entries = []
    for group, positions in sorted(buckets.items()):
        indices = np.asarray(positions, dtype=np.int64)
        candidate_scores = _metric_scores(
            bundle.task_type, targets[indices], candidate_predictions[indices], bundle.classes
        )
        parent_scores = _metric_scores(
            bundle.task_type, targets[indices], parent_predictions[indices], bundle.classes
        )
        if metric_name not in candidate_scores or metric_name not in parent_scores:
            return None
        candidate_score = float(candidate_scores[metric_name])
        parent_score = float(parent_scores[metric_name])
        delta = (
            candidate_score - parent_score
            if direction == "maximize"
            else parent_score - candidate_score
        )
        entries.append((group, candidate_score, float(delta)))
    if not entries:
        return None
    if direction == "maximize":
        worst = min(entries, key=lambda item: item[1])
    else:
        worst = max(entries, key=lambda item: item[1])
    degraded = min(entries, key=lambda item: item[2])
    return {
        "worst_group": worst[0],
        "worst_score": worst[1],
        "worst_delta": worst[2],
        "degraded_group": degraded[0],
        "degraded_delta": degraded[2],
        "group_count": len(entries),
    }


def _worst_batch_rmse(targets, predictions, batch_size: int = WORST_BATCH_SIZE):
    """Worst fixed-size batch RMSE, matching member5's regression evidence."""
    target = np.asarray(targets, dtype=float).reshape(-1)
    pred = np.asarray(predictions, dtype=float).reshape(-1)
    if not len(target) or len(target) != len(pred):
        return None
    worst = 0.0
    for start in range(0, len(target), batch_size):
        error = pred[start : start + batch_size] - target[start : start + batch_size]
        worst = max(worst, float(np.sqrt(np.mean(error * error))))
    return worst


def _calibrate_c_head(model, train_x, train_y, validation, full_validation,
                      previous, previous_worst, parent_metrics, max_regression):
    try:
        delta = output_adjustment(model, train_x, train_y)
    except np.linalg.LinAlgError:
        return None, None, {"status": "singular_fit"}
    if delta is None:
        return None, None, {"status": "insufficient_support_or_step"}
    refined = deepcopy(model)
    refined.params["w2"][:, 0] += delta[:-1]
    refined.params["b2"][0] += delta[-1]
    refined.validate()
    pred = conditioning.predict(refined, validation.features)
    metrics = _metric_scores("regression", validation.targets, pred, ())
    metrics["nasa_score"] = nasa_asymmetric_score(validation.targets, pred)
    full = _validation_metrics(refined, full_validation)
    metrics.update(full_rmse=full["rmse"], full_mae=full["mae"])
    worst = _worst_batch_rmse(validation.targets, pred)
    accept = (metrics["full_rmse"] < previous["full_rmse"]
              and metrics["rmse"] <= previous["rmse"] + 0.1
              and worst <= previous_worst
              and _auxiliary_is_safe(metrics, parent_metrics, task_id="C", max_regression=max_regression))
    audit = {"status": "accepted" if accept else "kept_epoch_checkpoint",
             "before": dict(previous, worst_batch_rmse=previous_worst),
             "after": dict(metrics, worst_batch_rmse=worst)}
    return (refined, pred, audit) if accept else (None, None, audit)


def _better(value: float, current: float | None, direction: str) -> bool:
    if current is None:
        return True
    return value > current if direction == "maximize" else value < current


def _repair_c_hidden(model, train_x, train_y, validation, full_validation,
                     before, parent_metrics, max_regression, context, *, lifecycle=False):
    """Validate a small hidden-layer step against the actual selected checkpoint."""
    targets = np.asarray(full_validation.targets)
    bands = ((targets > 200) & (targets <= 300), targets > 300)
    if min(mask.sum() for mask in bands) < 32:
        return None, None, {"status": "insufficient_validation_support"}
    adjust = lifecycle_adjustment if lifecycle else hidden_adjustment
    delta = adjust(model, train_x, train_y)
    if delta is None:
        return None, None, {"status": "insufficient_training_support"}

    def long_rmse(pred):
        errors = (pred - targets)**2
        return [float(np.sqrt(errors[mask].mean())) for mask in bands]

    previous_long = long_rmse(conditioning.predict(model, full_validation.features))
    audit = {"status": "kept_checkpoint", "before": before,
             "long_rmse_before": previous_long, "steps": []}
    fractions = (1., .5, .25, .125) if lifecycle else (.5, .25, .125, .0625)
    late_limit = before["rmse"] if lifecycle else before["rmse"] + .1
    for fraction in fractions:
        if _wall_expired(context):
            break
        refined = deepcopy(model)
        refined.params["w1"] += fraction * delta[:-1]
        refined.params["b1"] += fraction * delta[-1]
        refined.validate()
        full_pred = conditioning.predict(refined, full_validation.features)
        current_long = long_rmse(full_pred)
        full = _metric_scores("regression", targets, full_pred, ())
        pred = conditioning.predict(refined, validation.features)
        metrics = _metric_scores("regression", validation.targets, pred, ())
        worst = _worst_batch_rmse(validation.targets, pred)
        metrics.update(full_rmse=full["rmse"], full_mae=full["mae"], worst_batch_rmse=worst)
        audit["steps"].append(dict(fraction=fraction, long_rmse=current_long, **metrics))
        if (full["rmse"] < before["full_rmse"] and all(a <= b for a, b in zip(current_long, previous_long))
                and metrics["rmse"] <= late_limit and worst <= before["worst_batch_rmse"] + .25
                and _auxiliary_is_safe(metrics, parent_metrics, task_id="C", max_regression=max_regression)):
            metrics["nasa_score"] = nasa_asymmetric_score(validation.targets, pred)
            audit.update(status="accepted", fraction=fraction, after=metrics)
            return refined, pred, audit
    return None, None, audit


def _auxiliary_is_safe(
    metrics: dict[str, float],
    parent_metrics: dict[str, float],
    *,
    task_id: str,
    max_regression: float,
) -> bool:
    """Approximate member5's auxiliary gate before selecting a candidate."""

    if str(task_id) != "C":
        return True
    for name in ("mae",):   # nasa_score is report-only (member5.REPORT_ONLY_METRICS)
        before = parent_metrics.get(name)
        after = metrics.get(name)
        if before is None or after is None:
            continue
        before = float(before)
        after = float(after)
        regression = after - before
        limit = float(max_regression) * max(abs(before), 1e-12)
        if regression > limit:
            return False
    return True


def _prefer_candidate(
    value: float,
    safe: bool,
    current_value: float | None,
    current_safe: bool,
    direction: str,
) -> bool:
    """Keep gate-safe candidates ahead of unsafe ones, then compare metric."""

    if current_value is None:
        return True
    if safe != current_safe:
        return safe
    return _better(value, current_value, direction)


def _tail_indices(count: int, ratio: float, new_mask=None) -> np.ndarray:
    """Global recent window when per-group windows are impossible.

    Rows that arrived this round (``new_mask``) are the most recent evidence
    we have, wherever they sit in the projection, so they come first; older
    rows from the tail fill the window up to ``ratio`` of the data.
    """
    size = max(1, int(round(count * ratio)))
    mask = None if new_mask is None else np.asarray(new_mask, dtype=bool).reshape(-1)
    if mask is None or len(mask) != count or not mask.any() or mask.all():
        start = int(count * (1.0 - ratio))
        return np.arange(start, count, dtype=np.int64)
    new = np.flatnonzero(mask)
    if len(new) >= size:
        return new[-size:].astype(np.int64)
    old = np.flatnonzero(~mask)[-(size - len(new)):]
    return np.sort(np.concatenate([old, new])).astype(np.int64)


def recent_window_indices(group_ids, count: int, ratio: float, new_mask=None) -> np.ndarray:
    """Indices of the most recent ``ratio`` of every group, in row order.

    B/C public projections are ordered by bearing/unit.  A global tail slice
    keeps only the last few bearings instead of the latest cycles of every
    bearing, so windows are taken per group.  When groups are unavailable or
    singleton (one group per row), rows that are new this round come first and
    the global tail fills the rest (see ``_tail_indices``).
    """

    ratio = float(ratio)
    if not 0 < ratio <= 1:
        raise TrainingError("window_ratio must be in (0, 1]")
    if count <= 0:
        return np.zeros(0, dtype=np.int64)
    groups = list(group_ids or ())
    if len(groups) != count:
        return _tail_indices(count, ratio, new_mask)
    unique = set(groups)
    if len(unique) <= 1 or len(unique) == count:
        return _tail_indices(count, ratio, new_mask)
    buckets: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        buckets.setdefault(str(group), []).append(index)
    selected: list[int] = []
    for indices in buckets.values():
        keep = max(1, math.ceil(len(indices) * ratio))
        selected.extend(indices[-keep:])
    return np.asarray(sorted(selected), dtype=np.int64)


def _augment(x, y, mode: str):
    """Feature-level augmentation; labels and the input schema stay unchanged."""
    x = np.asarray(x)
    y = np.asarray(y)
    if not len(x):
        return x, y
    rng = np.random.default_rng(17)
    copies = []
    if mode == "sensor_gain" and x.shape[1] == conditioning.A_FEATURE_COUNT:
        # Features from the same gas sensor drift together. Fit the offset
        # scale on the current training window only.
        blocks = x.reshape(len(x), conditioning.A_BLOCKS, conditioning.A_BLOCK_SIZE)
        shape = (len(x), conditioning.A_BLOCKS, 1)
        gain = rng.uniform(0.85, 1.15, shape)
        offset = rng.normal(0.0, 0.04, shape) * blocks.std(axis=0)
        copies.append(((blocks * gain + offset).reshape(x.shape), y))
    if mode in ("jitter", "both"):
        scale = x.std(axis=0)
        scale[scale < 1e-9] = 1.0
        noise = rng.normal(0.0, 0.01, size=x.shape) * scale
        copies.append((x + noise, y))
    if mode in ("scale", "both"):
        factors = 1.0 + rng.uniform(-0.02, 0.02, size=(len(x), 1))
        copies.append((x * factors, y))
    if not copies:
        return x, y
    return (
        np.concatenate([x] + [item[0] for item in copies], axis=0),
        np.concatenate([y] + [item[1] for item in copies], axis=0),
    )


def _long_horizon_units(targets, groups):
    """Count engines with repeated long-life observations, excluding singleton row IDs."""
    if groups is None or len(groups) != len(targets):
        return 0
    labels = np.asarray(groups, dtype=object)[np.asarray(targets) > 300]
    counts = {}
    for label in labels:
        if label:
            counts[label] = counts.get(label, 0) + 1
    return sum(count >= 2 for count in counts.values())


def _short_lifecycle_refresh(bundle, validation, reference, current_rmse):
    """Protect an established late-life gain when the validation tail is missing."""
    at_activation = (reference or {}).get("at_activation") or {}
    previous = at_activation.get("rmse")
    if not isinstance(previous, (float, int)) or not np.isfinite(previous):
        return False
    if not 0 < current_rmse <= .90 * previous:
        return False
    if not (LATE_LIFE_MAX_RUL < np.max(validation.targets) <= 300):
        return False
    if bundle.feature_count != conditioning.FEATURE_COUNT or _long_horizon_units(bundle.targets, bundle.group_ids) < 2:
        return False
    settings = np.round(bundle.features[:, conditioning.SETTINGS_START:])
    return bool(np.all(settings == settings[0]))


def _wall_expired(context, reserve: float = DEFAULT_WALL_RESERVE_SECONDS) -> bool:
    """True when the platform wall clock is too close to start more training."""
    method = getattr(context, "wall_expired", None)
    if callable(method):
        return bool(method(reserve))
    remaining = getattr(context, "wall_remaining", None)
    if callable(remaining):
        value = remaining()
        return value is not None and value <= reserve
    return False


# The task identity must never change: same format, device, task, feature
# paths and classes.  The hidden width may shrink only through the recorded
# structured-pruning migration (the organizer confirmed pruning is allowed as
# long as training continues from the parent rather than replacing it).
IDENTITY_KEYS = (
    "format",
    "device",
    "task",
    "paths",
    "classes",
)


def _assert_parent_architecture(parent_meta, candidate_meta):
    """Candidates must continue the official baseline, not replace its model.

    The task identity (format/device/task/paths/classes) must match the parent
    exactly.  A different hidden width is only accepted when the candidate
    carries the ``hidden_unit_prune`` migration record derived from this parent.
    """

    for key in IDENTITY_KEYS:
        if parent_meta.get(key) != candidate_meta.get(key):
            raise TrainingError(
                f"candidate {key} differs from the parent checkpoint; "
                "only continued training of the parent task is allowed"
            )
    if parent_meta.get("hidden") == candidate_meta.get("hidden") and (
        parent_meta.get("parameter_count") == candidate_meta.get("parameter_count")
    ):
        return
    migration = candidate_meta.get("migration") or {}
    if migration.get("kind") != "hidden_unit_prune" or int(
        migration.get("parent_hidden", -1)
    ) != int(parent_meta.get("hidden", -2)):
        raise TrainingError(
            "candidate architecture differs from the parent checkpoint without a "
            "recorded pruning migration; only continued training of the parent "
            "model is allowed"
        )


def _prune_model(parent, bundle, keep: int, ranking: str):
    """Structured pruning of hidden units, migrated from the parent checkpoint.

    Survivors keep the parent's weights, Adam state, scaler and metadata, so
    training continues from the parent rather than starting a new model.  The
    recorded migration is what ``_assert_parent_architecture`` accepts.
    """
    hidden = int(parent.meta["hidden"])
    keep = max(1, min(int(keep), hidden))
    if keep >= hidden:
        return deepcopy(parent), None
    if ranking == "input_norm":
        score = np.linalg.norm(parent.params["w1"], axis=0)
    elif ranking == "output_abs":
        score = np.linalg.norm(parent.params["w2"], axis=1)
    else:
        score = np.linalg.norm(parent.params["w1"], axis=0) * np.linalg.norm(
            parent.params["w2"], axis=1
        )
    selected = np.sort(np.argsort(score)[-keep:])
    package = import_baselines()
    model = package.model.Model(
        parent.meta["task"],
        parent.meta["paths"],
        parent.meta["classes"],
        bundle.features,
        bundle.targets,
        hidden=keep,
        seed=int(parent.meta["seed"]),
        learning_rate=float(parent.meta["learning_rate"]),
        batch_size=int(parent.meta["batch_size"]),
    )
    for target, source in (
        (model.params, parent.params),
        (model.first, parent.first),
        (model.second, parent.second),
    ):
        target["w1"][:] = source["w1"][:, selected]
        target["b1"][:] = source["b1"][selected]
        target["w2"][:] = source["w2"][selected]
        target["b2"][:] = source["b2"]
    model.mean = parent.mean.copy()
    model.scale = parent.scale.copy()
    model.meta = dict(parent.meta)
    model.meta.update(
        hidden=keep,
        parameter_count=sum(value.size for value in model.params.values()),
        migration={
            "kind": "hidden_unit_prune",
            "parent_hidden": hidden,
            "keep": keep,
            "ranking": ranking,
            "selected": selected.tolist(),
        },
    )
    model.validate()
    return model, model.meta["migration"]


class CandidateTrainer:
    """Pipeline component registered as ``member4.trainer:CandidateTrainer``."""

    supported_actions = (
        "no_update",
        "adaptive_update",
        "finetune",
        "retrain_full",
        "retrain_recent",
    )

    def __init__(self):
        self.context = None

    def bind_round(self, context):
        self.context = context

    def policy_hints(self, dataset_key):
        replay = load_buffer(self.context)
        try:
            stats = self._load_strategy_stats().get(str(dataset_key), {})
        except Exception:
            stats = {}
        hints = policy_hints(dataset_key, replay_available=replay is not None, strategy_stats=stats)
        if dataset_key == "B" and getattr(self.context, "round_index", None) == 1:
            hints["max_candidates"] = 1
            hints["guidance"] = "首轮从官方父模型做一次全量稳健缩放续训，最多5个epoch，验证通过后上线。"
        if (
            str(dataset_key) == "C"
            and getattr(self.context, "round_index", None) == 1
        ):
            hints["max_candidates"] = 1
            hints["max_epochs"] = POLICIES["C"]["idle_max_epochs"]
            hints["idle_max_candidates"] = 1
            hints["first_round_condition_normalization"] = True
        hints["stable_rounds"] = stable_round_streak(getattr(self.context, "round_log", []) or [])
        hints["policy_version"] = {
            "C": C_LATE_LIFE_POLICY_VERSION,
        }.get(str(dataset_key), POLICY_VERSION)
        return hints

    def _adaptive_search_limits(self, params):
        max_candidates = int(params["max_candidates"])
        max_epochs = int(params["max_epochs"])
        if (getattr(self.context, "dataset_key", "") == "B"
                and getattr(self.context, "round_index", None) == 1):
            return 1, min(POLICIES["B"]["max_epochs"], max_epochs)
        if (
            getattr(self.context, "dataset_key", "") == "C"
            and getattr(self.context, "round_index", None) == 1
        ):
            return 1, min(POLICIES["C"]["idle_max_epochs"], max_epochs)
        return max_candidates, max_epochs

    def estimate_training_cost(self, action, params):
        """Return a conservative CPU estimate before training starts."""
        if action == "no_update":
            return 0.0
        if action not in self.supported_actions:
            raise TrainingError(f"unsupported action: {action}")

        rows = 1000
        new_fraction = 0.0
        if self.context is not None and self.context.new_rows is not None:
            mask = np.asarray(self.context.new_rows.new_mask, dtype=bool)
            rows = max(1, len(mask))
            if len(mask):
                new_fraction = float(mask.mean())
        if action == "adaptive_update":
            max_candidates, max_epochs = self._adaptive_search_limits(params)
            plans = candidate_plans(
                getattr(self.context, "dataset_key", ""),
                max_candidates=max_candidates,
                max_epochs=max_epochs,
                new_fraction=new_fraction,
            )
            copies = {"jitter": 2, "scale": 2, "sensor_gain": 2, "both": 3}
            epochs = sum(plan["max_epochs"] * copies.get(plan.get("augment"), 1) for plan in plans)
        else:
            epochs = int(params.get("epochs", 1))

        # Start from a conservative constant, then use this dataset's measured
        # seconds per row-epoch once a completed run has stored one.
        coefficient = self._cost_coefficient() * CPU_ESTIMATE_SAFETY
        return float(epochs * max(rows, 1000) * coefficient)

    def _cost_stats_path(self):
        member_dir = getattr(self.context, "member_dir", None)
        if not callable(member_dir):
            return None
        return member_dir("training") / CPU_COST_STATS_FILE

    def _load_cost_stats(self) -> dict:
        path = self._cost_stats_path()
        if path is None or path.is_symlink() or not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _cost_coefficient(self) -> float:
        key = str(getattr(self.context, "dataset_key", "") or "")
        entry = self._load_cost_stats().get(key, {})
        value = entry.get("cpu_seconds_per_row_epoch") if isinstance(entry, dict) else None
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and 1e-9 < float(value) < 1e-2
        ):
            return float(value)
        return DEFAULT_CPU_SECONDS_PER_ROW_EPOCH

    def _record_cost_units(self, row_epochs: int, cpu_seconds: float) -> None:
        """Update the per-dataset CPU coefficient from a completed run."""
        if row_epochs <= 0:
            return
        if (
            isinstance(cpu_seconds, bool)
            or not isinstance(cpu_seconds, (int, float))
            or cpu_seconds <= 0
        ):
            return
        measurement = float(cpu_seconds) / float(row_epochs)
        if not 1e-9 < measurement < 1e-2:
            return
        path = self._cost_stats_path()
        if path is None:
            return
        stats = self._load_cost_stats()
        key = str(getattr(self.context, "dataset_key", "") or "")
        entry = stats.get(key)
        if not isinstance(entry, dict):
            entry = {}
        samples = int(entry.get("samples", 0)) + 1
        previous = entry.get("cpu_seconds_per_row_epoch")
        if (
            isinstance(previous, (int, float))
            and not isinstance(previous, bool)
            and previous > 0
        ):
            mean = (float(previous) * (samples - 1) + measurement) / samples
        else:
            mean = measurement
        stats[key] = {
            "cpu_seconds_per_row_epoch": float(mean),
            "samples": samples,
            "last_measurement": float(measurement),
            "updated_at": now_utc(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + f".tmp-{uuid.uuid4().hex}")
        temporary.write_text(
            json.dumps(stats, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    def train_candidate(self, bundle, decision, active, budget):
        """Train from the active checkpoint without mutating or promoting it."""
        if decision.action == "no_update":
            return None
        if decision.action not in self.supported_actions:
            raise TrainingError(f"unsupported action: {decision.action}")
        if self.context is None or self.context.checkpoint_path is None:
            raise TrainingError("verified parent checkpoint is required")
        if bundle.targets is None:
            raise TrainingError("labeled training data is required")

        package = import_baselines()
        model = package.model.Model.load(self.context.checkpoint_path)
        self._validate_parent(model, bundle, active)

        requested_seed = decision.params.get("seed", model.meta["seed"])
        if requested_seed != model.meta["seed"]:
            raise TrainingError("resuming requires the parent checkpoint seed")

        if decision.action == "adaptive_update":
            return self._adaptive_candidate(bundle, decision, active, budget)

        if _wall_expired(self.context):
            raise BudgetExceeded("wall clock exhausted before training", name="wall_seconds")
        budget.begin_training_trial()
        policy = getattr(self.context, "training_policy", {}) or {}
        window_mode = str(policy.get("window_mode", "global"))
        weighting = str(policy.get("weighting", "none"))
        train_x, train_y = self._training_data(
            bundle,
            window_ratio=decision.params.get("window_ratio")
            if decision.action == "retrain_recent"
            else None,
            window_mode=window_mode,
        )
        sample_weight = self._sample_weights(bundle, train_y, weighting)
        if "learning_rate" in decision.params:
            model.meta["learning_rate"] = float(
                decision.params["learning_rate"]
            )
        if "batch_size" in decision.params:
            model.meta["batch_size"] = int(decision.params["batch_size"])
        model.validate()

        estimated_cpu = self.estimate_training_cost(
            decision.action,
            decision.params,
        )
        budget.check_cpu(estimated_cpu)

        started = time.process_time()
        try:
            losses = model.fit(
                conditioning.model_inputs(model, train_x),
                train_y,
                int(decision.params["epochs"]),
                sample_weight=sample_weight,
            )
        except Exception as exc:
            raise TrainingError(
                f"industrial model training failed: {type(exc).__name__}: {exc}"
            ) from exc
        cpu_used = time.process_time() - started
        budget.consume_cpu(cpu_used)
        self._record_cost_units(
            len(train_x) * int(decision.params["epochs"]),
            cpu_used,
        )

        candidate = self._candidate_from_model(
            model,
            bundle,
            decision,
            active,
            training_metrics={"loss": float(losses[-1])},
            config={
                "action": decision.action,
                "epochs": int(decision.params["epochs"]),
                "window_ratio": decision.params.get("window_ratio"),
                "window_mode": window_mode,
                "weighting": weighting,
                "learning_rate": float(model.meta["learning_rate"]),
                "batch_size": int(model.meta["batch_size"]),
                "seed": int(model.meta["seed"]),
            },
        )
        try:
            update_buffer(self.context, bundle)
        except Exception:
            pass
        self._save_audit(
            {
                "action": decision.action,
                "selected": candidate.config,
                "trials": [candidate.config],
            }
        )
        return candidate

    def _validate_parent(self, model, bundle, active):
        if model.meta["task"] != bundle.task_type:
            raise TrainingError("checkpoint task does not match the current bundle")
        if len(model.meta["paths"]) != bundle.feature_count:
            raise TrainingError("checkpoint feature schema is incompatible")
        if bundle.task_type == "classification":
            if list(bundle.classes) != list(model.meta["classes"]):
                raise TrainingError("checkpoint class order is incompatible")

        if active.task_id != bundle.task_id:
            raise TrainingError("active model belongs to another task")
        if active.checkpoint_sha256 != self.context.active.checkpoint_sha256:
            raise TrainingError("active checkpoint identity mismatch")

    def _training_arrays(self, bundle, *, window_ratio=None, window_mode="global",
                         replay=None, replay_fraction=0.0, augment=None):
        """Return training features, targets and per-row groups after window/replay/augment."""
        train_x, train_y = bundle.features, bundle.targets
        groups = np.asarray(bundle.group_ids, dtype=object) if bundle.group_ids else None
        if window_ratio is not None:
            delta = getattr(self.context, "new_rows", None)
            new_mask = getattr(delta, "new_mask", None)
            if window_mode == "group":
                indices = recent_window_indices(
                    bundle.group_ids, len(train_x), window_ratio, new_mask=new_mask
                )
            else:
                indices = _tail_indices(len(train_x), window_ratio, new_mask)
            train_x = train_x[indices]
            train_y = train_y[indices]
            if groups is not None:
                groups = groups[indices]
        if replay is not None and replay_fraction > 0:
            current_ids = {str(identity) for identity in bundle.ids}
            replay_indices = [
                index for index, identity in enumerate(replay["ids"])
                if str(identity) not in current_ids
            ]
            count = min(
                len(replay_indices),
                max(1, int(len(train_x) * float(replay_fraction))),
            )
            if count:
                selected = replay_indices[:count]
                train_x = np.concatenate((train_x, replay["features"][selected]), axis=0)
                train_y = np.concatenate((train_y, replay["targets"][selected]), axis=0)
                replay_groups = replay.get("groups")
                if replay_groups is not None and len(replay_groups) == len(replay["ids"]):
                    selected_groups = np.asarray(replay_groups, dtype=object)[selected]
                    groups = (
                        selected_groups if groups is None
                        else np.concatenate((groups, selected_groups))
                    )
        if augment:
            original_count = len(train_y)
            train_x, train_y = _augment(train_x, train_y, str(augment))
            if groups is not None and len(train_y) > original_count:
                groups = np.tile(groups, len(train_y) // original_count)
        if not len(train_x):
            raise TrainingError("training window is empty")
        return train_x, train_y, groups

    def _training_data(self, bundle, *, window_ratio=None, window_mode="global",
                       replay=None, replay_fraction=0.0, augment=None):
        train_x, train_y, _groups = self._training_arrays(
            bundle,
            window_ratio=window_ratio,
            window_mode=window_mode,
            replay=replay,
            replay_fraction=replay_fraction,
            augment=augment,
        )
        return train_x, train_y

    def _sample_weights(self, bundle, targets, weighting, groups=None):
        """Training-only sample weights; the checkpoint format is unchanged."""
        if weighting in (None, "", "none"):
            return None
        values = np.asarray(targets)
        if weighting == "c_lifecycle":
            return np.where(values <= LATE_LIFE_MAX_RUL, 1.0, 0.35)
        if weighting == "c_refresh_midlife":
            return np.select([values <= LATE_LIFE_MAX_RUL, values <= 300],
                             [1.0, 2.0], default=0.35)
        if weighting == "group_balance":
            if groups is None or len(groups) != len(values):
                return None
            labels = np.asarray([str(group) for group in groups])
            unique, counts = np.unique(labels, return_counts=True)
            inverse = {
                str(group): 1.0 / float(count)
                for group, count in zip(unique, counts)
            }
            weights = np.asarray([inverse[str(group)] for group in labels], dtype=np.float64)
        elif bundle.task_type == "classification" and weighting == "class_balance":
            labels = values.astype(np.int64)
            counts = np.bincount(labels, minlength=len(bundle.classes)).astype(np.float64)
            inverse = np.zeros_like(counts)
            present = counts > 0
            inverse[present] = 1.0 / counts[present]
            weights = inverse[labels]
        elif bundle.task_type == "regression" and weighting in ("low_rul", "nasa"):
            y = values.astype(np.float64)
            scale = max(float(np.percentile(y, 95)), 1e-9)
            weights = 1.0 + 2.0 * (1.0 - np.clip(y / scale, 0.0, 1.0))
            if weighting == "nasa":
                weights = np.power(weights, 1.5)
        else:
            return None
        weights = np.clip(np.asarray(weights, dtype=np.float64), 1e-6, 10.0)
        mean = float(weights.mean())
        if not np.isfinite(mean) or mean <= 0:
            return None
        return weights / mean

    def _adaptive_candidate(self, bundle, decision, active, budget):
        validation = getattr(self.context, "eval_bundle", None)
        if validation is None or validation.targets is None:
            raise TrainingError("adaptive_update requires a labeled validation bundle")
        if validation.task_id != bundle.task_id or validation.task_type != bundle.task_type:
            raise TrainingError("validation bundle does not match the training task")
        full_validation = validation
        late_rows = None
        if str(validation.task_id) == "C" and validation.task_type == "regression":
            late_rows = late_life_indices(full_validation.targets)
            validation = late_life_bundle(
                validation,
                max_rul=LATE_LIFE_MAX_RUL,
            )
        gate = getattr(self.context, "gate", {}) or {}
        metric_name = str(gate.get("metric_name") or (
            "macro_f1" if bundle.task_type == "classification" else "rmse"
        ))
        direction = str(gate.get("direction") or (
            "maximize" if bundle.task_type == "classification" else "minimize"
        ))
        if direction not in ("maximize", "minimize"):
            raise TrainingError("invalid validation metric direction")
        max_regression = float(gate.get("max_regression", 0.02))

        new_fraction = 1.0
        new_rows = getattr(self.context, "new_rows", None)
        if new_rows is not None:
            mask = np.asarray(new_rows.new_mask, dtype=bool)
            if len(mask):
                new_fraction = float(np.mean(mask))
        replay = load_buffer(
            self.context,
            feature_count=bundle.feature_count,
            task_type=bundle.task_type,
        )
        max_candidates, max_epochs = self._adaptive_search_limits(decision.params)
        plans = candidate_plans(
            getattr(self.context, "dataset_key", bundle.task_id),
            max_candidates=max_candidates,
            max_epochs=max_epochs,
            new_fraction=new_fraction,
            replay_available=replay is not None,
            strategy_stats=self._load_strategy_stats().get(str(bundle.task_id), {}),
        )
        trial_limit = budget.limits["max_training_trials_per_stage"]
        if trial_limit is not None and len(plans) > int(trial_limit):
            raise TrainingError(
                "adaptive candidate plan count exceeds training trial budget"
            )
        estimated_cpu = self.estimate_training_cost("adaptive_update", decision.params)
        budget.check_cpu(estimated_cpu)

        parent_model = import_baselines().model.Model.load(self.context.checkpoint_path)
        parent_inputs = conditioning.model_inputs(parent_model, full_validation.features)
        parent_predictions, parent_metrics, parent_full_metrics = _score_validation_views(
            parent_model, parent_inputs, full_validation, validation, late_rows)
        del parent_inputs
        if (str(bundle.task_id) == "C" and max_candidates == 1 and max_epochs > 1
                and (getattr(self.context, "round_index", None) or 0) > 1
                and plans[0]["name"] == "condition-full-lifecycle"
                and _short_lifecycle_refresh(bundle, full_validation, getattr(self.context, "reference", None),
                                             parent_metrics["rmse"])):
            plans = [dict(plans[0], name="condition-lifecycle-short",
                          max_epochs=min(3, max_epochs), learning_rate=.0001,
                          anchor_lambda=.001, swa=False)]
        if (str(bundle.task_id) == "C" and max_candidates == max_epochs == 1
                and (getattr(self.context, "round_index", None) or 0) > 1
                and plans[0]["name"] == "light-recent"
                and _long_horizon_units(bundle.targets, bundle.group_ids) >= 2
                and min(np.count_nonzero(mask) for mask in (
                    bundle.targets <= 200, (bundle.targets > 200) & (bundle.targets <= 300),
                    bundle.targets > 300)) >= 32):
            plans = [{"name": "lifecycle-consensus", "action": "retrain_full", "max_epochs": 1,
                      "learning_rate": .0001, "weighting": "c_refresh_midlife",
                      "anchor_lambda": .001, "worst_penalty": .5}]
        parent_score = float(parent_metrics[metric_name])
        parent_worst_batch = (
            _worst_batch_rmse(validation.targets, parent_predictions)
            if validation.task_type == "regression" and metric_name == "rmse"
            else None
        )
        trials = []
        selected = None
        selected_plan = None
        selected_metric = None
        selected_selection = None
        selected_safe = False
        selected_group = None
        selected_worst = None
        parent_path = Path(self.context.checkpoint_path)
        total_row_epochs = 0
        total_cpu = 0.0
        for slot, plan in enumerate(plans, start=1):
            if _wall_expired(self.context):
                break
            budget.begin_training_trial()
            started = time.process_time()
            replaced_plan = None
            if (parent_full_metrics is not None and metric_name == "rmse"
                    and (getattr(self.context, "round_index", None) or 0) > 1
                    and slot == len(plans) and selected is not None and not selected_safe
                    and selected_metrics["rmse"] < parent_score
                    and selected_metrics["full_rmse"] > parent_full_metrics["rmse"]):
                # The earlier candidate helped late life but failed the full-life audit.
                # Spend the remaining slot on a small update from the same parent.
                replaced_plan = plan["name"]
                plan = {"name": "condition-anchored-short", "action": "retrain_full",
                        "max_epochs": min(3, max_epochs), "learning_rate": .0001,
                        "anchor_lambda": .001, "condition_norm": True,
                        "condition_clusters": 6, "condition_sensor_clip": 2.5}
            worst_penalty = float(plan.get("worst_penalty", 0.0))
            trial = {
                "name": plan["name"],
                "action": plan["action"],
                "window_ratio": plan.get("window_ratio"),
                "requested_epochs": plan["max_epochs"],
                "epochs": [],
            }
            if plan.get("data_mode"):
                trial["data_mode"] = plan["data_mode"]
            if replaced_plan is not None:
                trial["replaced_plan"] = replaced_plan
            if worst_penalty > 0:
                trial["worst_penalty"] = worst_penalty
            epoch_best = None
            epoch_best_metric = None
            epoch_best_selection = None
            epoch_best_safe = False
            epoch_best_loss = None
            try:
                parent_model = import_baselines().model.Model.load(parent_path)
                anchor_params = {
                    name: value.copy() for name, value in parent_model.params.items()
                }
                transform = plan.get("transform") or {}
                if transform.get("kind") == "prune_hidden":
                    model, migration = _prune_model(
                        parent_model,
                        bundle,
                        int(transform.get("keep", parent_model.meta["hidden"])),
                        str(transform.get("ranking", "combined")),
                    )
                    if migration is not None:
                        trial["migration"] = migration
                        trial["hidden"] = int(model.meta["hidden"])
                else:
                    model = deepcopy(parent_model)
                if "learning_rate" in plan:
                    model.meta["learning_rate"] = float(plan["learning_rate"])
                if "batch_size" in plan:
                    model.meta["batch_size"] = int(plan["batch_size"])
                model.validate()
                train_x, train_y, train_groups = self._training_arrays(
                    bundle,
                    window_ratio=plan.get("window_ratio"),
                    window_mode=str(plan.get("window_mode", "global")),
                    replay=replay if plan.get("data_mode") == "replay" else None,
                    replay_fraction=float(plan.get("replay_fraction", 0.0)),
                    augment=plan.get("augment"),
                )
                if plan.get("condition_norm"):
                    model.meta["condition_normalizer"] = (
                        conditioning.fit_condition_normalizer(
                            np.asarray(train_x, dtype=np.float64),
                            clusters=int(plan.get("condition_clusters", 8)),
                            seed=int(model.meta["seed"]),
                            sensor_clip=float(
                                plan.get("condition_sensor_clip", 0.0)
                            ),
                        )
                    )
                    trial["condition_norm"] = True
                    trial["condition_clusters"] = int(
                        plan.get("condition_clusters", 8)
                    )
                    trial["condition_sensor_clip"] = float(
                        plan.get("condition_sensor_clip", 0.0)
                    )
                if plan.get("gas_block_norm"):
                    model.meta["gas_sensor_normalizer"] = (
                        conditioning.fit_gas_sensor_normalizer(
                            np.asarray(train_x, dtype=np.float64)
                        )
                    )
                    trial["gas_block_norm"] = True
                if plan.get("bearing_norm"):
                    model.meta["bearing_normalizer"] = conditioning.fit_bearing_normalizer(
                        train_x, first_round=getattr(self.context, "round_index", None) == 1
                    )
                    trial["bearing_norm"] = True
                # The active checkpoint may already carry a transform even
                # when a light/replay plan does not fit a new one.
                train_x = conditioning.model_inputs(model, train_x)
                # Each plan owns its scaler. Only MLP weights change between epochs.
                validation_inputs = conditioning.model_inputs(model, full_validation.features)
                if plan.get("max_training_rul") is not None:
                    max_training_rul = int(plan["max_training_rul"])
                    horizon_rows = train_y <= max_training_rul
                    if not np.any(horizon_rows):
                        raise TrainingError(
                            "training horizon removed every row"
                        )
                    train_x = np.asarray(train_x)[horizon_rows]
                    train_y = np.asarray(train_y)[horizon_rows]
                    if train_groups is not None:
                        train_groups = np.asarray(train_groups)[horizon_rows]
                    trial["max_training_rul"] = max_training_rul
                sample_weight = self._sample_weights(
                    bundle, train_y, plan.get("weighting"), groups=train_groups
                )
                anchor_lambda = float(plan.get("anchor_lambda", 0.0))
                # A pruned model has different tensor shapes from the parent.
                use_anchor = anchor_lambda > 0 and "migration" not in trial
                snapshots = []
                trial["training_rows"] = int(len(train_x))
                policy = POLICIES.get(str(bundle.task_id), {})
                patience = int(
                    plan.get(
                        "early_stop_patience",
                        policy.get("early_stop_patience", 2),
                    )
                )
                min_epochs = int(
                    plan.get(
                        "early_stop_min_epochs",
                        policy.get("early_stop_min_epochs", 1),
                    )
                )
                for key in ("window_mode", "learning_rate", "batch_size", "weighting",
                            "swa", "anchor_lambda", "augment"):
                    if key in plan:
                        trial[key] = plan[key]
                curriculum = (plan["name"] == "condition-full-lifecycle"
                              and getattr(self.context, "round_index", None) == 1
                              and plan["max_epochs"] >= 14
                              and np.any(train_y <= 300))
                if curriculum:
                    train_units = _long_horizon_units(train_y, train_groups)
                    validation_units = _long_horizon_units(full_validation.targets, full_validation.group_ids)
                    # Repeated rows from one trajectory cannot establish transfer across engines.
                    curriculum = train_units >= 2 and validation_units >= 2
                    trial["curriculum_support"] = {"train_units_above_300": train_units,
                                                   "validation_units_above_300": validation_units,
                                                   "eligible": curriculum}
                epoch_x, epoch_y, epoch_weights = train_x, train_y, sample_weight
                warm_epochs = 9
                if curriculum:
                    horizon = train_y <= 300
                    epoch_x, epoch_y, epoch_weights = train_x[horizon], train_y[horizon], None
                    model.meta["learning_rate"] = .012
                    trial.update(swa=False, learning_rate=.012, weighting="late_then_full")
                    trial["curriculum"] = {"warm_epochs": warm_epochs, "max_warm_rul": 300,
                                           "warm_rows": len(epoch_y), "warm_lr": .012,
                                           "full_lr": .003, "long_weight": .5}
                    plan = dict(plan, swa=False, learning_rate=.012, weighting="late_then_full",
                                curriculum=trial["curriculum"], correction_learning_rate=.003)
                for epoch in range(1, plan["max_epochs"] + 1):
                    if _wall_expired(self.context):
                        break
                    if curriculum and epoch == warm_epochs + 1:
                        epoch_x, epoch_y = train_x, train_y
                        epoch_weights = np.where(train_y <= LATE_LIFE_MAX_RUL, 1., .5)
                        model.meta["learning_rate"] = .003
                    elif not curriculum and epoch == 9 and plan.get("condition_norm") and plan.get("weighting") == "c_lifecycle":
                        sample_weight, residual = conditioning.long_life_training_weights(
                            model, train_x, train_y, sample_weight
                        )
                        trial["training_high_rul_residual"] = residual
                        epoch_weights = sample_weight
                        if "correction_learning_rate" in plan:
                            model.meta["learning_rate"] = plan["correction_learning_rate"]
                            trial["correction_learning_rate"] = model.meta["learning_rate"]
                    losses = model.fit(
                        epoch_x,
                        epoch_y,
                        1,
                        sample_weight=epoch_weights,
                        anchor_params=anchor_params if use_anchor else None,
                        anchor_lambda=anchor_lambda if use_anchor else 0.0,
                    )
                    total_row_epochs += len(epoch_x)
                    if plan["name"] == "lifecycle-consensus":
                        trial["consensus_step_scale"] = CONSENSUS_STEP_SCALE
                        trial["retained_parameters"] = restrict_lifecycle_step(
                            parent_model, model, epoch_x, epoch_y
                        )
                    if plan.get("swa") and not curriculum:
                        snapshots.append(
                            {name: value.copy() for name, value in model.params.items()}
                        )
                    predictions, metrics, full_metrics = _score_validation_views(
                        model, validation_inputs, full_validation, validation, late_rows)
                    if metric_name not in metrics:
                        raise TrainingError(f"validation metric is missing: {metric_name}")
                    if full_metrics is not None:
                        metrics["full_rmse"] = full_metrics["rmse"]
                        metrics["full_mae"] = full_metrics["mae"]
                    score = float(metrics[metric_name])
                    gate_safe = _auxiliary_is_safe(
                        metrics,
                        parent_metrics,
                        task_id=validation.task_id,
                        max_regression=max_regression,
                    )
                    if parent_full_metrics is not None:
                        gate_safe = gate_safe and (
                            metrics["full_rmse"]
                            <= parent_full_metrics["rmse"] + 1e-12
                        )
                    epoch_record = {
                        "epoch": epoch,
                        "loss": float(losses[-1]),
                        "metrics": dict(metrics),
                        "gate_safe": gate_safe,
                    }
                    trial["epochs"].append(epoch_record)
                    mean_delta = (
                        score - parent_score
                        if direction == "maximize"
                        else parent_score - score
                    )
                    # Always audit the worst group so every trial is comparable;
                    # only plans that ask for it pay a selection penalty.
                    group_info = _group_deltas(
                        model, parent_model, validation, metric_name, direction,
                        candidate_predictions=predictions,
                        parent_predictions=parent_predictions,
                    )
                    worst_batch = (
                        _worst_batch_rmse(validation.targets, predictions)
                        if parent_worst_batch is not None
                        else None
                    )
                    selection_score = _selection_score(validation.task_id, mean_delta, parent_full_metrics,
                                                       metrics, group_info, worst_penalty, parent_worst_batch, worst_batch)
                    if (not curriculum or epoch > warm_epochs) and _prefer_candidate(
                        selection_score,
                        gate_safe,
                        epoch_best_selection,
                        epoch_best_safe,
                        "maximize",
                    ):
                        epoch_best = deepcopy(model)
                        epoch_best_metric = score
                        epoch_best_selection = selection_score
                        epoch_best_safe = gate_safe
                        epoch_best_loss = float(losses[-1])
                        trial["best_epoch"] = epoch
                        trial["best_gate_safe"] = gate_safe
                        trial["best_metrics"] = dict(metrics)
                        trial["best_loss"] = epoch_best_loss
                        trial["selection_score"] = selection_score
                        if worst_batch is not None:
                            trial["worst_batch_rmse"] = float(worst_batch)
                            trial["worst_batch_delta"] = float(
                                parent_worst_batch - worst_batch
                            )
                        if group_info is not None:
                            trial["worst_group"] = group_info["worst_group"]
                            trial["worst_group_score"] = group_info["worst_score"]
                            trial["worst_group_delta"] = group_info["worst_delta"]
                            trial["degraded_group"] = group_info["degraded_group"]
                            trial["degraded_delta"] = group_info["degraded_delta"]
                            trial["group_count"] = group_info["group_count"]
                    if should_stop_epoch(
                        epoch,
                        trial.get("best_epoch"),
                        patience=patience,
                        min_epochs=min_epochs,
                    ):
                        trial["stopped_early"] = True
                        break
                trial["epochs_run"] = len(trial["epochs"])
                if plan.get("swa") and snapshots:
                    window = max(1, min(int(plan.get("swa_window", len(snapshots))), len(snapshots)))
                    chosen = snapshots[-window:]
                    averaged = {
                        name: np.mean([snapshot[name] for snapshot in chosen], axis=0)
                        for name in chosen[0]
                    }
                    swa_model = deepcopy(model)
                    swa_model.params = averaged
                    swa_model.validate()
                    swa_predictions, swa_metrics, swa_full_metrics = _score_validation_views(
                        swa_model, validation_inputs, full_validation, validation, late_rows)
                    if metric_name not in swa_metrics:
                        raise TrainingError(f"validation metric is missing: {metric_name}")
                    if swa_full_metrics is not None:
                        swa_metrics["full_rmse"] = swa_full_metrics["rmse"]
                        swa_metrics["full_mae"] = swa_full_metrics["mae"]
                    swa_score = float(swa_metrics[metric_name])
                    swa_safe = _auxiliary_is_safe(
                        swa_metrics,
                        parent_metrics,
                        task_id=validation.task_id,
                        max_regression=max_regression,
                    )
                    if parent_full_metrics is not None:
                        swa_safe = swa_safe and (
                            swa_metrics["full_rmse"]
                            <= parent_full_metrics["rmse"] + 1e-12
                        )
                    swa_mean_delta = (
                        swa_score - parent_score
                        if direction == "maximize"
                        else parent_score - swa_score
                    )
                    swa_group = _group_deltas(
                        swa_model, parent_model, validation, metric_name, direction,
                        candidate_predictions=swa_predictions,
                        parent_predictions=parent_predictions,
                    )
                    swa_worst_batch = (
                        _worst_batch_rmse(validation.targets, swa_predictions)
                        if parent_worst_batch is not None
                        else None
                    )
                    swa_selection = _selection_score(validation.task_id, swa_mean_delta, parent_full_metrics,
                                                     swa_metrics, swa_group, worst_penalty, parent_worst_batch, swa_worst_batch)
                    trial["swa"] = {
                        "window": len(chosen),
                        "metrics": dict(swa_metrics),
                        "score": swa_score,
                        "selection_score": swa_selection,
                    }
                    if swa_worst_batch is not None:
                        trial["swa"]["worst_batch_rmse"] = float(swa_worst_batch)
                        trial["swa"]["worst_batch_delta"] = float(
                            parent_worst_batch - swa_worst_batch
                        )
                    if swa_group is not None:
                        trial["swa"].update({
                            "worst_group": swa_group["worst_group"],
                            "worst_group_score": swa_group["worst_score"],
                            "worst_group_delta": swa_group["worst_delta"],
                            "degraded_group": swa_group["degraded_group"],
                            "degraded_delta": swa_group["degraded_delta"],
                            "group_count": swa_group["group_count"],
                        })
                    if _prefer_candidate(
                        swa_selection,
                        swa_safe,
                        epoch_best_selection,
                        epoch_best_safe,
                        "maximize",
                    ):
                        epoch_best = swa_model
                        epoch_best_metric = swa_score
                        epoch_best_selection = swa_selection
                        epoch_best_safe = swa_safe
                        epoch_best_loss = float(losses[-1]) if losses else 0.0
                        trial["best_epoch"] = f"swa-{len(chosen)}"
                        trial["best_gate_safe"] = swa_safe
                        trial["best_metrics"] = dict(swa_metrics)
                        trial["best_loss"] = epoch_best_loss
                        trial["selection_score"] = swa_selection
                        if swa_worst_batch is not None:
                            trial["worst_batch_rmse"] = float(swa_worst_batch)
                            trial["worst_batch_delta"] = float(
                                parent_worst_batch - swa_worst_batch
                            )
                        if swa_group is not None:
                            trial["worst_group"] = swa_group["worst_group"]
                            trial["worst_group_score"] = swa_group["worst_score"]
                            trial["worst_group_delta"] = swa_group["worst_delta"]
                            trial["degraded_group"] = swa_group["degraded_group"]
                            trial["degraded_delta"] = swa_group["degraded_delta"]
                            trial["group_count"] = swa_group["group_count"]
                        trial["swa"]["selected"] = True
                if (not curriculum and plan["name"] == "condition-full-lifecycle" and metric_name == "rmse"
                        and getattr(self.context, "round_index", None) == 1
                        and epoch_best_safe and trial["epochs_run"] >= 9
                        and not _wall_expired(self.context)):
                    refined, predictions, audit = _calibrate_c_head(
                        epoch_best, train_x, train_y, validation, full_validation,
                        trial["best_metrics"], trial["worst_batch_rmse"], parent_metrics, max_regression,
                    )
                    trial["output_calibration"] = audit
                    for repair_key in ("residual_repair", "lifecycle_repair"):
                        if _wall_expired(self.context):
                            break
                        current = refined if refined is not None else epoch_best
                        before = (audit["after"] if refined is not None else
                                  dict(trial["best_metrics"], worst_batch_rmse=trial["worst_batch_rmse"]))
                        repaired, repaired_predictions, repair_audit = _repair_c_hidden(
                            current, train_x, train_y, validation, full_validation,
                            before, parent_metrics, max_regression, self.context,
                            lifecycle=(repair_key == "lifecycle_repair"),
                        )
                        trial[repair_key] = repair_audit
                        if repaired is not None:
                            refined, predictions, audit = repaired, repaired_predictions, repair_audit
                    if refined is not None:
                        epoch_best = refined
                        metrics = dict(audit["after"])
                        worst = metrics.pop("worst_batch_rmse")
                        epoch_best_metric = metrics["rmse"]
                        epoch_best_selection = _selection_score(
                            "C", parent_score - epoch_best_metric, parent_full_metrics,
                            metrics, None, 0, parent_worst_batch, worst,
                        )
                        trial.update(best_metrics=metrics, worst_batch_rmse=worst,
                                     worst_batch_delta=parent_worst_batch - worst,
                                     selection_score=epoch_best_selection)
                        groups = _group_deltas(refined, parent_model, validation, metric_name, direction,
                                               predictions, parent_predictions)
                        if groups:
                            trial.update(worst_group=groups["worst_group"],
                                         worst_group_score=groups["worst_score"],
                                         worst_group_delta=groups["worst_delta"],
                                         degraded_group=groups["degraded_group"],
                                         degraded_delta=groups["degraded_delta"],
                                         group_count=groups["group_count"])
            except BudgetExceeded:
                raise
            except Exception as exc:
                trial["error"] = f"{type(exc).__name__}: {exc}"[:512]
            finally:
                elapsed = time.process_time() - started
                budget.consume_cpu(elapsed)
                total_cpu += elapsed
            trial["epochs_run"] = len(trial["epochs"])
            trials.append(trial)

            if epoch_best is not None and _prefer_candidate(
                epoch_best_selection,
                epoch_best_safe,
                selected_selection,
                selected_safe,
                "maximize",
            ):
                selected = epoch_best
                selected_plan = plan
                selected_metric = epoch_best_metric
                selected_selection = epoch_best_selection
                selected_safe = epoch_best_safe
                selected_loss = epoch_best_loss
                selected_metrics = dict(trial["best_metrics"])
                selected_group = trial.get("worst_group")
                selected_worst = trial.get("worst_group_delta")

        self._record_cost_units(total_row_epochs, total_cpu)
        if selected is None:
            if _wall_expired(self.context):
                raise BudgetExceeded(
                    "wall clock exhausted before any adaptive candidate",
                    name="wall_seconds",
                )
            detail = trials[-1].get("error", "all candidate plans failed") if trials else "no plans"
            raise TrainingError(f"adaptive search produced no candidate: {detail}")

        stats = self._update_strategy_stats(
            bundle.task_id,
            metric_name,
            parent_score,
            direction,
            trials,
            selected_plan["name"],
        )
        try:
            replay_record = update_buffer(self.context, bundle)
            replay_rows = 0 if replay_record is None else len(replay_record["features"])
        except Exception as exc:
            replay_rows = 0
            replay_record = None
            replay_error = f"{type(exc).__name__}: {exc}"[:512]
        else:
            replay_error = None

        candidate = self._candidate_from_model(
            selected,
            bundle,
            decision,
            active,
            training_metrics={**selected_metrics, "loss": float(selected_loss)},
            config={
                "action": "adaptive_update",
                "selected_plan": dict(selected_plan),
                "selected_gate_safe": bool(selected_safe),
                "max_candidates": int(decision.params["max_candidates"]),
                "max_epochs": int(decision.params["max_epochs"]),
                "window_mode": str(selected_plan.get("window_mode", "global")),
                "weighting": str(selected_plan.get("weighting", "none")),
                "swa": bool(selected_plan.get("swa")),
                "anchor_lambda": float(selected_plan.get("anchor_lambda", 0.0)),
                "augment": selected_plan.get("augment"),
                "learning_rate": float(selected.meta["learning_rate"]),
                "batch_size": int(selected.meta["batch_size"]),
                "seed": int(selected.meta["seed"]),
                "new_rows_fraction": round(new_fraction, 6),
                "replay_rows_used": 0 if replay is None else len(replay["features"]),
                "replay_rows_saved": replay_rows,
                "replay_error": replay_error,
                "strategy_stats": stats,
                "gate_safe": selected_safe,
                "auxiliary_gate": {
                    "task_id": str(bundle.task_id),
                    "max_regression": max_regression,
                },
                "trials": trials,
            },
        )
        self._save_audit({
            "action": "adaptive_update",
            "selected": candidate.config,
            "trials": trials,
        })
        return candidate

    def _candidate_from_model(
        self, model, bundle, decision, active, *, training_metrics, config
    ):
        parent_path = getattr(self.context, "checkpoint_path", None)
        if parent_path is None:
            raise TrainingError("verified parent checkpoint is required")
        parent = import_baselines().model.Model.load(parent_path)
        _assert_parent_architecture(parent.meta, model.meta)
        if int(model.meta.get("steps", 0)) <= int(parent.meta.get("steps", 0)):
            raise TrainingError(
                "candidate did not advance the parent checkpoint; "
                "training must continue from the official baseline"
            )
        with tempfile.TemporaryDirectory(prefix="zhixun-member4-") as directory:
            checkpoint = Path(directory) / "checkpoint.npz"
            model.save(checkpoint)
            payload = checkpoint.read_bytes()

        return CandidateModel(
            candidate_id=f"cand-{uuid.uuid4()}",
            task_id=bundle.task_id,
            stage_id=bundle.stage_id,
            attempt_id=decision.attempt_id,
            checkpoint_uri="candidate/checkpoint.npz",
            checkpoint_sha256=sha256_bytes(payload),
            parent_checkpoint_sha256=active.checkpoint_sha256,
            training_metrics=training_metrics,
            config=config,
            seed=int(model.meta["seed"]),
            checkpoint_bytes=payload,
        )

    def _save_audit(self, record: dict):
        member_dir = getattr(self.context, "member_dir", None)
        if not callable(member_dir):
            return
        folder = member_dir("training")
        path = folder / "latest.json"
        path.write_text(
            json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2),
            encoding="utf-8",
        )
        with (folder / "audit.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _load_strategy_stats(self) -> dict:
        member_dir = getattr(self.context, "member_dir", None)
        if not callable(member_dir):
            return {}
        path = member_dir("training") / "strategy_stats.json"
        if not path.is_file() or path.is_symlink():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _update_strategy_stats(
        self,
        dataset_key: str,
        metric_name: str,
        parent_score: float,
        direction: str,
        trials: list[dict],
        selected_name: str,
    ) -> dict:
        stats = self._load_strategy_stats()
        dataset = stats.setdefault(str(dataset_key), {})
        scale = max(abs(parent_score), 1e-12)
        for trial in trials:
            if "best_metrics" not in trial:
                continue
            score = float(trial["best_metrics"][metric_name])
            improvement = score - parent_score if direction == "maximize" else parent_score - score
            normalized = improvement / scale
            entry = dataset.setdefault(trial["name"], {
                "trials": 0,
                "wins": 0,
                "mean_improvement": 0.0,
                "last_improvement": 0.0,
            })
            count = int(entry.get("trials", 0)) + 1
            mean = float(entry.get("mean_improvement", 0.0))
            entry["trials"] = count
            entry["mean_improvement"] = (mean * (count - 1) + normalized) / count
            entry["last_improvement"] = normalized
            if trial["name"] == selected_name:
                entry["wins"] = int(entry.get("wins", 0)) + 1
        member_dir = getattr(self.context, "member_dir", None)
        if callable(member_dir):
            folder = member_dir("training")
            path = folder / "strategy_stats.json"
            temporary = folder / "strategy_stats.json.tmp"
            temporary.write_text(
                json.dumps(stats, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2),
                encoding="utf-8",
            )
            temporary.replace(path)
        return dataset
