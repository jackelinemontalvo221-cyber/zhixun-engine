#!/usr/bin/env python3
"""CPU-only C experiments that preserve the official MLP architecture."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from member4.trainer import _validation_metrics
from tests.test_member4_trainer import load_case
from zhixun_harness.official import import_baselines


def _row_weights(kind: str, target: np.ndarray, raw_target: np.ndarray) -> np.ndarray:
    if kind == "none":
        return np.ones(len(target), dtype=np.float64)
    if kind == "low_rul":
        scale = max(float(raw_target.max()), 1.0)
        return 1.0 + 1.5 * (1.0 - np.clip(raw_target / scale, 0.0, 1.0))
    raise ValueError(kind)


def fit_custom(
    parent,
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    learning_rate: float,
    loss: str,
    weight_kind: str = "none",
    swa_window: int = 0,
):
    """Continue the official MLP with a configurable regression loss."""

    model = copy.deepcopy(parent)
    model.meta["learning_rate"] = float(learning_rate)
    normalized = model.normalized(np.asarray(x, dtype=np.float64))
    raw_target = np.asarray(y, dtype=np.float64).reshape(-1)
    target = (
        raw_target - float(model.meta["target_mean"])
    ) / float(model.meta["target_scale"])
    sample_weights = _row_weights(weight_kind, target, raw_target)
    snapshots = []

    for _ in range(epochs):
        rng = np.random.default_rng(
            np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]])
        )
        order = rng.permutation(len(normalized))
        for start in range(0, len(order), model.meta["batch_size"]):
            indices = order[start : start + model.meta["batch_size"]]
            batch = normalized[indices]
            expected = target[indices]
            weights = sample_weights[indices]
            hidden, logits = model.forward(batch)
            error = logits[:, 0] - expected

            if loss == "mse":
                delta = (2.0 * weights * error / len(indices))[:, None]
            elif loss.startswith("huber"):
                threshold = float(loss.removeprefix("huber"))
                clipped = np.clip(error, -threshold, threshold)
                delta = (2.0 * weights * clipped / len(indices))[:, None]
            elif loss.startswith("asym"):
                over_weight = float(loss.removeprefix("asym"))
                factor = np.where(error > 0, over_weight, 1.0)
                delta = (
                    2.0 * weights * factor * error / len(indices)
                )[:, None]
            elif loss.startswith("pinball"):
                quantile = float(loss.removeprefix("pinball"))
                gradient = np.where(error < 0, -(1.0 - quantile), quantile)
                delta = (
                    weights * gradient / len(indices)
                )[:, None]
            else:
                raise ValueError(f"unknown loss: {loss}")

            gradients = {
                "w2": hidden.T @ delta,
                "b2": delta.sum(axis=0),
            }
            hidden_delta = (delta @ model.params["w2"].T) * (1.0 - hidden**2)
            gradients["w1"] = batch.T @ hidden_delta
            gradients["b1"] = hidden_delta.sum(axis=0)
            norm = math.sqrt(
                sum(float(np.sum(gradient * gradient)) for gradient in gradients.values())
            )
            if not math.isfinite(norm):
                raise ValueError("nonfinite gradient")

            model.meta["steps"] += 1
            for name, gradient in gradients.items():
                gradient *= min(1.0, 5.0 / max(norm, 1e-12))
                model.first[name] = (
                    0.9 * model.first[name] + 0.1 * gradient
                )
                model.second[name] = (
                    0.999 * model.second[name] + 0.001 * gradient**2
                )
                first = model.first[name] / (1.0 - 0.9 ** model.meta["steps"])
                second = model.second[name] / (1.0 - 0.999 ** model.meta["steps"])
                model.params[name] -= (
                    model.meta["learning_rate"]
                    * first
                    / (np.sqrt(second) + 1e-8)
                )
        model.meta["epochs"] += 1
        model.validate()
        snapshots.append(copy.deepcopy(model))

    def averaged(items):
        if not items:
            return None
        result = copy.deepcopy(items[-1])
        for name in result.params:
            result.params[name] = np.mean(
                [item.params[name] for item in items], axis=0
            )
        result.validate()
        return result

    return {
        "epochs": snapshots,
        "ema": averaged(snapshots[-min(5, len(snapshots)) :]),
        "swa": averaged(snapshots[-swa_window:]) if swa_window else None,
    }


def score(model, validation) -> dict[str, float]:
    result = _validation_metrics(model, validation)
    return {key: float(result[key]) for key in ("rmse", "mae", "nasa_score")}


def main() -> int:
    model, _bundle, _active, context, _ = load_case(
        "C", "cpu-c-guide-20261110-v1"
    )
    package = import_baselines()
    train_rows = [
        json.loads(line)
        for line in Path("cpu-c-guide-20261110-v1/public/train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    x = np.asarray(
        [package.data.flatten(row["inputs"])[1] for row in train_rows],
        dtype=np.float64,
    )
    y = np.asarray([row["answer"] for row in train_rows], dtype=np.float64)
    validation = context.eval_bundle
    baseline = score(model, validation)
    print("BASELINE", baseline, flush=True)

    experiments = [
        ("mse", "none", 0.002),
        ("huber0.5", "none", 0.002),
        ("huber1.0", "none", 0.002),
        ("asym2.0", "none", 0.002),
        ("asym3.0", "none", 0.002),
        ("mse", "low_rul", 0.002),
        ("pinball0.55", "none", 0.002),
    ]

    rows = []
    for loss, weight_kind, learning_rate in experiments:
        fitted = fit_custom(
            model,
            x,
            y,
            epochs=20,
            learning_rate=learning_rate,
            loss=loss,
            weight_kind=weight_kind,
            swa_window=3,
        )
        candidates = {
            "epoch": fitted["epochs"][-1],
            "ema": fitted["ema"],
            "swa": fitted["swa"],
        }
        for selection, candidate in candidates.items():
            if candidate is None:
                continue
            metrics = score(candidate, validation)
            rows.append(
                {
                    "loss": loss,
                    "weight": weight_kind,
                    "learning_rate": learning_rate,
                    "selection": selection,
                    **metrics,
                    "improvement_percent": (
                        (baseline["rmse"] - metrics["rmse"]) / baseline["rmse"] * 100.0
                    ),
                }
            )
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    for row in sorted(rows, key=lambda item: item["rmse"])[:10]:
        print("BEST", json.dumps(row, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
