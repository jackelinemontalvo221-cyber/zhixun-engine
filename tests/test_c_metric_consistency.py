"""C diagnosis must never mix full-life and late-life RMSE."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from member2 import signals
from member2.drift import DriftDiagnoser
from member4 import conditioning
from member4.trainer import _validation_metrics
from member4.validation import late_life_bundle
from member5.metrics import evaluate_checkpoint_details
from tests.test_member4_trainer import PACKAGES, load_case
from zhixun_harness.budget import BudgetState


def test_c_horizon_rmse_is_computed_on_the_matching_validation_rows():
    model, _, _, context, checkpoint = load_case(*PACKAGES[2])
    bundle = context.eval_bundle
    metrics, _ = evaluate_checkpoint_details(checkpoint, bundle)
    errors = conditioning.predict(model, bundle.features).reshape(-1) - bundle.targets
    for name, mask in (("rmse_rul_201_300", (bundle.targets > 200) & (bundle.targets <= 300)),
                       ("rmse_rul_gt_300", bundle.targets > 300)):
        assert metrics[name] == pytest.approx(np.sqrt(np.mean(errors[mask] ** 2)))
    late, _ = evaluate_checkpoint_details(checkpoint, late_life_bundle(bundle))
    assert "rmse_rul_201_300" not in late and "rmse_rul_gt_300" not in late


def test_c_diagnosis_uses_late_life_for_current_and_reference():
    model, bundle, _active, context, _checkpoint = load_case(*PACKAGES[2])
    late = late_life_bundle(context.eval_bundle)
    late_rmse = _validation_metrics(model, late)["rmse"]
    full_rmse = _validation_metrics(model, context.eval_bundle)["rmse"]
    assert full_rmse != late_rmse

    context.reference = {"at_activation": {"rmse": late_rmse}}
    context.new_rows = SimpleNamespace(
        new_mask=np.zeros(bundle.sample_count, dtype=bool)
    )
    context.round_index = 10
    context.round_log = []
    context.supported_actions = ("no_update", "adaptive_update")
    context.training_policy = {
        "idle_update_interval": 2,
        "search_failure_limit": 2,
        "search_failure_cooldown_rounds": 3,
    }

    diagnoser = DriftDiagnoser()
    diagnoser.bind_round(context)
    # Deliberately supply the old full-life value in current_eval.  The
    # diagnoser must replace it with the same late-life view as the reference.
    diagnosis = diagnoser.diagnose(
        bundle,
        {"rmse": full_rmse, "mae": 999.0},
        BudgetState.from_config({"cpu_seconds": 3600, "tokens": 120000}),
    )
    notes = json.loads(diagnosis.notes)

    assert notes["validation_view"] == "late-life-rul-le-200"
    assert notes["current"] == round(late_rmse, 4)
    assert notes["reference"] == round(late_rmse, 4)
    assert notes["perf_drop"] == 0.0
    assert notes["severity"] == "none"
    assert notes["full_validation"] == {
        "metric": "rmse",
        "current": round(full_rmse, 4),
        "purpose": "non_regression_audit_only",
    }
    assert diagnosis.current_metrics["rmse"] == late_rmse
    assert diagnosis.current_metrics["member2_rmse"] == late_rmse
    assert diagnosis.current_metrics["full_rmse"] == full_rmse
    assert diagnosis.recommendation == "no_update"
    assert notes["update_hint"]["action"] == "no_update"
    assert notes["training_gate"]["allowed"] is False


def test_c_first_round_reference_uses_late_life_training_rows():
    model, bundle, _active, context, _checkpoint = load_case(*PACKAGES[2])
    context.reference = {}
    predictions = conditioning.predict(model, bundle.features)
    full_rmse = signals.rmse(bundle.targets, predictions)
    late = np.asarray(bundle.targets, dtype=float) <= 200
    late_targets = np.asarray(bundle.targets)[late]
    late_predictions = predictions[late]
    if len(late_targets) > 50_000:
        selected = np.random.default_rng(1).choice(
            len(late_targets), 50_000, replace=False
        )
        late_targets = late_targets[selected]
        late_predictions = late_predictions[selected]
    expected = signals.rmse(late_targets, late_predictions)
    assert expected != full_rmse

    diagnoser = DriftDiagnoser()
    diagnoser.bind_round(context)
    score, source = diagnoser._reference_score(
        "rmse",
        "regression",
        model,
        bundle.features,
        bundle.targets,
        None,
    )

    assert source == "in_sample_training_rows"
    assert score == pytest.approx(expected)
    assert score == pytest.approx(41.495975, abs=1e-5)
