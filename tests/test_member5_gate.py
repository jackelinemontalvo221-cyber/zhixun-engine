from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import uuid

import pytest

from member5.evaluator import EvaluationGate, compare_metrics
from tests.helpers import bundle
from zhixun_harness.components import build_pipeline
from zhixun_harness.config import load_config
from zhixun_harness.contracts import ActiveModel, CandidateModel, now_utc
from zhixun_harness.hashing import sha256_bytes


def active_model(task_id: str, payload: bytes) -> ActiveModel:
    return ActiveModel(
        task_id=task_id,
        checkpoint_uri="previous/checkpoint.npz",
        checkpoint_sha256=sha256_bytes(payload),
        stage_id="parent-1",
        activated_at=now_utc(),
        reason="initial",
    )


def candidate_model(stage_bundle, active, payload: bytes) -> CandidateModel:
    return CandidateModel(
        candidate_id=f"candidate-{uuid.uuid4().hex}",
        task_id=stage_bundle.task_id,
        stage_id=stage_bundle.stage_id,
        attempt_id="attempt-1",
        checkpoint_uri="candidate/checkpoint.npz",
        checkpoint_sha256=sha256_bytes(payload),
        parent_checkpoint_sha256=active.checkpoint_sha256,
        training_metrics={"loss": 0.1},
        config={"epochs": 1, "seed": 42},
        seed=42,
        checkpoint_bytes=payload,
    )


def gate_dict(**overrides):
    value = {
        "metric_name": "macro_f1",
        "direction": "maximize",
        "min_delta": 0.001,
        "max_regression": 0.02,
        "min_samples": 1,
    }
    value.update(overrides)
    return value


def test_compare_metrics_promotes_improved_candidate():
    decision, delta, reasons = compare_metrics(
        {"macro_f1": 0.70, "accuracy": 0.86},
        {"macro_f1": 0.72, "accuracy": 0.87},
        metric_name="macro_f1",
        direction="maximize",
        min_delta=0.01,
        max_regression=0.02,
    )
    assert decision == "promote"
    assert delta == pytest.approx(0.02)
    assert any("passed" in item for item in reasons)


def test_compare_metrics_rejects_secondary_regression():
    decision, delta, reasons = compare_metrics(
        {"macro_f1": 0.70, "accuracy": 0.90},
        {"macro_f1": 0.75, "accuracy": 0.87},
        metric_name="macro_f1",
        direction="maximize",
        min_delta=0.001,
        max_regression=0.02,
    )
    assert decision == "rollback"
    assert delta == pytest.approx(0.05)
    assert any("accuracy" in item and "regressed" in item for item in reasons)


def test_compare_metrics_handles_lower_is_better():
    decision, delta, _ = compare_metrics(
        {"rmse": 12.0, "mae": 7.0},
        {"rmse": 11.0, "mae": 7.2},
        metric_name="rmse",
        direction="minimize",
        min_delta=0.5,
        max_regression=0.5,
    )
    assert decision == "promote"
    assert delta == pytest.approx(1.0)


def test_full_life_rmse_is_a_strict_non_regression_guard():
    promoted, _, _ = compare_metrics(
        {"rmse": 10.0, "full_rmse": 20.0},
        {"rmse": 9.0, "full_rmse": 19.5},
        metric_name="rmse",
        direction="minimize",
        min_delta=0.0,
        max_regression=0.02,
    )
    rejected, _, reasons = compare_metrics(
        {"rmse": 10.0, "full_rmse": 20.0},
        {"rmse": 9.0, "full_rmse": 20.5},
        metric_name="rmse",
        direction="minimize",
        min_delta=0.0,
        max_regression=0.02,
    )

    assert promoted == "promote"
    assert rejected == "rollback"
    assert any("strict auxiliary metric regressed" in reason for reason in reasons)


def test_c_gate_uses_late_life_primary_and_reports_full_life_separately(tmp_path):
    from tests.test_member4_trainer import PACKAGES, load_case

    _model, stage_bundle, _old_active, context, _checkpoint = load_case(*PACKAGES[2])
    candidate_payload = b"candidate-c"
    active = active_model(stage_bundle.task_id, b"active-c")
    candidate = candidate_model(stage_bundle, active, candidate_payload)

    def evaluator(path, received_bundle):
        is_candidate = Path(path).read_bytes() == candidate_payload
        late_life = "late-life" in received_bundle.stage_id
        if late_life:
            return {
                "rmse": 9.0 if is_candidate else 10.0,
                "mae": 4.0 if is_candidate else 4.5,
            }
        return {
            "rmse": 20.0 if is_candidate else 19.0,
            "mae": 10.0 if is_candidate else 9.0,
        }

    gate = EvaluationGate(checkpoint_evaluator=evaluator)
    gate.bind_round(SimpleNamespace(checkpoint_path=context.checkpoint_path))
    result = gate.evaluate_and_commit(
        stage_bundle,
        candidate,
        active,
        gate_dict(metric_name="rmse", direction="minimize", min_delta=0.0),
        eval_bundle=context.eval_bundle,
    )

    assert result.baseline_metrics["rmse"] == 10.0
    assert result.candidate_metrics["rmse"] == 9.0
    assert result.baseline_metrics["full_rmse"] == 19.0
    assert result.candidate_metrics["full_rmse"] == 20.0
    assert result.gate == "rollback"
    assert any("[late-life]" in reason for reason in result.reasons)
    assert any("[full-life]" in reason for reason in result.reasons)


def test_compare_metrics_does_not_promote_tie():
    decision, delta, _ = compare_metrics(
        {"macro_f1": 0.70},
        {"macro_f1": 0.70},
        metric_name="macro_f1",
        direction="maximize",
        min_delta=0.0,
    )
    # a tie is not worse: the parent stays as "keep", not a rejection
    assert decision == "keep"
    assert delta == pytest.approx(0.0)


def test_compare_metrics_rejects_a_worse_candidate():
    decision, delta, _ = compare_metrics(
        {"macro_f1": 0.70}, {"macro_f1": 0.69}, metric_name="macro_f1", direction="maximize")
    assert decision == "rollback" and delta < 0


def test_error_metric_tolerance_is_relative():
    # RUL scale: RMSE improves by 2 cycles, MAE worsens by 0.3 cycles (1.5% relative)
    decision, _, reasons = compare_metrics(
        {"rmse": 40.0, "mae": 20.0}, {"rmse": 38.0, "mae": 20.3},
        metric_name="rmse", direction="minimize", min_delta=0.001, max_regression=0.02)
    assert decision == "promote", reasons
    decision, _, reasons = compare_metrics(
        {"rmse": 40.0, "mae": 20.0}, {"rmse": 38.0, "mae": 21.0},
        metric_name="rmse", direction="minimize", min_delta=0.001, max_regression=0.02)
    assert decision == "rollback" and "relative" in reasons[-1]


def test_nasa_score_is_reported_but_does_not_veto():
    """Platform trials 0.2.4 and 0.2.6, C round 7: RMSE and MAE both improved and the
    candidate was rejected only because the outlier-dominated NASA score rose."""
    decision, _, reasons = compare_metrics(
        {"rmse": 40.0, "mae": 20.0, "nasa_score": 1.0e9},
        {"rmse": 38.0, "mae": 19.5, "nasa_score": 1.2e9},
        metric_name="rmse", direction="minimize", min_delta=0.001, max_regression=0.02)
    assert decision == "promote", reasons
    assert any("reported only: nasa_score" in item for item in reasons)
    # MAE still vetoes
    decision, _, reasons = compare_metrics(
        {"rmse": 40.0, "mae": 20.0, "nasa_score": 1.0e9},
        {"rmse": 38.0, "mae": 21.0, "nasa_score": 9.0e8},
        metric_name="rmse", direction="minimize", min_delta=0.001, max_regression=0.02)
    assert decision == "rollback"


def test_evaluation_gate_promotes_with_same_validation_bundle(tmp_path):
    stage_bundle = bundle()
    active_payload = b"active-checkpoint"
    candidate_payload = b"candidate-checkpoint"
    active = active_model(stage_bundle.task_id, active_payload)
    candidate = candidate_model(stage_bundle, active, candidate_payload)
    active_path = tmp_path / "active.npz"
    active_path.write_bytes(active_payload)

    def evaluator(path, received_bundle):
        assert received_bundle is stage_bundle
        if Path(path).read_bytes() == candidate_payload:
            return {"macro_f1": 0.74, "accuracy": 0.89}
        return {"macro_f1": 0.72, "accuracy": 0.88}

    gate = EvaluationGate(checkpoint_evaluator=evaluator)
    gate.bind_round(SimpleNamespace(checkpoint_path=active_path))
    result = gate.evaluate_and_commit(stage_bundle, candidate, active, gate_dict())
    assert result.gate == "promote"
    assert result.baseline_metrics["macro_f1"] == pytest.approx(0.72)
    assert result.candidate_metrics["macro_f1"] == pytest.approx(0.74)
    assert result.cost["tokens"] == 0


def test_evaluation_gate_returns_rollback_for_hash_mismatch(tmp_path):
    stage_bundle = bundle()
    active_payload = b"active-checkpoint"
    active = active_model(stage_bundle.task_id, active_payload)
    candidate = candidate_model(stage_bundle, active, b"declared-candidate")
    candidate = CandidateModel(
        candidate_id=candidate.candidate_id,
        task_id=candidate.task_id,
        stage_id=candidate.stage_id,
        attempt_id=candidate.attempt_id,
        checkpoint_uri=candidate.checkpoint_uri,
        checkpoint_sha256=candidate.checkpoint_sha256,
        parent_checkpoint_sha256=candidate.parent_checkpoint_sha256,
        training_metrics=candidate.training_metrics,
        config=candidate.config,
        seed=candidate.seed,
        checkpoint_bytes=b"different-bytes",
    )
    active_path = tmp_path / "active.npz"
    active_path.write_bytes(active_payload)
    gate = EvaluationGate(
        checkpoint_evaluator=lambda _path, _bundle: {"macro_f1": 0.72, "accuracy": 0.88}
    )
    gate.bind_round(SimpleNamespace(checkpoint_path=active_path))
    result = gate.evaluate_and_commit(stage_bundle, candidate, active, gate_dict())
    assert result.gate == "rollback"
    assert result.candidate_metrics == {}
    assert "hash" in result.reasons[0]


def test_evaluation_gate_turns_candidate_load_failure_into_rollback(tmp_path):
    stage_bundle = bundle()
    active_payload = b"active-checkpoint"
    candidate_payload = b"broken-candidate"
    active = active_model(stage_bundle.task_id, active_payload)
    candidate = candidate_model(stage_bundle, active, candidate_payload)
    active_path = tmp_path / "active.npz"
    active_path.write_bytes(active_payload)

    def evaluator(path, _bundle):
        if Path(path).read_bytes() == candidate_payload:
            raise ValueError("broken npz")
        return {"macro_f1": 0.72, "accuracy": 0.88}

    gate = EvaluationGate(checkpoint_evaluator=evaluator)
    gate.bind_round(SimpleNamespace(checkpoint_path=active_path))
    result = gate.evaluate_and_commit(stage_bundle, candidate, active, gate_dict())
    assert result.gate == "rollback"
    assert "candidate evaluation failed" in result.reasons[0]


def test_evaluation_gate_rejects_candidate_with_wrong_parent_hash(tmp_path):
    stage_bundle = bundle()
    active_payload = b"active-checkpoint"
    candidate_payload = b"candidate-checkpoint"
    active = active_model(stage_bundle.task_id, active_payload)
    candidate = replace(
        candidate_model(stage_bundle, active, candidate_payload),
        parent_checkpoint_sha256="sha256:" + "f" * 64,
    )
    active_path = tmp_path / "active.npz"
    active_path.write_bytes(active_payload)
    gate = EvaluationGate(
        checkpoint_evaluator=lambda _path, _bundle: {"macro_f1": 0.99}
    )
    gate.bind_round(SimpleNamespace(checkpoint_path=active_path))
    result = gate.evaluate_and_commit(stage_bundle, candidate, active, gate_dict())
    assert result.gate == "rollback"
    assert "parent checkpoint" in result.reasons[0]


def test_evaluation_gate_rejects_invalid_candidate_metric_format(tmp_path):
    stage_bundle = bundle()
    active_payload = b"active-checkpoint"
    candidate_payload = b"candidate-checkpoint"
    active = active_model(stage_bundle.task_id, active_payload)
    candidate = candidate_model(stage_bundle, active, candidate_payload)
    active_path = tmp_path / "active.npz"
    active_path.write_bytes(active_payload)

    def evaluator(path, _bundle):
        if Path(path).read_bytes() == candidate_payload:
            return ["not", "a", "metric", "map"]
        return {"macro_f1": 0.72, "accuracy": 0.88}

    gate = EvaluationGate(checkpoint_evaluator=evaluator)
    gate.bind_round(SimpleNamespace(checkpoint_path=active_path))
    result = gate.evaluate_and_commit(stage_bundle, candidate, active, gate_dict())
    assert result.gate == "rollback"
    assert "metrics must be an object" in result.reasons[0]


def test_detailed_metrics_are_written_without_changing_gate(tmp_path, monkeypatch):
    stage_bundle = bundle()
    active_payload = b"active-checkpoint"
    candidate_payload = b"candidate-checkpoint"
    active = active_model(stage_bundle.task_id, active_payload)
    candidate = candidate_model(stage_bundle, active, candidate_payload)
    active_path = tmp_path / "active.npz"
    active_path.write_bytes(active_payload)
    monkeypatch.setenv("CONTEST_WORK", str(tmp_path / "work"))

    class DetailedEvaluator:
        score = 0.72

        def __call__(self, path, _bundle):
            return {"macro_f1": self.score}

    detailed = DetailedEvaluator()

    def detail_evaluator(path, received_bundle, **kwargs):
        is_candidate = Path(path).read_bytes() == candidate_payload
        score = 0.75 if is_candidate else 0.72
        return (
            {"macro_f1": score},
            {
                "task_type": "classification",
                "stage_id": received_bundle.stage_id,
                "metrics": {"macro_f1": score},
                "per_class": [],
                "confusion_matrix": {"classes": ["x", "y"], "values": [[1, 0], [0, 1]]},
            },
        )

    gate = EvaluationGate(checkpoint_evaluator=detailed)
    gate._detailed_checkpoint_evaluator = detail_evaluator
    gate.bind_round(SimpleNamespace(checkpoint_path=active_path))
    result = gate.evaluate_and_commit(
        stage_bundle,
        candidate,
        active,
        gate_dict(detailed_metrics={"enabled": True}),
    )
    assert result.gate == "promote"
    reports = list((tmp_path / "work" / "records" / "member5-metrics").glob("*.json"))
    assert len(reports) == 1
    assert detailed.score == 0.72


def test_group_and_fold_audits_reuse_models_with_identical_results(tmp_path, monkeypatch):
    import numpy as np
    from member5.evaluator import evaluate_checkpoint
    from tests.test_member4_trainer import PACKAGES, load_case

    model, train, active, ctx, _ = load_case(*PACKAGES[2])
    val = ctx.eval_bundle
    indices = np.flatnonzero(val.targets <= 200)[:6]
    val = replace(val, features=val.features[indices], targets=val.targets[indices],
                  sample_count=6, ids=tuple(val.ids[i] for i in indices),
                  group_ids=("c", "b", "a", "a", "c", "b"))
    model.params["b2"] += .02
    path = tmp_path / "alternate.npz"
    model.save(path)
    candidate = candidate_model(train, active, path.read_bytes())
    settings = gate_dict(metric_name="rmse", direction="minimize",
                         robustness_audit={"enabled": True}, group_audit={"enabled": True})
    calls = []
    original_load = type(model).load

    def counted(path):
        calls.append(path)
        return original_load(path)

    monkeypatch.setattr(type(model), "load", staticmethod(counted))
    reports = []
    counts = []
    for evaluator in (lambda path, data: evaluate_checkpoint(path, data), None):
        gate = EvaluationGate(checkpoint_evaluator=evaluator)
        gate.bind_round(ctx)
        evidence = {}
        gate._write_group_audit = lambda _, result: evidence.update(groups=result)
        gate._write_robustness_audit = lambda _, result: evidence.update(folds=result)
        calls.clear()
        result = gate.evaluate_and_commit(train, candidate, active, settings, eval_bundle=val)
        assert len(evidence["folds"]["folds"]) == 2 and len(evidence["groups"]["groups"]) == 3
        reports.append((result.gate, result.reasons, result.candidate_metrics, evidence))
        counts.append(len(calls))
    assert reports[0] == reports[1]
    assert counts == [14, 6]  # Four main evaluations, then two loads for the shared audits.


def test_member5_config_registers_gate():
    config = load_config("configs/harness.member5.json")
    assert config.pipeline["evaluate_and_commit"] == "member5.evaluator:EvaluationGate"
    assert config.gate["min_delta"] == pytest.approx(0.001)
    pipeline = build_pipeline(config, object())
    assert isinstance(pipeline.parts["evaluate_and_commit"], EvaluationGate)
