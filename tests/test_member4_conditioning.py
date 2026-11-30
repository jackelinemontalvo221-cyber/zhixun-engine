from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from member4 import conditioning
from member4.trainer import CandidateTrainer, _validation_metrics
from member4.validation import late_life_bundle
from tests.test_member4_trainer import budget, load_case, make_decision
from zhixun_harness.official import OfficialPredictor, import_baselines
from zhixun_harness.hashing import file_sha256


def test_bearing_transform_preserves_v1_and_handles_constant_signed_channels():
    x = np.tile(np.linspace(-4, 4, 11)[:, None], (1, 34))
    x[:, 0] = 0
    model = SimpleNamespace(mean=np.arange(34.), scale=np.full(34, 2.),
                            meta={"bearing_normalizer": {
                                "version": "bearing-asinh-v1", "center": [1.] * 34, "scale": [2.] * 34}})
    np.testing.assert_allclose(conditioning.model_inputs(model, x),
                               model.mean + model.scale * np.arcsinh((x - 1.) / 2.))
    model.meta["bearing_normalizer"] = conditioning.fit_bearing_normalizer(x)
    transformed = conditioning.model_inputs(model, x)
    assert np.isfinite(transformed).all()
    assert np.all(np.diff(transformed[:, 1]) > 0)
    np.testing.assert_array_equal(transformed[:, 0], np.zeros(len(x)))
    np.testing.assert_allclose(conditioning.model_inputs(model, x[-1:]), transformed[-1:])


def test_first_bearing_search_reproduces_v1_validation(tmp_path):
    _, bundle, active, ctx, _ = load_case("B", "cpu-b-rul-20261110-v1")
    ctx.round_index = 1
    trainer = CandidateTrainer()
    trainer.bind_round(ctx)
    candidate = trainer.train_candidate(
        bundle, make_decision(action="adaptive_update", max_candidates=1, max_epochs=5),
        active, budget(),
    )
    checkpoint = tmp_path / "checkpoint.npz"
    checkpoint.write_bytes(candidate.checkpoint_bytes)
    model = import_baselines().model.Model.load(checkpoint)
    assert model.meta["bearing_normalizer"]["version"] == "bearing-asinh-v1"
    metrics = _validation_metrics(model, ctx.eval_bundle)
    assert metrics["rmse"] == pytest.approx(553.088326, abs=1e-5)
    assert metrics["mae"] == pytest.approx(451.145970, abs=1e-5)


def test_gas_augmentation_preserves_labels_and_sensor_blocks():
    from member4.trainer import _augment

    # All eight channels coincide within a sensor, so the common drift
    # must preserve their equality, while different sensors can diverge.
    x = np.broadcast_to(np.arange(12.)[:, None], (12, 128)).copy()
    y = np.arange(12) % 6
    augmented, targets = _augment(x, y, "sensor_gain")
    np.testing.assert_array_equal(augmented[:12], x)
    np.testing.assert_array_equal(targets, np.tile(y, 2))
    blocks = augmented[12:].reshape(12, 16, 8)
    assert np.all(blocks == blocks[:, :, :1])
    assert np.any(blocks[:, 0, 0] != blocks[:, 1, 0])
    np.testing.assert_array_equal(_augment(x[:, :8], y, "sensor_gain")[0], x[:, :8])


def test_long_life_weights_require_underprediction_and_both_life_signals():
    model = SimpleNamespace(predict=lambda inputs: inputs[:, 0])
    x = np.array([[140.], [190.], [200.], [170.]])
    y = np.array([300., 100., 360., 330.])
    initial = np.where(y <= 200., 1., .35)
    updated, residual = conditioning.long_life_training_weights(model, x, y, initial)
    assert residual > 0
    assert updated[0] == initial[0]
    assert initial[1] < updated[1] <= initial[1] + .25
    assert initial[2] < updated[3] < updated[2] <= .60
    unchanged, residual = conditioning.long_life_training_weights(model, x + 500., y, initial)
    assert residual < 0
    assert unchanged[1] == initial[1] + .25
    np.testing.assert_array_equal(unchanged[[0, 2, 3]], initial[[0, 2, 3]])


@pytest.mark.parametrize("action", ["adaptive_update", "finetune"])
def test_continuation_uses_the_bearing_parents_input_space(action, tmp_path, monkeypatch):
    model, bundle, active, ctx, _ = load_case("B", "cpu-b-rul-20261110-v1")
    model.meta["bearing_normalizer"] = conditioning.fit_bearing_normalizer(bundle.features)
    ctx.checkpoint_path = tmp_path / "checkpoint.npz"
    model.save(ctx.checkpoint_path)
    ctx.active = replace(active, checkpoint_sha256=file_sha256(ctx.checkpoint_path))
    ctx.round_index = 2
    trainer = CandidateTrainer()
    trainer.bind_round(ctx)
    # Simulate a continuation plan that inherits the parent's fitted transform.
    if action == "adaptive_update":
        monkeypatch.setattr("member4.trainer.candidate_plans", lambda *a, **kw: [
            {"name": "full-short", "action": "retrain_full", "max_epochs": 1}
        ])
    expected = conditioning.model_inputs(model, bundle.features)
    assert not np.allclose(expected, bundle.features)
    observed = []
    original_fit = type(model).fit
    def capture(self, features, *args, **kwargs):
        observed.append(features)
        return original_fit(self, features, *args, **kwargs)
    monkeypatch.setattr(type(model), "fit", capture)
    trainer.train_candidate(bundle, make_decision(action=action, max_candidates=1, max_epochs=1)
                            if action == "adaptive_update" else make_decision(action=action),
                            ctx.active, budget())
    assert len(observed) == 1
    np.testing.assert_allclose(observed[0], expected)


def test_condition_normalization_preserves_parent_state():
    model, bundle, active, context, _ = load_case(
        "C", "cpu-c-guide-20261110-v1"
    )
    candidate_model = deepcopy(model)
    candidate_model.meta["condition_normalizer"] = (
        conditioning.fit_condition_normalizer(bundle.features)
    )
    parent_mean = np.asarray(model.mean).copy()
    parent_scale = np.asarray(model.scale).copy()
    transformed = conditioning.model_inputs(candidate_model, bundle.features[:32])

    assert transformed.shape == (32, 24)
    assert np.all(np.isfinite(transformed))
    assert np.array_equal(candidate_model.mean, parent_mean)
    assert np.array_equal(candidate_model.scale, parent_scale)


def test_condition_normalization_clips_sensor_outliers_only():
    model, bundle, _active, _context, _ = load_case(
        "C", "cpu-c-guide-20261110-v1"
    )
    candidate_model = deepcopy(model)
    candidate_model.meta["condition_normalizer"] = (
        conditioning.fit_condition_normalizer(
            bundle.features,
            sensor_clip=0.5,
        )
    )
    mapped = conditioning.model_inputs(
        candidate_model,
        bundle.features[:128],
    )
    transformed = (
        mapped - candidate_model.mean
    ) / candidate_model.scale

    assert np.max(np.abs(transformed[:, :21])) <= 0.5 + 1e-12
    assert np.max(np.abs(transformed[:, 21:])) > 0.5


def test_gas_sensor_block_normalization_preserves_parent_state():
    model, bundle, _active, _context, _ = load_case(
        "A", "cpu-a-guide-20261110-v1"
    )
    candidate_model = deepcopy(model)
    candidate_model.meta["gas_sensor_normalizer"] = (
        conditioning.fit_gas_sensor_normalizer(bundle.features)
    )
    parent_mean = np.asarray(model.mean).copy()
    parent_scale = np.asarray(model.scale).copy()
    mapped = conditioning.model_inputs(
        candidate_model,
        bundle.features[:32],
    )
    transformed = (
        mapped - candidate_model.mean
    ) / candidate_model.scale
    block_norms = np.linalg.norm(
        transformed.reshape(len(transformed), 16, 8),
        axis=2,
    )

    assert np.allclose(block_norms, 1.0, atol=1e-8)
    assert np.array_equal(candidate_model.mean, parent_mean)
    assert np.array_equal(candidate_model.scale, parent_scale)


def test_a_first_round_candidate_uses_parent_input_scaler():
    model, bundle, active, context, _ = load_case(
        "A", "cpu-a-guide-20261110-v1"
    )
    trainer = CandidateTrainer()
    trainer.bind_round(context)
    candidate = trainer.train_candidate(
        bundle,
        make_decision(
            action="adaptive_update",
            seed=model.meta["seed"],
            max_candidates=1,
            max_epochs=20,
        ),
        active,
        budget(),
    )

    assert candidate.config["selected_plan"]["name"] == "full-selected"
    with TemporaryDirectory() as directory:
        path = Path(directory) / "candidate.npz"
        path.write_bytes(candidate.checkpoint_bytes)
        continued = import_baselines().model.Model.load(path)
    assert "gas_sensor_normalizer" not in continued.meta
    np.testing.assert_array_equal(continued.mean, model.mean)
    np.testing.assert_array_equal(continued.scale, model.scale)


def test_c_first_round_condition_candidate_improves_late_life_validation():
    model, bundle, active, context, _ = load_case(
        "C", "cpu-c-guide-20261110-v1"
    )
    trainer = CandidateTrainer()
    trainer.bind_round(context)
    candidate = trainer.train_candidate(
        bundle,
        make_decision(
            action="adaptive_update",
            seed=model.meta["seed"],
            max_candidates=1,
            max_epochs=8,
        ),
        active,
        budget(),
    )

    assert candidate is not None
    assert (
        candidate.config["selected_plan"]["name"]
        == "condition-full-lifecycle"
    )
    assert candidate.config["selected_plan"]["max_epochs"] == 8
    with TemporaryDirectory() as directory:
        path = Path(directory) / "candidate.npz"
        path.write_bytes(candidate.checkpoint_bytes)
        continued = import_baselines().model.Model.load(path)
    validation = late_life_bundle(context.eval_bundle)
    metrics = _validation_metrics(continued, validation)
    full_metrics = _validation_metrics(continued, context.eval_bundle)
    baseline = 39.91669506952041
    full_baseline = 52.86857256611151

    assert "condition_normalizer" in continued.meta
    assert continued.meta["condition_normalizer"]["sensor_clip"] == 2.5
    assert metrics["rmse"] <= baseline * 0.80
    assert full_metrics["rmse"] <= full_baseline


def test_condition_checkpoint_predicts_through_official_predictor(monkeypatch):
    model, bundle, active, context, _ = load_case(
        "C", "cpu-c-guide-20261110-v1"
    )
    trainer = CandidateTrainer()
    trainer.bind_round(context)
    candidate = trainer.train_candidate(
        bundle,
        make_decision(
            action="adaptive_update",
            seed=model.meta["seed"],
            max_candidates=1,
            max_epochs=1,
        ),
        active,
        budget(),
    )

    with TemporaryDirectory() as directory:
        root = Path(directory)
        checkpoint = root / "checkpoint.npz"
        checkpoint.write_bytes(candidate.checkpoint_bytes)
        monkeypatch.setenv("CONTEST_ARTIFACT_PATH", str(checkpoint))
        continued = import_baselines().model.Model.load(checkpoint)
        raw = np.asarray([bundle.features[0]], dtype=np.float64)
        expected = float(conditioning.predict(continued, raw)[0])
        sample = SimpleNamespace(
            task="regression",
            inputs={
                "settings": raw[0, 21:].tolist(),
                "sensors": raw[0, :21].tolist(),
            },
        )
        actual = OfficialPredictor().predict(sample, root)

    assert actual["value"] == expected


def test_gas_block_checkpoint_predicts_through_official_predictor(monkeypatch):
    model, bundle, _active, _context, _ = load_case(
        "A", "cpu-a-guide-20261110-v1"
    )
    candidate = deepcopy(model)
    candidate.meta["gas_sensor_normalizer"] = (
        conditioning.fit_gas_sensor_normalizer(bundle.features)
    )

    with TemporaryDirectory() as directory:
        root = Path(directory)
        checkpoint = root / "checkpoint.npz"
        candidate.save(checkpoint)
        monkeypatch.setenv("CONTEST_ARTIFACT_PATH", str(checkpoint))
        loaded = import_baselines().model.Model.load(checkpoint)
        raw = np.asarray([bundle.features[0]], dtype=np.float64)
        expected = conditioning.predict(loaded, raw)[0]
        sample = SimpleNamespace(
            task="classification",
            inputs={"features": raw[0].tolist()},
        )
        actual = OfficialPredictor().predict(sample, root)
        from zhixun_harness.errors import EvaluationError
        wrong_field = SimpleNamespace(task="classification", inputs={"other": raw[0].tolist()})
        with pytest.raises(EvaluationError, match="schema"):
            OfficialPredictor().predict(wrong_field, root)

    assert [item["label"] for item in actual] == list(loaded.meta["classes"])
    assert np.allclose(
        [item["score"] for item in actual],
        expected,
        atol=1e-12,
    )


def test_prediction_vectors_keep_checkpoint_order_and_validate_each_row():
    from zhixun_harness.errors import EvaluationError
    from zhixun_harness.official import _prediction_values

    package = import_baselines()
    first = {"settings": [1.], "sensors": [2., 3.]}
    paths, expected = package.data.flatten(first)
    model = SimpleNamespace(meta={"paths": paths})
    assert _prediction_values(package, model, first) == expected
    assert _prediction_values(package, model, {"sensors": [4., 5.], "settings": [6.]}) == [4., 5., 6.]
    for invalid in ({"settings": [1., 2.], "sensors": [3.]},
                    {"settings": [1.], "unexpected": [2., 3.]},
                    {"settings": [1.], "sensors": [True, 3.]},
                    {"settings": [1.], "sensors": [float("inf"), 3.]}):
        with pytest.raises((ValueError, EvaluationError)):
            _prediction_values(package, model, invalid)

    nested = {"features": [{"a": 1.}]}
    paths, expected = package.data.flatten(nested)
    model = SimpleNamespace(meta={"paths": paths})
    assert _prediction_values(package, model, nested) == expected
    with pytest.raises(EvaluationError, match="schema"):
        _prediction_values(package, model, {"features": [1.]})
