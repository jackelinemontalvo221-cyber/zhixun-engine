from __future__ import annotations

import json
import math
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from member4.trainer import CandidateTrainer, _assert_parent_architecture, _long_horizon_units, _short_lifecycle_refresh
from member4.policy import candidate_plans
from zhixun_harness.budget import BudgetState
from zhixun_harness.codec import bind_stage, normalize_stage
from zhixun_harness.contracts import ActiveModel, Decision, now_utc
from zhixun_harness.errors import BudgetExceeded, TrainingError
from zhixun_harness.hashing import sha256_bytes
from zhixun_harness.official import import_baselines
from zhixun_harness.round_state import RoundState
from zhixun_harness.sources import WorkspaceV2Source


PACKAGES = [
    ("A", "cpu-a-guide-20261110-v1"),
    ("B", "cpu-b-rul-20261110-v1"),
    ("C", "cpu-c-guide-20261110-v1"),
]


@pytest.mark.parametrize("reference,current,val_max,groups,setting,expected", [
    (40., 36., 300., ("a", "a", "b", "b"), 0., True),
    (40., 39., 300., ("a", "a", "b", "b"), 0., False),
    (None, 30., 250., ("a", "a", "b", "b"), 0., False),
    (40., 30., 301., ("a", "a", "b", "b"), 0., False),
    (40., 30., 200., ("a", "a", "b", "b"), 0., False),
    (40., 30., 250., ("a", "a", "b", "c"), 0., False),
    (40., 30., 250., ("a", "a", "b", "b"), 1., False),
])
def test_short_refresh_requires_comparable_late_life_gain_and_missing_tail(
        reference, current, val_max, groups, setting, expected):
    features = np.zeros((4, 24))
    features[-1, -1] = setting
    bundle = SimpleNamespace(features=features, feature_count=24, group_ids=groups,
                             targets=np.array([301, 302, 301, 302]))
    validation = SimpleNamespace(targets=np.array([100, val_max]))
    history = {"at_activation": {"rmse": reference}} if reference is not None else {}
    assert _short_lifecycle_refresh(bundle, validation, history, current) is expected


def make_decision(*, action="finetune", seed=42, **params) -> Decision:
    training_params = {"epochs": 1, "seed": seed, **params}
    if action == "adaptive_update":
        training_params = {
            "max_candidates": params.get("max_candidates", 2),
            "max_epochs": params.get("max_epochs", 5),
            "seed": seed,
        }
    if action == "rollback":
        training_params = {"target_artifact_id": "old-model"}
    elif action == "no_update":
        training_params = {}
    return Decision(
        decision_id=f"dec-test-{action}",
        task_id="test-task",
        stage_id="round-0001",
        attempt_id="attempt-1",
        based_on="diag-test",
        action=action,
        params=training_params,
        rationale="member4 test decision",
        estimated_cost={"cpu_seconds": 1.0, "tokens": 0, "label_quota": 0},
    )


def load_case(key: str, folder: str, state_root=None):
    package_root = Path(folder)
    checkpoint_path = package_root / "checkpoint.npz"
    package = import_baselines()
    model = package.model.Model.load(checkpoint_path)

    def rows(name):
        return [
            json.loads(line)
            for line in (package_root / f"public/{name}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]

    training_rows = rows("train")
    validation_rows = rows("validation")
    rnd = SimpleNamespace(
        dataset_key=key,
        round_index=1,
        task={
            "task_type": model.meta["task"],
            "classes": model.meta["classes"],
            "feature_count": len(model.meta["paths"]),
        },
        data=SimpleNamespace(
            training_rows=lambda: iter(training_rows),
            validation_rows=lambda: iter(validation_rows),
        ),
    )
    source = WorkspaceV2Source(rnd)
    descriptor = source.next()
    bundle = bind_stage(
        normalize_stage(source.read(descriptor), source.profile),
        descriptor.stage_id,
    )
    validation = bind_stage(
        normalize_stage(source.read_validation(), source.profile),
        descriptor.stage_id + "-validation",
    )

    checkpoint_sha = sha256_bytes(checkpoint_path.read_bytes())
    active = ActiveModel(
        task_id=key,
        checkpoint_uri="previous/checkpoint.npz",
        checkpoint_sha256=checkpoint_sha,
        stage_id="parent-1",
        activated_at=now_utc(),
        reason="initial",
    )
    context = SimpleNamespace(
        dataset_key=key,
        checkpoint_path=checkpoint_path,
        active=active,
        eval_bundle=validation,
        gate={
            "metric_name": "macro_f1" if model.meta["task"] == "classification" else "rmse",
            "direction": "maximize" if model.meta["task"] == "classification" else "minimize",
        },
        new_rows=SimpleNamespace(
            new_mask=np.ones(bundle.sample_count, dtype=bool),
        ),
    )
    if state_root is not None:
        state = RoundState(state_root)
        context.member_dir = state.member_dir
    return model, bundle, active, context, checkpoint_path


def make_trainer(context) -> CandidateTrainer:
    trainer = CandidateTrainer()
    trainer.bind_round(context)
    return trainer


def budget() -> BudgetState:
    return BudgetState.from_config(
        {
            "cpu_seconds": 3600,
            "tokens": 0,
            "label_quota": 0,
            "max_stages": 60,
            "max_candidates_per_stage": 2,
        }
    )


def test_no_update_returns_none():
    trainer = CandidateTrainer()
    trainer.bind_round(SimpleNamespace())
    assert trainer.train_candidate(None, make_decision(action="no_update"), None, budget()) is None


def test_unsupported_action_is_rejected():
    trainer = CandidateTrainer()
    trainer.bind_round(SimpleNamespace())
    with pytest.raises(TrainingError):
        trainer.train_candidate(
            None,
            make_decision(action="rollback"),
            None,
            budget(),
        )


@pytest.mark.parametrize("key,folder", PACKAGES)
def test_real_candidate_continues_parent_checkpoint(key, folder):
    model, bundle, active, context, parent_path = load_case(key, folder)
    trainer = make_trainer(context)
    before_parent_bytes = parent_path.read_bytes()
    before_steps = model.meta["steps"]

    candidate = trainer.train_candidate(
        bundle,
        make_decision(seed=model.meta["seed"]),
        active,
        budget(),
    )

    assert candidate is not None
    assert candidate.task_id == bundle.task_id
    assert candidate.stage_id == bundle.stage_id
    assert candidate.parent_checkpoint_sha256 == active.checkpoint_sha256
    assert candidate.checkpoint_bytes is not None
    assert sha256_bytes(candidate.checkpoint_bytes) == candidate.checkpoint_sha256
    assert parent_path.read_bytes() == before_parent_bytes

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.npz"
        path.write_bytes(candidate.checkpoint_bytes)
        continued = import_baselines().model.Model.load(path)

    assert continued.meta["steps"] > before_steps
    assert continued.meta["epochs"] == model.meta["epochs"] + 1
    assert continued.meta["seed"] == model.meta["seed"]
    assert continued.meta["hidden"] == model.meta["hidden"]
    assert continued.meta["paths"] == model.meta["paths"]
    assert continued.meta["classes"] == model.meta["classes"]
    assert continued.meta["parameter_count"] == model.meta["parameter_count"]


def test_recent_action_uses_only_tail_rows():
    model, bundle, active, context, _ = load_case(*PACKAGES[0])
    trainer = make_trainer(context)
    original_steps = model.meta["steps"]
    candidate = trainer.train_candidate(
        bundle,
        make_decision(
            action="retrain_recent",
            seed=model.meta["seed"],
            window_ratio=0.2,
        ),
        active,
        budget(),
    )
    assert candidate is not None

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.npz"
        path.write_bytes(candidate.checkpoint_bytes)
        continued = import_baselines().model.Model.load(path)

    selected_rows = max(1, int(bundle.sample_count * 0.2))
    expected_batches = math.ceil(selected_rows / model.meta["batch_size"])
    assert continued.meta["steps"] - original_steps == expected_batches


@pytest.mark.parametrize("key,folder", PACKAGES)
def test_adaptive_update_selects_best_epoch_across_task_portfolio(key, folder):
    model, bundle, active, context, parent_path = load_case(key, folder)
    trainer = make_trainer(context)
    before_parent_bytes = parent_path.read_bytes()

    candidate = trainer.train_candidate(
        bundle,
        make_decision(
            action="adaptive_update",
            seed=model.meta["seed"],
            max_candidates=3,
            max_epochs=5,
        ),
        active,
        budget(),
    )

    assert candidate is not None
    assert candidate.config["action"] == "adaptive_update"
    assert candidate.config["selected_plan"]["name"]
    assert len(candidate.config["trials"]) >= 1
    assert candidate.parent_checkpoint_sha256 == active.checkpoint_sha256
    assert parent_path.read_bytes() == before_parent_bytes


def test_b_adaptive_search_continues_parent_task():
    model, bundle, active, context, _ = load_case(*PACKAGES[1])
    candidate = make_trainer(context).train_candidate(
        bundle,
        make_decision(
            action="adaptive_update",
            seed=model.meta["seed"],
            max_candidates=3,
            max_epochs=5,
        ),
        active,
        budget(),
    )
    assert candidate is not None
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.npz"
        path.write_bytes(candidate.checkpoint_bytes)
        continued = import_baselines().model.Model.load(path)
    assert continued.meta["task"] == model.meta["task"]
    assert continued.meta["paths"] == model.meta["paths"]
    assert continued.meta["classes"] == model.meta["classes"]
    assert continued.meta["steps"] > model.meta["steps"]
    assert continued.meta["epochs"] > model.meta["epochs"]
    migration = continued.meta.get("migration")
    if migration:
        assert migration["kind"] == "hidden_unit_prune"
        assert migration["parent_hidden"] == model.meta["hidden"]
        assert continued.meta["hidden"] == migration["keep"]
    else:
        assert continued.meta["hidden"] == model.meta["hidden"]
        assert continued.meta["parameter_count"] == model.meta["parameter_count"]
    assert continued.meta["parameter_count"] == sum(
        value.size for value in continued.params.values()
    )


def test_candidate_plans_only_allow_recorded_pruning():
    for key in ("A", "B", "C"):
        plans = candidate_plans(
            key,
            max_candidates=3,
            max_epochs=5,
            replay_available=True,
        )
        assert plans
        for plan in plans:
            transform = plan.get("transform") or {}
            assert transform.get("kind") in (None, "prune_hidden")
            assert "hidden" not in plan and "paths" not in plan and "classes" not in plan


def test_architecture_change_is_rejected():
    parent = {
        "format": "contest.cpu-mlp.v1",
        "device": "cpu",
        "task": "regression",
        "paths": ["a"],
        "classes": [],
        "hidden": 24,
        "parameter_count": 100,
    }
    candidate = dict(parent, hidden=8, parameter_count=50)
    with pytest.raises(TrainingError, match="architecture"):
        _assert_parent_architecture(parent, candidate)


def test_recorded_pruning_migration_is_allowed():
    parent = {
        "format": "contest.cpu-mlp.v1",
        "device": "cpu",
        "task": "regression",
        "paths": ["a"],
        "classes": [],
        "hidden": 24,
        "parameter_count": 100,
    }
    candidate = dict(
        parent,
        hidden=8,
        parameter_count=50,
        migration={"kind": "hidden_unit_prune", "parent_hidden": 24},
    )
    _assert_parent_architecture(parent, candidate)


def test_task_identity_cannot_change_even_with_migration():
    parent = {
        "format": "contest.cpu-mlp.v1",
        "device": "cpu",
        "task": "regression",
        "paths": ["a"],
        "classes": [],
        "hidden": 24,
        "parameter_count": 100,
    }
    candidate = dict(
        parent,
        paths=["b"],
        hidden=8,
        parameter_count=50,
        migration={"kind": "hidden_unit_prune", "parent_hidden": 24},
    )
    with pytest.raises(TrainingError, match="paths"):
        _assert_parent_architecture(parent, candidate)


def test_replay_buffer_persists_and_becomes_a_candidate(tmp_path):
    model, bundle, active, context, _ = load_case(*PACKAGES[2], state_root=tmp_path)
    first = make_trainer(context).train_candidate(
        bundle,
        make_decision(
            action="adaptive_update",
            seed=model.meta["seed"],
            max_candidates=2,
            max_epochs=2,
        ),
        active,
        budget(),
    )
    assert first.config["replay_rows_saved"] > 0
    assert (tmp_path / "members/training/replay.npz").is_file()
    assert (tmp_path / "members/training/strategy_stats.json").is_file()

    _, second_bundle, second_active, second_context, _ = load_case(
        *PACKAGES[2], state_root=tmp_path
    )
    second = make_trainer(second_context).train_candidate(
        second_bundle,
        make_decision(
            action="adaptive_update",
            seed=model.meta["seed"],
            max_candidates=3,
            max_epochs=2,
        ),
        second_active,
        budget(),
    )
    assert any(trial["name"] == "replay-recent" for trial in second.config["trials"])
    assert second.config["replay_rows_used"] > 0


def test_policy_hints_are_task_specific():
    trainer = CandidateTrainer()
    assert trainer.policy_hints("A")["metric_name"] == "macro_f1"
    assert trainer.policy_hints("B")["window_ratio"] == 0.3
    assert trainer.policy_hints("C")["max_epochs"] == 20
    assert (
        trainer.policy_hints("A")["policy_version"]
        == "member4-champion-challenger-v4"
    )
    assert (
        trainer.policy_hints("B")["policy_version"]
        == "member4-champion-challenger-v4"
    )
    assert (
        trainer.policy_hints("C")["policy_version"]
        == "member4-late-life-champion-challenger-v6"
    )


def test_c_adaptive_candidate_uses_condition_normalization():
    model, bundle, active, context, _ = load_case(*PACKAGES[2])
    candidate = make_trainer(context).train_candidate(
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
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.npz"
        path.write_bytes(candidate.checkpoint_bytes)
        continued = import_baselines().model.Model.load(path)
    assert (
        candidate.config["selected_plan"]["name"]
        == "condition-full-lifecycle"
    )
    assert candidate.config["selected_plan"]["condition_norm"] is True
    assert candidate.config["selected_plan"]["weighting"] == "c_lifecycle"
    assert "condition_normalizer" in continued.meta


def test_long_horizon_support_counts_engines_instead_of_rows():
    targets = np.array([300, 301, 302, 303, 304])
    assert _long_horizon_units(targets, ["early", "a", "a", "a", ""]) == 1
    assert _long_horizon_units(targets, ["early", "a", "b", "a", "b"]) == 2
    assert _long_horizon_units(targets, ["r0", "r1", "r2", "r3", "r4"]) == 0
    assert _long_horizon_units(targets, ()) == 0


def test_c_full_first_round_selects_an_epoch_after_long_life_rows_return():
    model, bundle, active, context, _ = load_case(*PACKAGES[2])
    context.round_index = 1
    candidate = make_trainer(context).train_candidate(
        bundle, make_decision(action="adaptive_update", seed=model.meta["seed"],
                              max_candidates=1, max_epochs=14), active, budget(),
    )
    trial = candidate.config["trials"][0]
    assert trial["curriculum_support"]["eligible"]
    assert trial["curriculum"]["warm_rows"] == int((bundle.targets <= 300).sum())
    assert trial["curriculum"]["warm_epochs"] < trial["best_epoch"] <= 14
    assert candidate.config["weighting"] == "late_then_full"
    assert candidate.config["swa"] is False


def test_c_shift_short_update_passes_existing_gate_with_two_slots(tmp_path, monkeypatch):
    from member2 import compare
    from member4.policy import POLICIES

    monkeypatch.setitem(POLICIES["C"], "max_candidates", 2)
    monkeypatch.setattr(compare, "_PREPARED", {})
    checkpoint, initial, stages = compare.stream_c(Path(PACKAGES[2][1]), 5, tmp_path)
    rows = compare.run(
        "m2_adaptive", "C", (checkpoint, initial, stages[:2]), 5, tmp_path,
        budget_cfg={"max_training_trials_per_stage": 2},
    )
    assert rows[0]["plan"] == "condition-full-lifecycle"
    assert rows[1]["error"] is None
    assert rows[1]["plan"] == "condition-anchored-short"
    assert rows[1]["gate"] == "promote"


def test_c_one_slot_small_refresh_only_keeps_consistent_parameter_updates(tmp_path):
    parent, train, active, ctx, _ = load_case(*PACKAGES[2])
    ctx.round_index = 7
    ctx.new_rows.new_mask[:] = False
    ctx.new_rows.new_mask[::45] = True
    decision = make_decision(action="adaptive_update", max_candidates=1, max_epochs=1)
    limits = budget()
    candidate = make_trainer(ctx).train_candidate(train, decision, active, limits)
    trial, = candidate.config["trials"]
    assert trial["name"] == "lifecycle-consensus"
    assert trial["weighting"] == "c_refresh_midlife"
    np.testing.assert_array_equal(
        make_trainer(ctx)._sample_weights(train, [200, 201, 300, 301], trial["weighting"]),
        [1., 2., 2., .35],
    )
    assert len(trial["epochs"]) == limits.training_trials == 1
    assert candidate.parent_checkpoint_sha256 == active.checkpoint_sha256

    path = tmp_path / "checkpoint.npz"
    path.write_bytes(candidate.checkpoint_bytes)
    model = import_baselines().model.Model.load(path)
    assert model.meta["epochs"] == parent.meta["epochs"] + 1
    steps = model.meta["steps"] - parent.meta["steps"]
    changed = 0
    for key, before in parent.params.items():
        frozen = model.params[key] == before
        changed += np.count_nonzero(~frozen)
        np.testing.assert_allclose(model.first[key][frozen], .9**steps * parent.first[key][frozen])
        np.testing.assert_allclose(model.second[key][frozen], .999**steps * parent.second[key][frozen])
    assert changed == trial["retained_parameters"]
    assert changed < sum(value.size for value in parent.params.values())


def test_strategy_history_can_promote_optional_replay_candidate():
    plans = candidate_plans(
        "B",
        max_candidates=3,
        max_epochs=5,
        replay_available=True,
        strategy_stats={
            "replay-recent": {"mean_improvement": 0.2, "wins": 2},
            "full-short": {"mean_improvement": -0.1, "wins": 0},
        },
    )
    assert [plan["name"] for plan in plans] == [
        "bearing-robust-full",
        "recent-selected",
        "replay-recent",
    ]


def test_adaptive_update_requires_validation_bundle():
    model, bundle, active, context, _ = load_case(*PACKAGES[0])
    context.eval_bundle = None
    trainer = make_trainer(context)
    with pytest.raises(TrainingError, match="validation bundle"):
        trainer.train_candidate(
            bundle,
            make_decision(action="adaptive_update", seed=model.meta["seed"]),
            active,
            budget(),
        )


@pytest.mark.parametrize(
    "mutator,error_pattern",
    [
        (lambda b: replace(b, targets=None), "labeled training data"),
        (lambda b: replace(b, task_type="regression"), "task"),
        (lambda b: replace(b, feature_count=b.feature_count - 1), "feature schema"),
        (
            lambda b: replace(
                b,
                classes=tuple(reversed(b.classes)),
            ),
            "class order",
        ),
    ],
)
def test_invalid_bundle_is_rejected(mutator, error_pattern):
    model, bundle, active, context, _ = load_case(*PACKAGES[0])
    trainer = make_trainer(context)
    with pytest.raises(TrainingError, match=error_pattern):
        trainer.train_candidate(
            mutator(bundle),
            make_decision(seed=model.meta["seed"]),
            active,
            budget(),
        )


def test_seed_mismatch_is_rejected():
    model, bundle, active, context, _ = load_case(*PACKAGES[0])
    trainer = make_trainer(context)
    with pytest.raises(TrainingError, match="seed"):
        trainer.train_candidate(
            bundle,
            make_decision(seed=model.meta["seed"] + 1),
            active,
            budget(),
        )


def test_active_checkpoint_mismatch_is_rejected():
    model, bundle, active, context, _ = load_case(*PACKAGES[0])
    context.active = replace(
        active,
        checkpoint_sha256="sha256:" + "0" * 64,
    )
    trainer = make_trainer(context)
    with pytest.raises(TrainingError, match="identity"):
        trainer.train_candidate(
            bundle,
            make_decision(seed=model.meta["seed"]),
            active,
            budget(),
        )


def test_cpu_budget_exhaustion_is_rejected_before_training():
    model, bundle, active, context, _ = load_case(*PACKAGES[0])
    trainer = make_trainer(context)
    zero_budget = BudgetState.from_config(
        {
            "cpu_seconds": 0,
            "tokens": 0,
            "label_quota": 0,
            "max_stages": 60,
            "max_candidates_per_stage": 2,
        }
    )
    with pytest.raises(BudgetExceeded):
        trainer.train_candidate(
            bundle,
            make_decision(seed=model.meta["seed"]),
            active,
            zero_budget,
        )
