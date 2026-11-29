"""Late-life validation must match the truncated C-MAPSS scoring protocol."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from member4.validation import (
    LATE_LIFE_MAX_RUL,
    TRAIN_RUL_HORIZON,
    late_life_bundle,
)
from tests.test_member4_trainer import load_case


def test_c_late_life_bundle_keeps_only_truncated_test_horizon():
    _model, _bundle, _active, context, _ = load_case(
        "C", "cpu-c-guide-20261110-v1"
    )
    original = context.eval_bundle
    view = late_life_bundle(original)

    assert view.sample_count == len(view.ids)
    assert view.sample_count == len(view.group_ids)
    assert np.max(view.targets) <= LATE_LIFE_MAX_RUL
    assert set(view.group_ids) == set(original.group_ids)
    assert view.stage_id.endswith(f"late-life-{LATE_LIFE_MAX_RUL}")
    assert view.canonical_sha256.startswith("sha256:")
    assert view.sample_count < original.sample_count
    assert LATE_LIFE_MAX_RUL == 200
    assert TRAIN_RUL_HORIZON == 300


def test_late_life_bundle_rejects_an_empty_horizon():
    _model, _bundle, _active, context, _ = load_case(
        "C", "cpu-c-guide-20261110-v1"
    )
    unavailable = replace(
        context.eval_bundle,
        targets=np.full(context.eval_bundle.sample_count, 500.0),
    )
    with pytest.raises(ValueError, match="no validation rows"):
        late_life_bundle(unavailable)
