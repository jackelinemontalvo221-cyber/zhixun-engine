"""The multi-round simulator must use the official preprocessing path."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from member2 import compare
from member4 import conditioning
from tests.helpers import bundle


def test_compare_score_uses_conditioning_predict(monkeypatch):
    stage = bundle()
    calls = []

    def fake_predict(model, features):
        calls.append((model, np.asarray(features)))
        return np.tile(
            np.asarray([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
            (len(features), 1),
        )

    monkeypatch.setattr(conditioning, "predict", fake_predict)
    model = SimpleNamespace(
        predict=lambda _features: (_ for _ in ()).throw(
            AssertionError("raw model.predict must not be used")
        )
    )

    value = compare.score("A", model, stage)

    assert 0.0 <= value <= 1.0
    assert len(calls) == 1
    assert calls[0][1].shape == stage.features.shape
