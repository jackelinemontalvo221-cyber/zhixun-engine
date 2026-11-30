"""Validation views aligned with the C task's truncated-test protocol."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from zhixun_harness.contracts import StageBundle
from zhixun_harness.hashing import canonical_sha256


LATE_LIFE_MAX_RUL = 200
TRAIN_RUL_HORIZON = 300


def late_life_indices(targets, max_rul=LATE_LIFE_MAX_RUL):
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    return np.flatnonzero((targets >= 0.0) & (targets <= max_rul))


def late_life_bundle(
    bundle: StageBundle,
    *,
    max_rul: int = LATE_LIFE_MAX_RUL,
) -> StageBundle:
    """Return the labeled C rows at or below the late-life horizon.

    NASA's official C-MAPSS test sequences stop before failure and are scored
    only at that final observation.  The public validation package instead
    contains complete life trajectories, so fitting a promotion gate to every
    healthy row measures a materially different distribution.  This view keeps
    the same rows' features and provenance, while selecting the late-life
    targets that resemble the formal prediction protocol.
    """

    if type(max_rul) is not int or max_rul < 1:
        raise ValueError("max_rul must be a positive integer")
    if bundle.targets is None:
        raise ValueError("late-life validation requires labels")
    targets = np.asarray(bundle.targets, dtype=np.float64).reshape(-1)
    if targets.shape != (bundle.sample_count,):
        raise ValueError("validation targets do not match sample_count")
    selected = late_life_indices(targets, max_rul)
    if not len(selected):
        raise ValueError(f"no validation rows have target <= {max_rul}")
    groups = tuple(bundle.group_ids[index] for index in selected)
    if not groups:
        raise ValueError("late-life validation has no provenance groups")
    view = replace(
        bundle,
        stage_id=f"{bundle.stage_id}-late-life-{max_rul}",
        sample_count=int(len(selected)),
        ids=tuple(bundle.ids[index] for index in selected),
        group_ids=groups,
        features=np.asarray(bundle.features, dtype=np.float64)[selected],
        targets=targets[selected],
        eval_ids=(),
        eval_features=None,
        eval_targets=None,
        eval_group_ids=(),
    )
    return replace(view, canonical_sha256=canonical_sha256(view))
