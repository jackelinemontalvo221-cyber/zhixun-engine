"""Fail-closed validation and normalization into StageBundle."""

from __future__ import annotations

import json
import math
import re
from typing import Iterable, Mapping, Sequence

import numpy as np

from .contracts import (
    SCHEMA_PROFILE,
    StageBundle,
    StageProfile,
    canonical_json,
    check_relative_path,
    now_utc,
    strict_json_loads,
)
from .errors import FatalContractError, StageDataError
from .hashing import canonical_sha256, source_sha256

MAX_FILE_BYTES = 128 * 1024 * 1024
DEFAULT_MAX_ROWS = 2_000_000
DEFAULT_FORBIDDEN = ("answer", "target", "label", "truerul", "normalizedrul")
NA = "n/a"


def normalise_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _fail(message: str, **detail):
    raise StageDataError(message, **detail)


class TrustedStageFiles(dict):
    """Stage files serialised by our own round source from rows it already parsed.

    Their lines are produced by ``json.dumps`` of plain dicts, so the strict parser's
    duplicate-key and depth checks cannot fail; skipping them saves seconds per
    round on the large C projection.  Every row check after parsing still runs.
    """

    trusted = True

    def __init__(self, *args, source_digest: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.source_digest = source_digest


class TrustedRows(list):
    """Rows already parsed by our round source; no JSONL round-trip is needed."""

    trusted = True


def parse_jsonl(raw: bytes, name: str, max_rows: int = DEFAULT_MAX_ROWS, trusted: bool = False) -> list[dict]:
    if isinstance(raw, TrustedRows):
        if len(raw) > max_rows:
            _fail(f"{name} exceeds max_rows={max_rows}", file=name)
        return list(raw)
    if len(raw) > MAX_FILE_BYTES:
        _fail(f"{name} exceeds {MAX_FILE_BYTES} bytes", file=name)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail(f"{name} is not UTF-8", file=name)
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line) if trusted else strict_json_loads(line)
        except (FatalContractError, ValueError) as exc:
            _fail(f"{name} line {number}: {exc}", file=name, line=number)
        if not isinstance(row, dict):
            _fail(f"{name} line {number}: row must be an object", file=name, line=number)
        rows.append(row)
        if len(rows) > max_rows:
            _fail(f"{name} exceeds max_rows={max_rows}", file=name)
    return rows


def profile_from_raw(raw: Mapping[str, bytes]) -> StageProfile:
    if "profile.json" not in raw:
        _fail("profile.json is required")
    try:
        data = strict_json_loads(raw["profile.json"].decode("utf-8"))
    except (UnicodeDecodeError, FatalContractError) as exc:
        raise FatalContractError("profile.json is invalid", detail=str(exc)) from exc
    if not isinstance(data, dict):
        raise FatalContractError("profile.json must be an object")
    return StageProfile.from_dict(data)


def flatten_inputs(inputs: Mapping, number: int = 0) -> dict[str, float]:
    """Flatten scalar and array inputs into stable dotted/indexed paths."""
    if not isinstance(inputs, dict) or not inputs:
        _fail("inputs must be a non-empty object", line=number)
    # Fast path: an already flat row (the round source flattens once, the codec
    # then sees flat rows).  Same checks, no recursion.
    if len(inputs) <= 4096 and all(type(value) in (int, float) for value in inputs.values()):
        flat = {str(key): float(value) for key, value in sorted(inputs.items())}
        if not all(math.isfinite(value) for value in flat.values()):
            bad = next(key for key, value in flat.items() if not math.isfinite(value))
            _fail(f"feature {bad!r} must be finite", line=number)
        if len(flat) != len(inputs):
            _fail("ambiguous flattened feature path", line=number)
        return flat
    flat: dict[str, float] = {}

    def walk(prefix: str, value, depth: int):
        if depth > 8:
            _fail("inputs nesting is too deep", line=number)
        if isinstance(value, dict):
            for key, item in sorted(value.items()):
                walk(f"{prefix}.{key}" if prefix else str(key), item, depth + 1)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(f"{prefix}[{index}]", item, depth + 1)
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                _fail(f"feature {prefix!r} must be a number", line=number)
            scalar = float(value)
            if not math.isfinite(scalar):
                _fail(f"feature {prefix!r} must be finite", line=number)
            if prefix in flat:
                _fail("ambiguous flattened feature path", line=number)
            flat[prefix] = scalar

    for key, value in sorted(inputs.items()):
        walk(str(key), value, 0)
    if not flat:
        _fail("inputs contain no numeric features", line=number)
    if len(flat) > 4096:
        _fail("feature count exceeds 4096", line=number)
    return flat


def _feature_keys(rows: Sequence[Mapping], profile: StageProfile) -> tuple[str, ...]:
    if profile.feature_paths:
        keys = tuple(profile.feature_paths)
        if len(keys) != profile.feature_count:
            _fail("feature_paths length does not match feature_count")
        return keys
    if not rows:
        _fail("features file is empty")
    keys = tuple(sorted(flatten_inputs(rows[0].get("inputs"), 1)))
    if len(keys) != profile.feature_count:
        _fail(
            f"feature_count is {profile.feature_count} but the first row has {len(keys)} inputs",
            line=1,
        )
    return keys


def _values(row: Mapping, keys: Sequence[str], number: int) -> list[float]:
    flat = flatten_inputs(row.get("inputs"), number)
    values = []
    for key in keys:
        if key not in flat:
            _fail(f"missing feature {key!r}", line=number)
        values.append(flat[key])
    return values


def _vector_layout(inputs, keys):
    """Describe flat vectors only when concatenation exactly reproduces the schema."""
    if not all(isinstance(v, (list, tuple)) for v in inputs.values()):
        return ()
    layout = [(name, len(inputs[name])) for name in sorted(inputs)]
    paths = tuple(f"{name}[{i}]" for name, size in layout for i in range(size))
    return layout if paths == keys else ()


def vector_values(inputs, layout, *, array_types=(list, tuple)):
    """Read finite numeric vectors only when the entire verified layout matches."""
    if not layout or not isinstance(inputs, dict) or len(inputs) != len(layout):
        return None
    values = []
    for name, size in layout:
        column = inputs.get(name)
        if not isinstance(column, array_types) or len(column) != size:
            return None
        values.extend(column)
    if all(type(v) in (float, int) and math.isfinite(v) for v in values):
        return values
    return None


def _forbidden(profile: StageProfile) -> set[str]:
    return {normalise_key(item) for item in (*DEFAULT_FORBIDDEN, *profile.forbidden_input_fields)}


def _check_forbidden(row: Mapping, keys: Iterable[str], number: int, forbidden: set[str], flat=None):
    inputs = row.get("inputs")
    if not isinstance(inputs, dict):
        return
    candidates = set()
    for key in inputs:
        candidates.add(str(key))
    for key in (flat if flat is not None else flatten_inputs(inputs, number)):
        candidates.add(key)
        candidates.add(key.split("[")[0])
        candidates.add(key.split(".")[0])
    for key in candidates:
        if normalise_key(key) in forbidden:
            _fail(f"input field {key!r} is forbidden", line=number, field=key)


def _group_value(row: Mapping, profile: StageProfile, sample_id: str, number: int) -> str:
    fields = (profile.group_field,) if isinstance(profile.group_field, str) else profile.group_field
    if tuple(fields) == ("id",):
        return sample_id
    parts = []
    for field in fields:
        if field not in row:
            _fail(f"group field {field!r} is missing", line=number)
        value = row[field]
        if isinstance(value, (dict, list)) or value is None:
            _fail(f"group field {field!r} must be a scalar", line=number)
        parts.append(str(value))
    group = "|".join(parts)
    if not group:
        _fail("group id must not be empty", line=number)
    return group


def _target_value(answer, profile: StageProfile, number: int):
    if profile.task_type == "classification":
        if not isinstance(answer, str) or answer not in profile.classes:
            _fail("classification label is not in declared classes", line=number, field="answer")
        return profile.classes.index(answer)
    if isinstance(answer, bool) or not isinstance(answer, (int, float)):
        _fail("regression target must be a number", line=number, field="answer")
    value = float(answer)
    if not math.isfinite(value) or value < 0:
        _fail("regression target must be finite and non-negative", line=number, field="answer")
    return value


def normalize_stage(raw: Mapping[str, bytes], profile: StageProfile | None = None) -> StageBundle:
    """Validate one local stage and return a StageBundle."""
    profile = profile or profile_from_raw(raw)
    feature_uri = profile.feature_uri
    label_uri = profile.label_uri
    if feature_uri not in raw:
        _fail(f"{feature_uri} is required")
    limits = profile.limits or {}
    max_rows = int(limits.get("max_rows", DEFAULT_MAX_ROWS))

    trusted = bool(getattr(raw, "trusted", False))
    feature_rows = parse_jsonl(raw[feature_uri], feature_uri, max_rows, trusted=trusted)
    if not feature_rows:
        _fail("features file has no rows")

    ids: list[str] = []
    seen = set()
    feature_keys = _feature_keys(feature_rows, profile)
    forbidden = _forbidden(profile)
    features = []
    checked_layouts: set = set()
    vectors = ()
    for number, row in enumerate(feature_rows, 1):
        sample_id = row.get("id")
        if not isinstance(sample_id, str) or not sample_id:
            _fail("id must be a non-empty string", line=number, field="id")
        if sample_id in seen:
            _fail("duplicate id", line=number, field="id", id=sample_id)
        seen.add(sample_id)
        # Flatten once per row (it was flattened twice), and check forbidden names
        # once per distinct key layout: the check depends only on the key names.
        # On the platform's C projection (136k rows) ingestion was ~2/3 of a round.
        inputs = row.get("inputs")
        values = vector_values(inputs, vectors)
        if values is not None:
            features.append(values)
            ids.append(sample_id)
            continue
        flat = flatten_inputs(inputs, number)
        layout = (tuple(inputs) if isinstance(inputs, dict) else (), tuple(flat))
        if layout not in checked_layouts:
            _check_forbidden(row, feature_keys, number, forbidden, flat=flat)
            checked_layouts.add(layout)
        if number == 1:
            vectors = _vector_layout(inputs, feature_keys)
        try:
            features.append([flat[key] for key in feature_keys])
        except KeyError as exc:
            _fail(f"missing feature {exc.args[0]!r}", line=number)
        ids.append(sample_id)

    targets = None
    groups: list[str] | None = None
    label_rows = None
    label_bytes = raw.get(label_uri)
    if profile.label_status == "available" and label_bytes is None:
        _fail(f"{label_uri} is required when label_status=available")
    if profile.label_status == "hidden" and label_bytes is not None:
        _fail(f"{label_uri} must not be present when label_status=hidden")
    if label_bytes is not None:
        label_rows = parse_jsonl(label_bytes, label_uri, max_rows, trusted=trusted)
        target_values = []
        group_values = []
        label_positions = {}
        for number, row in enumerate(label_rows, 1):
            sample_id = row.get("id")
            if not isinstance(sample_id, str) or not sample_id:
                _fail("label id must be a non-empty string", line=number, field="id")
            if sample_id in label_positions:
                _fail("duplicate label id", line=number, field="id", id=sample_id)
            label_positions[sample_id] = len(target_values)
            if sample_id not in seen:
                _fail("label id is missing from the feature file", line=number, field="id", id=sample_id)
            if "answer" not in row:
                _fail("label row is missing answer", line=number, field="answer")
            target_values.append(_target_value(row["answer"], profile, number))
            group_values.append(_group_value(row, profile, sample_id, number))
        unknown = seen - label_positions.keys()
        if unknown:
            _fail("feature ids are missing from the label file", ids=sorted(unknown)[:10])
        if ids != list(label_positions):
            target_values = [target_values[label_positions[sample_id]] for sample_id in ids]
            group_values = [group_values[label_positions[sample_id]] for sample_id in ids]
        targets = np.asarray(target_values, dtype=np.int64 if profile.task_type == "classification" else np.float64)
        groups = group_values

    if groups is None:
        fields = (profile.group_field,) if isinstance(profile.group_field, str) else profile.group_field
        if tuple(fields) == ("id",):
            groups = list(ids)
        elif profile.label_status == "available":
            _fail("group ids are unavailable")
        else:
            groups = list(ids)

    feature_array = np.asarray(features, dtype=np.float64)
    if feature_array.shape != (len(ids), profile.feature_count):
        _fail("expanded feature shape does not match profile.feature_count")

    participating = {"profile.json": raw.get("profile.json", canonical_json(profile.to_dict()).encode())}
    participating[feature_uri] = raw[feature_uri]
    if label_bytes is not None:
        participating[label_uri] = label_bytes

    bundle = StageBundle(
        task_id=profile.task_id,
        stage_id="pending",
        task_type=profile.task_type,
        feature_schema_id=profile.feature_schema_id,
        feature_uri=feature_uri,
        label_uri=label_uri,
        label_status=profile.label_status,
        sample_count=len(ids),
        feature_count=profile.feature_count,
        group_ids=tuple(groups),
        classes=tuple(profile.classes),
        source_sha256=getattr(raw, "source_digest", None) or source_sha256(participating),
        canonical_sha256="sha256:" + "0" * 64,
        created_at=now_utc(),
        ids=tuple(ids),
        features=feature_array,
        targets=targets,
    )
    return _with_hash(bundle)


def _with_hash(bundle: StageBundle) -> StageBundle:
    digest = canonical_sha256(bundle)
    from dataclasses import replace
    return replace(bundle, canonical_sha256=digest)


def bind_stage(bundle: StageBundle, stage_id: str) -> StageBundle:
    from dataclasses import replace
    bound = replace(bundle, stage_id=stage_id)
    return _with_hash(bound)


def assert_disjoint(left: Iterable[str], right: Iterable[str]):
    overlap = set(left) & set(right)
    if overlap:
        _fail("group leakage between train and evaluation", groups=sorted(overlap)[:10])


def merge_overlay(profile_data: Mapping, overlay: Mapping) -> dict:
    """Overlay fills only fields the profile leaves empty; profile always wins."""
    merged = dict(profile_data)
    for key, value in overlay.items():
        if key in ("task_id", "package_dir", "profile", "initial_checkpoint", "forbidden_input_fields", "group_field", "feature_count"):
            merged.setdefault(key, value)
        elif key not in merged or merged[key] in (None, "", [], {}):
            merged[key] = value
    merged.setdefault("schema_version", SCHEMA_PROFILE)
    return merged
