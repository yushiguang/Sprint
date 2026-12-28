"""Pure sample-set data structures, filtering, and next-snapshot preparation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import dspy

from ._contracts import ClassificationTarget, Dataset
from .data import normalize_input_fingerprint

_REPORT_SPLITS = frozenset({"train", "development"})
ALLOWED_DIAGNOSTIC_SPLITS = _REPORT_SPLITS | {"validation"}

MACHINE_TAGS: frozenset[str] = frozenset(
    {
        "SUSPECTED_LABEL",
        "DISAGREEMENT",
        "LOW_MARGIN",
        "BOUNDARY",
        "LOW_CONFIDENCE",
    }
)


class TrustStatus(StrEnum):
    PENDING = "PENDING"
    TRUSTED = "TRUSTED"
    SUSPECT = "SUSPECT"
    IN_REVIEW = "IN_REVIEW"
    INVALID = "INVALID"


class ReviewOutcome(StrEnum):
    CONFIRM = "CONFIRM"
    RELABEL = "RELABEL"
    MARK_SUSPECT = "MARK_SUSPECT"
    IN_REVIEW = "IN_REVIEW"
    INVALID = "INVALID"


def _require_nonblank(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _validate_trust(value: Any) -> TrustStatus:
    if isinstance(value, TrustStatus):
        return value
    if isinstance(value, str):
        try:
            return TrustStatus(value)
        except ValueError as exc:
            raise ValueError(f"invalid trust status: {value!r}") from exc
    raise ValueError(f"invalid trust status: {value!r}")


def _validate_outcome(value: Any) -> ReviewOutcome:
    if isinstance(value, ReviewOutcome):
        return value
    if isinstance(value, str):
        try:
            return ReviewOutcome(value)
        except ValueError as exc:
            raise ValueError(f"invalid review outcome: {value!r}") from exc
    raise ValueError(f"invalid review outcome: {value!r}")


def _canonicalize_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {
            str(k): _canonicalize_value(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        canonical_items = [_canonicalize_value(v) for v in value]
        return sorted(canonical_items, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
    return repr(value)


def _example_input_keys(example: dspy.Example) -> tuple[str, ...]:
    try:
        return tuple(sorted(example.inputs().keys()))
    except ValueError:
        return ()


def compute_input_fingerprint(example: dspy.Example) -> str | None:
    """Return a deterministic SHA-256 fingerprint for an example's inputs.

    Uses shared `data.normalize_input_fingerprint` when `example.inputs()` is
    present, or falls back to a verified `metadata["input_fingerprint"]`.
    Returns `None` if neither is available.
    """
    metadata = example.get("metadata") if isinstance(example.get("metadata"), Mapping) else {}
    input_keys = _example_input_keys(example)
    if input_keys:
        raw_fv = metadata.get("feature_version")
        feature_version = raw_fv if isinstance(raw_fv, str) else None
        return normalize_input_fingerprint(
            example,
            input_fields=input_keys,
            feature_version=feature_version,
        )

    verified = metadata.get("input_fingerprint")
    if isinstance(verified, str) and verified.strip():
        return verified.strip()
    return None


@dataclass(frozen=True)
class TagEvidence:
    tag: str
    reason_code: str
    source_ref: str | None = None
    rule_version: str | None = None
    observed: float | None = None
    threshold: float | None = None
    timestamp: str | None = None
    related_sample_ids: tuple[str, ...] = ()
    related_group_ids: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonblank(self.tag, "tag")
        _require_nonblank(self.reason_code, "reason_code")


@dataclass(frozen=True)
class SampleMembership:
    sample_id: str
    target: str
    trust: str
    tags: frozenset[str]
    reasons: tuple[TagEvidence, ...]
    group_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonblank(self.sample_id, "sample_id")
        _require_nonblank(self.target, "target")
        _validate_trust(self.trust)


@dataclass(frozen=True)
class SampleSetResult:
    snapshot_ref: str
    split: str
    policy_version: str
    source_refs: tuple[str, ...]
    counts: Mapping[tuple[str, str], int]
    unique_samples: int
    coverage: Mapping[tuple[str, str], tuple[int, int]]
    unavailable_checks: tuple[str, ...]
    members: tuple[SampleMembership, ...] | None
    ref: str | None = None

    def __post_init__(self) -> None:
        _require_nonblank(self.snapshot_ref, "snapshot_ref")
        _require_nonblank(self.split, "split")
        _require_nonblank(self.policy_version, "policy_version")
        if type(self.unique_samples) is not int or self.unique_samples < 0:
            raise ValueError("unique_samples must be a non-negative integer")


def _parse_search_ref(ref: str) -> tuple[str, str]:
    prefix, _, payload = _require_nonblank(ref, "source_ref").partition(":")
    run_id, _, candidate_id = payload.rpartition(":")
    if prefix != "search" or not run_id.strip() or not candidate_id.strip():
        raise ValueError("expected search:<run_id>:<candidate_id> source_ref")
    return run_id, candidate_id


@dataclass(frozen=True)
class SampleSetPlan:
    split: str
    policy: Any
    source_refs: tuple[str, ...] = ()
    reference: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        _require_nonblank(self.split, "split")
        if self.split not in ALLOWED_DIAGNOSTIC_SPLITS:
            raise ValueError(
                f"diagnostic split must be one of {sorted(ALLOWED_DIAGNOSTIC_SPLITS)}, got {self.split!r}"
            )
        if self.policy is None:
            raise ValueError("policy is required")
        if self.split == "validation" and not self.source_refs:
            raise ValueError("validation split requires explicit search source_refs")
        seen: set[str] = set()
        for ref in self.source_refs:
            _require_nonblank(ref, "source_ref")
            if self.split == "validation":
                _parse_search_ref(ref)
            elif ref.startswith("search:"):
                raise ValueError("search evidence requires the validation split")
            if ref in seen:
                raise ValueError(f"duplicate source_ref: {ref!r}")
            seen.add(ref)
        if self.reference is not None and (
            not isinstance(self.reference, tuple)
            or len(self.reference) != 2
            or not all(isinstance(x, str) and x.strip() for x in self.reference)
        ):
            raise ValueError(
                "reference must be a 2-tuple of nonblank strings (run_id, candidate_id)"
            )


@dataclass(frozen=True)
class ReviewDecision:
    sample_id: str
    target: str
    outcome: ReviewOutcome | str
    new_label: str | None = None
    reason: str | None = None
    reviewer: str | None = None
    decided_at: str | None = None
    sample_set_ref: str | None = None
    snapshot_ref: str | None = None
    add_tags: tuple[str, ...] = ()
    remove_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonblank(self.sample_id, "sample_id")
        _require_nonblank(self.target, "target")
        outcome = _validate_outcome(self.outcome)
        if outcome == ReviewOutcome.RELABEL:
            _require_nonblank(self.new_label, "new_label")
        elif self.new_label is not None:
            raise ValueError(f"new_label is only allowed for RELABEL outcome, got {outcome.value}")
        for tag in (*self.add_tags, *self.remove_tags):
            _require_nonblank(tag, "tag")


def filter_members(
    sample_sets: SampleSetResult,
    *,
    target: str,
    any_tags: tuple[str, ...] = (),
    all_tags: tuple[str, ...] = (),
) -> tuple[SampleMembership, ...]:
    """Pure in-memory query matching TaskSamples.query tag semantics."""
    _require_nonblank(target, "target")
    if sample_sets.members is None:
        raise ValueError("sample_sets.members is None; materialized members are required")
    any_set = frozenset(any_tags)
    all_set = frozenset(all_tags)
    matched = [
        member
        for member in sample_sets.members
        if member.target == target
        and (not any_set or bool(member.tags & any_set))
        and member.tags.issuperset(all_set)
    ]
    matched.sort(key=lambda m: m.sample_id)
    return tuple(matched)


def _clone_example(example: dspy.Example) -> dspy.Example:
    data = deepcopy(dict(example))
    input_keys = _example_input_keys(example)
    cloned = dspy.Example(**data)
    if input_keys:
        cloned = cloned.with_inputs(*input_keys)
    return cloned


def _example_content_key(example: dspy.Example) -> str:
    payload = {
        "data": _canonicalize_value(dict(example)),
        "inputs": list(_example_input_keys(example)),
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _get_metadata(example: dspy.Example) -> dict[str, Any]:
    raw = example.get("metadata")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"example {example.get('sample_id')!r} metadata must be a mapping")
    return deepcopy(dict(raw))


def _get_group_ids_from_metadata(metadata: Mapping[str, Any]) -> set[str]:
    groups: set[str] = set()
    for key in ("group_ids", "contrast_group_ids"):
        raw = metadata.get(key)
        if isinstance(raw, (list, tuple, set, frozenset)):
            for gid in raw:
                if isinstance(gid, str) and gid.strip():
                    groups.add(gid)
    single = metadata.get("contrast_group_id")
    if isinstance(single, str) and single.strip():
        groups.add(single)
    return groups


def _has_sufficient_inputs(
    example: dspy.Example,
    targets: Sequence[ClassificationTarget],
    metadata: Mapping[str, Any],
) -> bool:
    if metadata.get("input_sufficient") is False:
        return False
    input_keys = set(_example_input_keys(example))
    if not input_keys:
        return False
    gold_fields = {t.gold_field for t in targets}
    if input_keys & gold_fields:
        return False
    for key in input_keys:
        if example.get(key) is None:
            return False
    return True


def _validate_cross_split_isolation(
    splits: Mapping[str, Sequence[dspy.Example]],
    group_by: tuple[str, ...],
) -> None:
    seen_ids: dict[str, str] = {}
    seen_fingerprints: dict[str, str] = {}
    seen_group_values: dict[str, dict[str, str]] = {key: {} for key in group_by}

    for split_name, examples in splits.items():
        local_fingerprints: set[str] = set()
        local_groups: dict[str, set[str]] = {key: set() for key in group_by}

        for ex in examples:
            sid = ex.get("sample_id")
            _require_nonblank(sid, f"{split_name}.sample_id")
            if sid in seen_ids and seen_ids[sid] != split_name:
                raise ValueError(
                    f"sample_id {sid!r} appears in both {seen_ids[sid]!r} and {split_name!r}"
                )
            seen_ids[sid] = split_name

            fp = compute_input_fingerprint(ex)
            if fp is not None:
                if fp in seen_fingerprints and seen_fingerprints[fp] != split_name:
                    raise ValueError(
                        f"duplicate input across splits {seen_fingerprints[fp]!r} and {split_name!r} "
                        f"for sample {sid!r}"
                    )
                local_fingerprints.add(fp)

            if group_by:
                entity_ids = ex.get("entity_ids")
                if not isinstance(entity_ids, Mapping):
                    raise ValueError(f"sample {sid!r} in {split_name!r} missing entity_ids mapping")
                for key in group_by:
                    val = entity_ids.get(key)
                    if not isinstance(val, str) or not val.strip():
                        raise ValueError(
                            f"sample {sid!r} in {split_name!r} missing required group_by key {key!r}"
                        )
                    if val in seen_group_values[key] and seen_group_values[key][val] != split_name:
                        raise ValueError(
                            f"group_by key {key!r}={val!r} leaks across splits "
                            f"{seen_group_values[key][val]!r} and {split_name!r}"
                        )
                    local_groups[key].add(val)

        for fp in local_fingerprints:
            seen_fingerprints[fp] = split_name
        for key in group_by:
            for val in local_groups[key]:
                seen_group_values[key][val] = split_name


def prepare_next_snapshot(
    dataset: Dataset,
    targets: Sequence[ClassificationTarget],
    sample_sets: SampleSetResult | None,
    decisions: Sequence[ReviewDecision],
    version: str,
) -> Dataset:
    """Apply human review decisions, isolate pending rows/groups, and return next Dataset.

    Pure function: does not mutate `dataset`, `sample_sets`, or `decisions`.
    """
    _require_nonblank(version, "version")
    if not targets:
        raise ValueError("targets must be non-empty")
    target_map: dict[str, ClassificationTarget] = {}
    for target in targets:
        if target.name in target_map:
            raise ValueError(f"duplicate target name: {target.name!r}")
        target_map[target.name] = target

    if not dataset.train:
        raise ValueError("dataset.train must be non-empty")
    if not dataset.validation:
        raise ValueError("dataset.validation must be non-empty")

    # Validate sample_sets alignment when provided.
    members_by_key: dict[tuple[str, str], SampleMembership] = {}
    sample_groups: dict[str, set[str]] = {}
    if sample_sets is not None:
        if sample_sets.split not in _REPORT_SPLITS:
            raise ValueError(f"unsupported sample_sets split: {sample_sets.split!r}")
        if not isinstance(dataset.version, str) or not dataset.version.strip():
            raise ValueError("dataset.version is required when sample_sets is supplied")
        if sample_sets.snapshot_ref != dataset.version:
            raise ValueError(
                f"sample_sets snapshot_ref {sample_sets.snapshot_ref!r} does not match "
                f"dataset version {dataset.version!r}"
            )
        if sample_sets.members is None:
            raise ValueError("sample_sets.members must be materialized for prepare_next_snapshot")
        if decisions and sample_sets.split != "train":
            raise ValueError(
                f"review decisions require sample_sets.split == 'train', got {sample_sets.split!r}"
            )
        for member in sample_sets.members:
            key = (member.sample_id, member.target)
            if key in members_by_key:
                raise ValueError(f"duplicate membership in sample_sets for {key!r}")
            members_by_key[key] = member
            if member.group_ids:
                sample_groups.setdefault(member.sample_id, set()).update(member.group_ids)

    # Deduplicate dataset.train by sample_id preserving original order.
    deduped_train: list[dspy.Example] = []
    train_by_id: dict[str, dspy.Example] = {}
    train_content_by_id: dict[str, str] = {}
    had_duplicates = False
    for ex in dataset.train:
        sid = ex.get("sample_id")
        _require_nonblank(sid, "train.sample_id")
        content_key = _example_content_key(ex)
        if sid in train_by_id:
            if train_content_by_id[sid] != content_key:
                raise ValueError(f"conflicting duplicate sample_id {sid!r} in train split")
            had_duplicates = True
            continue
        train_by_id[sid] = ex
        train_content_by_id[sid] = content_key
        deduped_train.append(ex)

    # Collect held-out IDs to reject decisions targeting validation/test.
    heldout_ids: set[str] = set()
    for split_examples in (dataset.validation, dataset.test or ()):
        for ex in split_examples:
            sid = ex.get("sample_id")
            _require_nonblank(sid, "heldout.sample_id")
            heldout_ids.add(sid)

    # Validate decisions.
    decision_map: dict[tuple[str, str], ReviewDecision] = {}
    for dec in decisions:
        if dec.target not in target_map:
            raise ValueError(f"decision target {dec.target!r} not in targets")
        if dec.snapshot_ref is not None and dec.snapshot_ref != dataset.version:
            raise ValueError(
                f"decision snapshot_ref {dec.snapshot_ref!r} does not match "
                f"dataset version {dataset.version!r}"
            )
        if sample_sets is None:
            if dec.sample_set_ref is not None:
                raise ValueError("decision specifies sample_set_ref but sample_sets is None")
        else:
            if dec.sample_set_ref is not None and dec.sample_set_ref != sample_sets.ref:
                raise ValueError(
                    f"decision sample_set_ref {dec.sample_set_ref!r} does not match "
                    f"sample_sets.ref {sample_sets.ref!r}"
                )
            if (dec.sample_id, dec.target) not in members_by_key:
                raise ValueError(
                    f"decision for {(dec.sample_id, dec.target)!r} does not belong to supplied sample_sets"
                )
        if dec.sample_id in heldout_ids:
            raise ValueError(
                f"cannot apply review decision to held-out sample {dec.sample_id!r}"
            )
        if dec.sample_id not in train_by_id:
            raise ValueError(f"decision sample_id {dec.sample_id!r} not found in train split")
        key = (dec.sample_id, dec.target)
        if key in decision_map:
            raise ValueError(f"duplicate review decision for {key!r}")
        outcome = _validate_outcome(dec.outcome)
        if outcome == ReviewOutcome.RELABEL and dec.new_label not in target_map[dec.target].labels:
            raise ValueError(
                f"new_label {dec.new_label!r} is not valid for target {dec.target!r}"
            )
        decision_map[key] = dec

    # Apply decisions onto cloned train examples & collect metadata groups.
    updated_examples: list[tuple[str, dspy.Example, dict[str, Any]]] = []
    any_decision_applied = False
    for ex in deduped_train:
        sid = ex["sample_id"]
        cloned = _clone_example(ex)
        metadata = _get_metadata(cloned)

        raw_trust = metadata.get("trust_by_target")
        trust_by_target: dict[str, str] = (
            {str(k): _validate_trust(v).value for k, v in raw_trust.items()}
            if isinstance(raw_trust, Mapping)
            else {}
        )
        raw_tags = metadata.get("tags_by_target")
        tags_by_target: dict[str, list[str]] = (
            {str(k): list(v) for k, v in raw_tags.items()}
            if isinstance(raw_tags, Mapping)
            else {}
        )
        raw_history = metadata.get("review_history")
        history: list[dict[str, Any]] = list(raw_history) if isinstance(raw_history, list) else []

        sample_changed = False
        for target in targets:
            applied_dec = decision_map.get((sid, target.name))
            if applied_dec is None:
                continue
            any_decision_applied = True
            sample_changed = True
            outcome = _validate_outcome(applied_dec.outcome)
            prev_label = cloned.get(target.gold_field)

            if outcome == ReviewOutcome.CONFIRM:
                trust_by_target[target.name] = TrustStatus.TRUSTED.value
                effective_label = prev_label
            elif outcome == ReviewOutcome.RELABEL:
                trust_by_target[target.name] = TrustStatus.TRUSTED.value
                cloned[target.gold_field] = applied_dec.new_label
                effective_label = applied_dec.new_label
            elif outcome == ReviewOutcome.MARK_SUSPECT:
                trust_by_target[target.name] = TrustStatus.SUSPECT.value
                effective_label = prev_label
            elif outcome == ReviewOutcome.IN_REVIEW:
                trust_by_target[target.name] = TrustStatus.IN_REVIEW.value
                effective_label = prev_label
            else:
                trust_by_target[target.name] = TrustStatus.INVALID.value
                effective_label = prev_label

            current_tags = set(tags_by_target.get(target.name, ()))
            current_tags.update(applied_dec.add_tags)
            current_tags.difference_update(applied_dec.remove_tags)
            if current_tags:
                tags_by_target[target.name] = sorted(current_tags)
            elif target.name in tags_by_target:
                tags_by_target.pop(target.name, None)

            history.append(
                {
                    "sample_id": sid,
                    "target": target.name,
                    "outcome": outcome.value,
                    "previous_label": prev_label,
                    "new_label": effective_label,
                    "reason": applied_dec.reason,
                    "reviewer": applied_dec.reviewer,
                    "decided_at": applied_dec.decided_at,
                    "from_version": dataset.version,
                    "to_version": version,
                    "sample_set_ref": applied_dec.sample_set_ref
                    or (sample_sets.ref if sample_sets is not None else None),
                }
            )

        if sample_changed:
            metadata["trust_by_target"] = trust_by_target
            if tags_by_target:
                metadata["tags_by_target"] = tags_by_target
            elif "tags_by_target" in metadata:
                metadata.pop("tags_by_target", None)
            metadata["review_history"] = history
            cloned["metadata"] = metadata

        meta_groups = _get_group_ids_from_metadata(metadata)
        if meta_groups:
            sample_groups.setdefault(sid, set()).update(meta_groups)

        updated_examples.append((sid, cloned, metadata))

    # Determine pending SUSPECTED_LABEL rows and pending groups.
    pending_samples: set[str] = set()
    pending_groups: set[str] = set()
    if sample_sets is not None and sample_sets.split == "train":
        for (sid, target_name), member in members_by_key.items():
            if target_name not in target_map:
                continue
            if "SUSPECTED_LABEL" not in member.tags:
                continue
            resolved_dec = decision_map.get((sid, target_name))
            # A SUSPECTED_LABEL is resolved once a human decision is recorded
            # (CONFIRM/RELABEL makes it eligible; INVALID/SUSPECT/IN_REVIEW removes it by trust).
            if resolved_dec is None:
                pending_samples.add(sid)
                pending_groups.update(member.group_ids)
                if sid in sample_groups:
                    pending_groups.update(sample_groups[sid])

    # Determine eligibility for each training example.
    isolated_samples: set[str] = set(pending_samples)
    for sid, ex, metadata in updated_examples:
        if sid in isolated_samples:
            continue
        if sample_groups.get(sid, set()) & pending_groups:
            isolated_samples.add(sid)
            continue
        if not _has_sufficient_inputs(ex, targets, metadata):
            isolated_samples.add(sid)
            continue
        raw_trust = metadata.get("trust_by_target")
        trust_map = raw_trust if isinstance(raw_trust, Mapping) else {}
        eligible = True
        for target in targets:
            gold = ex.get(target.gold_field)
            if gold not in target.labels:
                eligible = False
                break
            trust = _validate_trust(trust_map.get(target.name, TrustStatus.PENDING))
            if trust != TrustStatus.TRUSTED:
                eligible = False
                break
        if not eligible:
            isolated_samples.add(sid)

    # Also disable any contrast groups that became incomplete (any member isolated).
    contrast_group_members: dict[str, set[str]] = {}
    for sid, _ex, metadata in updated_examples:
        for gid in _get_group_ids_from_metadata(metadata):
            contrast_group_members.setdefault(gid, set()).add(sid)
    incomplete_contrast_groups = {
        gid
        for gid, members in contrast_group_members.items()
        if members & isolated_samples
    }
    if incomplete_contrast_groups:
        for gid in incomplete_contrast_groups:
            isolated_samples.update(contrast_group_members[gid])

    next_train = [ex for sid, ex, _meta in updated_examples if sid not in isolated_samples]
    if not next_train:
        raise ValueError("next training split is empty after eligibility filtering")

    next_validation = [_clone_example(ex) for ex in dataset.validation]
    next_test = [_clone_example(ex) for ex in dataset.test] if dataset.test is not None else None

    splits_to_check: dict[str, Sequence[dspy.Example]] = {
        "train": next_train,
        "validation": next_validation,
    }
    if next_test is not None:
        splits_to_check["test"] = next_test
    _validate_cross_split_isolation(splits_to_check, dataset.group_by)

    has_changes = any_decision_applied or had_duplicates or bool(isolated_samples)
    if has_changes and dataset.version is not None and version == dataset.version:
        raise ValueError(
            "version must be updated when review decisions or training membership change"
        )

    return Dataset(
        train=next_train,
        validation=next_validation,
        test=next_test,
        version=version,
        group_by=dataset.group_by,
    )
