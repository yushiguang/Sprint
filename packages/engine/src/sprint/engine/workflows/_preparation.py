"""Read-only checks shared by Plan construction and managed execution."""

from __future__ import annotations

from collections.abc import Sequence

import dspy

from .._contracts import (
    ClassificationTarget,
    EvaluationDataset,
    EvaluationPolicy,
    _validate_predictor_options,
)
from .._evaluation import DatasetEvaluator
from .._persistence import (
    Codec,
    Repository,
    encode_object_envelope,
    encode_root_envelope,
    resolve_commit,
)
from ..results import PredictionInput
from ..storage import CommitConflictError, TaskStorage


def snapshot[T](value: T) -> T:
    """Detach caller-owned data and revalidate nested value contracts, without storage I/O."""
    codec = Codec()
    return codec.decode(codec.encode(value))


def validate_program_options(program: dspy.Module) -> None:
    for _, predictor in program.named_predictors():
        _validate_predictor_options(predictor.config)


def validate_replay_inputs(
    dataset: EvaluationDataset,
    targets: Sequence[ClassificationTarget],
    evaluation: EvaluationPolicy,
    predictions: Sequence[PredictionInput],
) -> None:
    evaluator = DatasetEvaluator(targets, evaluation)
    _, by_id = evaluator._validate_dataset(dataset)
    evaluator._validate_replay_predictions(predictions, by_id)


def validate_publication(
    storage: TaskStorage,
    repo: Repository,
    commit_id: str,
    entries: Sequence[tuple[str, str, object]],
    *,
    definition: object | None = None,
) -> None:
    """Predict immutable references without staging, including exact commit redelivery."""
    if type(commit_id) is not str or not commit_id.strip():
        raise ValueError("commit_id must be a nonblank string")
    root = repo.root.copy()
    for section, key, value in entries:
        ref, _ = encode_object_envelope(repo.task_id, value)
        existing = root.get(section, {}).get(key)
        if existing is not None and existing != ref:
            raise CommitConflictError(repo.task_id, key, f"Conflicting {section} ref {key!r}")
        root[section] = {**root.get(section, {}), key: ref}
    if definition is not None:
        root["definition"], _ = encode_object_envelope(repo.task_id, definition)

    revision = resolve_commit(
        storage,
        repo.task_id,
        commit_id,
        expected_root_bytes=encode_root_envelope(repo.task_id, root),
    )
    if revision is not None and revision != repo.revision + 1:
        raise CommitConflictError(repo.task_id, commit_id, "Commit belongs to another revision")
