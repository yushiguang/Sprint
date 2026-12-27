"""Feedback providers and contrast retrieval for GEPA reflection."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import dspy

from ._contracts import ClassificationTarget
from .results import PredictionRecord, PredictionStatus

try:
    from .data import ContrastGroup, ContrastLibrary
except ImportError:  # pragma: no cover - decoupled fallback while sibling modules evolve

    @dataclass(frozen=True)
    class ContrastGroup:  # type: ignore[no-redef]
        """Group of contrasting examples illustrating a label boundary for one target."""

        group_id: str
        target: str
        examples: list[dspy.Example] | tuple[dspy.Example, ...]
        source: Literal["train", "derived", "synthetic"] = "train"
        explanation: str | None = None
        tags: tuple[str, ...] = ()

        def __post_init__(self) -> None:
            if not isinstance(self.group_id, str) or not self.group_id.strip():
                raise ValueError("ContrastGroup.group_id must be a nonblank string")
            if not isinstance(self.target, str) or not self.target.strip():
                raise ValueError("ContrastGroup.target must be a nonblank string")
            if self.source not in ("train", "derived", "synthetic"):
                raise ValueError(f"Invalid ContrastGroup.source: {self.source!r}")
            if not isinstance(self.examples, (list, tuple)) or not self.examples:
                raise ValueError("ContrastGroup.examples must be nonempty")

    @dataclass(frozen=True)
    class ContrastLibrary:  # type: ignore[no-redef]
        """Independent contrast library consulted only during reflection feedback."""

        groups: list[ContrastGroup] | tuple[ContrastGroup, ...]
        version: str | None = None

        def __post_init__(self) -> None:
            if not isinstance(self.groups, (list, tuple)):
                raise TypeError("ContrastLibrary.groups must be a list or tuple")

__all__ = [
    "AnnotationFeedback",
    "ClassificationFeedback",
    "CompositeFeedback",
    "ContrastFeedback",
    "ContrastGroup",
    "ContrastLibrary",
    "ContrastRetriever",
    "ErrorCostFeedback",
    "FeedbackContext",
    "FeedbackProvider",
    "LabelPairRetriever",
    "annotation_feedback",
    "cost_feedback",
]

def _is_nonblank_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _get_field(obj: Any, field_name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(field_name)
    getter = getattr(obj, "get", None)
    if callable(getter):
        try:
            return getter(field_name)
        except TypeError:
            pass
    return getattr(obj, field_name, None)


def _format_score(value: float) -> str:
    return f"{round(float(value), 12):g}"


@dataclass(frozen=True)
class FeedbackContext:
    """Context passed to FeedbackProvider callables during reflection."""

    example: dspy.Example
    prediction: dspy.Prediction | None
    targets: tuple[ClassificationTarget, ...]
    record: PredictionRecord
    predictor_name: str
    trace: list[Any] | None = None
    predictor_trace: list[Any] | None = None
    contrast_library: ContrastLibrary | None = None

    @property
    def scoring_result(self) -> PredictionRecord:
        return self.record


@runtime_checkable
class FeedbackProvider(Protocol):
    """Protocol for pure, deterministic reflection feedback providers."""

    def __call__(self, context: FeedbackContext) -> str | None: ...


@runtime_checkable
class ContrastRetriever(Protocol):
    """Protocol for retrieving relevant ContrastGroups for a misclassified target."""

    def retrieve(
        self,
        example: dspy.Example,
        prediction: dspy.Prediction | None,
        target: ClassificationTarget,
        library: ContrastLibrary,
    ) -> Sequence[ContrastGroup]: ...


class ClassificationFeedback:
    """Default L1 feedback: correctness, target, expected vs predicted labels, and score."""

    def __call__(self, context: FeedbackContext) -> str | None:
        record = context.record
        targets = context.targets

        if record.status != PredictionStatus.VALID:
            lines = [f"Result: Output failure ({record.status.value})"]
            for target in targets:
                gold = record.gold.get(target.name)
                pred = record.predicted.get(target.name)
                lines.append(f"Target: {target.name}")
                lines.append(
                    f"Expected: {gold}; predicted: {pred}; "
                    f"score: {_format_score(record.target_scores.get(target.name, 0.0))}/1.0"
                )
            if len(targets) != 1:
                lines.append(f"Overall score: {_format_score(record.score)}/1.0")
            return "\n".join(lines)

        all_correct = bool(targets) and all(
            record.gold.get(target.name) == record.predicted.get(target.name)
            for target in targets
        )
        lines = ["Result: Correct" if all_correct else "Result: Incorrect"]
        for target in targets:
            gold = record.gold.get(target.name)
            pred = record.predicted.get(target.name)
            t_score = record.target_scores.get(target.name, record.score)
            lines.append(f"Target: {target.name}")
            lines.append(
                f"Expected: {gold}; predicted: {pred}; score: {_format_score(t_score)}/1.0"
            )
        if len(targets) > 1:
            lines.append(f"Overall score: {_format_score(record.score)}/1.0")
        return "\n".join(lines)


def annotation_feedback(context: FeedbackContext) -> str | None:
    """Extract confirmed human annotation rationale from example metadata when present."""
    metadata = _get_field(context.example, "metadata")
    if not isinstance(metadata, Mapping):
        return None
    reason = metadata.get("annotation_reason")
    if not isinstance(reason, str) or not reason.strip():
        return None
    return f"Annotation rationale: {reason.strip()}"


class AnnotationFeedback:
    """L2 feedback: includes confirmed human annotation rationale when present."""

    def __call__(self, context: FeedbackContext) -> str | None:
        return annotation_feedback(context)


def cost_feedback(
    matrix: Mapping[str, Mapping[str, float]] | None,
    gold: str | None,
    pred: str | None,
    *,
    valid: bool = True,
) -> str | None:
    """Format local directional loss comparison for a single misclassified label pair."""
    if not valid or matrix is None or gold is None or pred is None or gold == pred:
        return None
    gold_row = matrix.get(gold)
    pred_row = matrix.get(pred)
    if not isinstance(gold_row, Mapping) or not isinstance(pred_row, Mapping):
        return None
    if pred not in gold_row or gold not in pred_row:
        return None
    loss = round(1.0 - float(gold_row[pred]), 12)
    reverse = round(1.0 - float(pred_row[gold]), 12)
    if not (math.isfinite(loss) and math.isfinite(reverse)):
        return None
    if math.isclose(loss, reverse, rel_tol=1e-12, abs_tol=1e-12):
        return None
    return f"Target loss: {gold} → {pred}: {loss:g}; {pred} → {gold}: {reverse:g}."


class ErrorCostFeedback:
    """Optional feedback describing local asymmetric error cost for a misclassified pair.

    Accepts either a single label-by-label score matrix (for single-target tasks) or
    a mapping of ``target_name -> score_matrix``. Never emits the full matrix or
    objectives.
    """

    def __init__(
        self,
        matrix: Mapping[str, Mapping[str, float]] | None = None,
        *,
        matrices_by_target: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
    ) -> None:
        if matrix is not None and matrices_by_target is not None:
            raise ValueError("Provide either matrix or matrices_by_target, not both")
        self._matrix = matrix
        self._matrices_by_target = matrices_by_target

    def __call__(self, context: FeedbackContext) -> str | None:
        record = context.record
        if record.status != PredictionStatus.VALID:
            return None
        lines: list[str] = []
        for target in context.targets:
            if self._matrices_by_target is not None:
                target_matrix = self._matrices_by_target.get(target.name)
            elif self._matrix is not None and len(context.targets) == 1:
                target_matrix = self._matrix
            else:
                target_matrix = None
            line = cost_feedback(
                target_matrix,
                record.gold.get(target.name),
                record.predicted.get(target.name),
                valid=True,
            )
            if line:
                if len(context.targets) > 1:
                    lines.append(f"{target.name}: {line}")
                else:
                    lines.append(line)
        return "\n".join(lines) if lines else None


class LabelPairRetriever:
    """Retrieve contrast groups containing both the gold and predicted labels for a target."""

    def __init__(self, *, max_groups: int = 2) -> None:
        if type(max_groups) is not int or max_groups < 1:
            raise ValueError("max_groups must be a positive integer")
        self.max_groups = max_groups

    def retrieve(
        self,
        example: dspy.Example,
        prediction: dspy.Prediction | None,
        target: ClassificationTarget,
        library: ContrastLibrary,
    ) -> list[ContrastGroup]:
        gold = _get_field(example, target.gold_field)
        pred = _get_field(prediction, target.prediction_field)
        if gold not in target.labels or pred not in target.labels or gold == pred:
            return []

        matched: list[ContrastGroup] = []
        for group in library.groups:
            if group.target != target.name:
                continue
            labels_in_group = {_get_field(ex, target.gold_field) for ex in group.examples}
            if gold in labels_in_group and pred in labels_in_group:
                matched.append(group)
                if len(matched) >= self.max_groups:
                    break
        return matched


def _truncate_text(text: str, max_chars: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 3].rstrip() + "..."


def _render_contrast_example(
    example: dspy.Example,
    gold_field: str,
    max_text_chars: int,
) -> str:
    inputs = example.inputs()
    parts: list[str] = []
    if inputs:
        for key, value in inputs.items():
            if isinstance(value, dspy.Type):
                rendered = f"<{type(value).__name__}>"
            elif isinstance(value, str):
                rendered = _truncate_text(value, max_text_chars) if value.strip() else "<empty>"
            elif value is None:
                rendered = "<none>"
            else:
                rendered = _truncate_text(str(value), max_text_chars)
            parts.append(f"{key}={rendered}")
    body = " / ".join(parts) if parts else "<example>"
    label = _get_field(example, gold_field)
    return f"  {body} → {label}"


class ContrastFeedback:
    """L4 feedback: appends relevant contrast groups and boundary explanations."""

    def __init__(
        self,
        retriever: ContrastRetriever | None = None,
        *,
        max_examples_per_group: int = 3,
        max_text_chars: int = 300,
    ) -> None:
        if type(max_examples_per_group) is not int or max_examples_per_group < 1:
            raise ValueError("max_examples_per_group must be a positive integer")
        if type(max_text_chars) is not int or max_text_chars < 1:
            raise ValueError("max_text_chars must be a positive integer")
        self.retriever: ContrastRetriever = (
            retriever if retriever is not None else LabelPairRetriever(max_groups=2)
        )
        self.max_examples_per_group = max_examples_per_group
        self.max_text_chars = max_text_chars

    def __call__(self, context: FeedbackContext) -> str | None:
        record = context.record
        if record.status != PredictionStatus.VALID or context.contrast_library is None:
            return None

        sections: list[str] = []
        seen_group_ids: set[str] = set()

        for target in context.targets:
            gold = record.gold.get(target.name)
            pred = record.predicted.get(target.name)
            if gold not in target.labels or pred not in target.labels or gold == pred:
                continue

            groups = self.retriever.retrieve(
                context.example, context.prediction, target, context.contrast_library
            )
            for group in groups:
                if group.group_id in seen_group_ids:
                    continue
                seen_group_ids.add(group.group_id)

                selected = self._select_examples(group.examples, target.gold_field, gold, pred)
                lines = [f"Contrast ({group.group_id}):"]
                for ex in selected:
                    lines.append(
                        _render_contrast_example(ex, target.gold_field, self.max_text_chars)
                    )
                if group.explanation and group.explanation.strip():
                    lines.append(f"Boundary: {group.explanation.strip()}")
                sections.append("\n".join(lines))

        return "\n\n".join(sections) if sections else None

    def _select_examples(
        self,
        examples: Sequence[dspy.Example],
        gold_field: str,
        gold: str,
        pred: str,
    ) -> list[dspy.Example]:
        # Prioritize one example for gold and one for pred so both sides of the boundary appear.
        chosen: list[dspy.Example] = []
        chosen_indices: set[int] = set()
        for wanted in (gold, pred):
            for idx, ex in enumerate(examples):
                if idx not in chosen_indices and _get_field(ex, gold_field) == wanted:
                    chosen.append(ex)
                    chosen_indices.add(idx)
                    break
        for idx, ex in enumerate(examples):
            if len(chosen) >= self.max_examples_per_group:
                break
            if idx not in chosen_indices:
                chosen.append(ex)
                chosen_indices.add(idx)
        return chosen[: self.max_examples_per_group]


class CompositeFeedback:
    """Composes multiple FeedbackProviders in fixed order, omitting empty segments."""

    def __init__(self, providers: Sequence[FeedbackProvider]) -> None:
        provider_tuple = tuple(providers)
        for provider in provider_tuple:
            if not callable(provider):
                raise TypeError("All feedback providers must be callable")
        self.providers = provider_tuple

    def __call__(self, context: FeedbackContext) -> str | None:
        parts: list[str] = []
        for provider in self.providers:
            text = provider(context)
            if text is not None:
                if not isinstance(text, str):
                    raise TypeError(
                        f"FeedbackProvider must return str or None, got {type(text).__name__}"
                    )
                stripped = text.strip()
                if stripped:
                    parts.append(stripped)
        return "\n\n".join(parts) if parts else None
