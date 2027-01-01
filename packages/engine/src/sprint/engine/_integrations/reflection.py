"""Classification-aware GEPA InstructionProposer with contract injection and evidence filtering."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args, get_origin

import dspy
from dspy.adapters.json_adapter import JSONAdapter
from dspy.teleprompt.gepa import InstructionProposer

from .._contracts import ClassificationTarget
from ..program import is_confidence_field
from ..results import PredictionStatus
from .callbacks import ExecutionErrorTracker, ModuleExecutionMonitor

__all__ = [
    "CLASSIFICATION_GUIDANCE",
    "ClassificationInstructionProposer",
    "ComponentSpec",
    "ReflectionConfig",
    "build_component_contract",
    "build_component_specs",
    "filter_reflective_records",
]

CLASSIFICATION_GUIDANCE = (
    "For reflection only: compare contrasting examples to diagnose missing or conflicting "
    "rules, insufficient evidence, or execution mistakes. "
    "Never include this guidance, diagnostics, or revision steps in new_instruction. "
    "Make minimal targeted edits to classification rules. Preserve the intended semantics of labels and "
    "all constraints not contradicted by evidence. Avoid wholesale rewrites or adding "
    "length for isolated errors. Return the complete instruction in its original language."
)

_FAILURE_STATUSES = frozenset(
    {
        PredictionStatus.FORMAT_ERROR.value,
        PredictionStatus.MISSING_LABEL.value,
        PredictionStatus.INVALID_LABEL.value,
        PredictionStatus.INVALID_OUTPUT.value,
    }
)

_FORBIDDEN_OUTPUT_FIELDS = frozenset(
    {
        "confidence",
        "logprobs",
        "reasoning",
        "thinking",
        "thought",
        "raw_response",
        "output_status",
        "usage",
        "probabilities",
        "margin",
        "signals",
    }
)


@dataclass(frozen=True)
class ReflectionConfig:
    """Configuration for classification reflection guidance."""

    enable_classification_guidance: bool = True
    additional_instructions: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enable_classification_guidance, bool):
            raise TypeError("enable_classification_guidance must be a bool")
        if self.additional_instructions is not None:
            if not isinstance(self.additional_instructions, str):
                raise TypeError("additional_instructions must be a str or None")
            if not self.additional_instructions.strip():
                raise ValueError("additional_instructions must be nonblank when provided")


def normalize_reflection_config(config: Any) -> ReflectionConfig:
    """Normalize None or compatible reflection config objects into ReflectionConfig."""
    if config is None:
        return ReflectionConfig()
    if isinstance(config, ReflectionConfig):
        return config
    if hasattr(config, "enable_classification_guidance") and hasattr(
        config, "additional_instructions"
    ):
        return ReflectionConfig(
            enable_classification_guidance=config.enable_classification_guidance,
            additional_instructions=config.additional_instructions,
        )
    raise TypeError(
        f"Expected ReflectionConfig or None for optimizer.reflection, got {type(config).__name__}"
    )


@dataclass(frozen=True)
class ComponentSpec:
    """Per-predictor reflection filtering and execution contract specification."""

    predictor_name: str
    input_fields: tuple[str, ...]
    has_history_input: bool
    allowed_output_fields: tuple[str, ...]
    legal_labels_by_field: Mapping[str, tuple[str, ...]]
    additional_instructions: str
    forbidden_fields: frozenset[str] = _FORBIDDEN_OUTPUT_FIELDS


def _literal_choices(annotation: Any) -> tuple[str, ...] | None:
    if get_origin(annotation) is Literal:
        args = get_args(annotation)
        if args and all(isinstance(arg, str) for arg in args):
            return tuple(args)
    return None


def _field_description(field_info: Any) -> str | None:
    extra = getattr(field_info, "json_schema_extra", None)
    if isinstance(extra, Mapping):
        desc = extra.get("desc")
        if isinstance(desc, str) and desc.strip() and desc.strip() != "${" + str(extra.get("prefix", "")) + "}":
            return desc.strip()
    desc = getattr(field_info, "description", None)
    if isinstance(desc, str) and desc.strip():
        return desc.strip()
    return None


def build_component_contract(
    predictor_name: str,
    signature: type[dspy.Signature],
    matched_targets: Sequence[ClassificationTarget],
    reflection_config: ReflectionConfig,
) -> tuple[str, dict[str, tuple[str, ...]], tuple[str, ...]]:
    """Build per-component reflection instructions, legal label map, and allowed outputs."""
    target_by_output = {target.prediction_field: target for target in matched_targets}
    legal_labels_by_field: dict[str, tuple[str, ...]] = {}
    allowed_outputs: list[str] = []

    input_parts: list[str] = []
    for name, info in signature.input_fields.items():
        desc = _field_description(info)
        if desc and desc != f"${{{name}}}":
            input_parts.append(f"{name} ({desc})")
        else:
            input_parts.append(name)

    output_parts: list[str] = []
    for name, info in signature.output_fields.items():
        if is_confidence_field(info):
            continue
        target = target_by_output.get(name)
        literal = _literal_choices(getattr(info, "annotation", None))
        if literal is not None:
            legal_labels_by_field[name] = literal
        elif target is not None:
            legal_labels_by_field[name] = target.labels

        if target is not None or name not in _FORBIDDEN_OUTPUT_FIELDS:
            allowed_outputs.append(name)

        if name in legal_labels_by_field:
            choices = ", ".join(legal_labels_by_field[name])
            output_parts.append(f"{name} (one of: {choices})")
        else:
            desc = _field_description(info)
            if desc and desc != f"${{{name}}}":
                output_parts.append(f"{name} ({desc})")
            else:
                output_parts.append(name)

    contract_lines = [
        f"Component: {predictor_name}",
        f"Inputs: {', '.join(input_parts) if input_parts else '(none)'}.",
        f"Outputs in order: {', '.join(output_parts) if output_parts else '(none)'}.",
        "The framework defines fields and serialization. Improve the decision rules.",
        "Do not add output fields or repeat JSON formatting instructions.",
    ]
    contract_text = "\n".join(contract_lines)

    sections: list[str] = []
    if reflection_config.enable_classification_guidance:
        sections.append(CLASSIFICATION_GUIDANCE)
    sections.append(contract_text)
    if reflection_config.additional_instructions is not None:
        sections.append(reflection_config.additional_instructions.strip())

    return "\n\n".join(sections), legal_labels_by_field, tuple(allowed_outputs)


def build_component_specs(
    program: dspy.Module,
    targets: Sequence[ClassificationTarget],
    reflection_config: ReflectionConfig,
) -> dict[str, ComponentSpec]:
    """Construct immutable per-predictor specs from the student program and targets."""
    specs: dict[str, ComponentSpec] = {}
    for name, predictor in program.named_predictors():
        sig = predictor.signature
        output_names = set(sig.output_fields.keys())
        matched_targets = [t for t in targets if t.prediction_field in output_names]
        has_history = any(
            getattr(info, "annotation", None) is dspy.History
            for info in sig.input_fields.values()
        )
        additional, legal_labels, allowed_outputs = build_component_contract(
            predictor_name=name,
            signature=sig,
            matched_targets=matched_targets,
            reflection_config=reflection_config,
        )
        specs[name] = ComponentSpec(
            predictor_name=name,
            input_fields=tuple(sig.input_fields.keys()),
            has_history_input=has_history,
            allowed_output_fields=allowed_outputs,
            legal_labels_by_field=legal_labels,
            additional_instructions=additional,
            forbidden_fields=_FORBIDDEN_OUTPUT_FIELDS.union(
                key for key, info in sig.output_fields.items() if is_confidence_field(info)
            ),
        )
    return specs


def _normalize_status(raw_status: Any) -> str:
    if isinstance(raw_status, PredictionStatus):
        return raw_status.value
    if isinstance(raw_status, str):
        return raw_status
    raise ValueError(f"invalid output_status type: {type(raw_status).__name__}")


def _filter_nested(value: Any, forbidden: frozenset[str]) -> Any:
    """Recursively strip forbidden diagnostic keys while preserving dspy.Type values."""
    if isinstance(value, dspy.Type):
        return value
    if isinstance(value, Mapping):
        return {
            k: _filter_nested(v, forbidden)
            for k, v in value.items()
            if not (isinstance(k, str) and k in forbidden)
        }
    if isinstance(value, list):
        return [_filter_nested(item, forbidden) for item in value]
    if isinstance(value, tuple):
        return tuple(_filter_nested(item, forbidden) for item in value)
    return value


def _project_generated_outputs(spec: ComponentSpec, outputs: Any) -> dict[str, Any]:
    if not isinstance(outputs, Mapping):
        raise ValueError("expected normalized predictor output mapping")  # noqa: TRY004

    has_explicit_status = "output_status" in outputs
    status = _normalize_status(outputs["output_status"]) if has_explicit_status else PredictionStatus.VALID.value

    if status in _FAILURE_STATUSES:
        return {"status": status}
    if status != PredictionStatus.VALID.value:
        raise ValueError(f"unknown predictor output_status: {status!r}")

    # Validate legal label values for any target/literal fields declared on this predictor.
    for field_name, legal_values in spec.legal_labels_by_field.items():
        value = outputs.get(field_name)
        if value is None:
            if has_explicit_status:
                raise ValueError(
                    f"inconsistent predictor output for {spec.predictor_name!r}: "
                    f"status is VALID but {field_name!r} is missing"
                )
            return {"status": PredictionStatus.MISSING_LABEL.value}
        if value not in legal_values:
            if has_explicit_status:
                raise ValueError(
                    f"inconsistent predictor output for {spec.predictor_name!r}: "
                    f"status is VALID but {field_name!r}={value!r} is not in {legal_values!r}"
                )
            return {"status": PredictionStatus.INVALID_LABEL.value}

    projected: dict[str, Any] = {}
    for field_name in spec.allowed_output_fields:
        if field_name in outputs:
            projected[field_name] = _filter_nested(outputs[field_name], spec.forbidden_fields)
    return projected


def filter_reflective_records(
    spec: ComponentSpec,
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Filter and validate a copy of reflective examples before sending to the reflection LM.

    Preserves structured dspy.Type inputs (such as dspy.Image) and never mutates the
    input records.
    """
    allowed_inputs = list(spec.input_fields)
    if spec.has_history_input and "Context" not in allowed_inputs:
        allowed_inputs.append("Context")

    filtered: list[dict[str, Any]] = []
    for row in records:
        if not isinstance(row, Mapping):
            raise ValueError("reflective record must be a mapping")  # noqa: TRY004
        raw_inputs = row.get("Inputs")
        if not isinstance(raw_inputs, Mapping):
            raise ValueError("reflective record Inputs must be a mapping")  # noqa: TRY004
        raw_outputs = row.get("Generated Outputs")
        raw_feedback = row.get("Feedback")
        if not isinstance(raw_feedback, str) or not raw_feedback.strip():
            raise ValueError("reflective record Feedback must be a nonblank string")

        projected_inputs = {
            k: _filter_nested(raw_inputs[k], spec.forbidden_fields)
            for k in allowed_inputs if k in raw_inputs
        }
        projected_outputs = _project_generated_outputs(spec, raw_outputs)
        filtered.append(
            {
                "Inputs": projected_inputs,
                "Generated Outputs": projected_outputs,
                "Feedback": raw_feedback,
            }
        )
    return filtered


class ClassificationInstructionProposer(InstructionProposer):
    """Official InstructionProposer subclass with per-component contracts, filtering, and error guard.

    Inheriting from dspy.teleprompt.gepa.InstructionProposer preserves DSPy's structured
    value path (e.g. dspy.Image). Each component delegates to its own immutable
    InstructionProposer instance so shared additional_instructions are never mutated.
    """

    def __init__(
        self,
        component_specs: Mapping[str, ComponentSpec],
        *,
        error_tracker: ExecutionErrorTracker,
        check_cancelled: Callable[[], None] | None = None,
        module_monitor: ModuleExecutionMonitor | None = None,
        adapter: dspy.Adapter | None = None,
        is_budget_exhausted: Callable[[BaseException], bool] | None = None,
        on_budget_exhausted: Callable[[Exception], None] | None = None,
    ) -> None:
        proposer_adapter = adapter if adapter is not None else JSONAdapter()
        super().__init__(adapter=proposer_adapter)
        self._specs: dict[str, ComponentSpec] = dict(component_specs)
        self._errors = error_tracker
        self._check_cancelled = check_cancelled
        self._module_monitor = module_monitor
        self._is_budget_exhausted = is_budget_exhausted
        self._on_budget_exhausted = on_budget_exhausted
        self._delegates: dict[str, InstructionProposer] = {
            name: InstructionProposer(
                additional_instructions=spec.additional_instructions,
                adapter=proposer_adapter,
            )
            for name, spec in self._specs.items()
        }

    def _check_guards(self) -> None:
        # Fatal errors re-raise immediately to stop GEPA's _propose_texts_batch_safe from
        # invoking the reflection LM a second time after a batch failure.
        if self._errors.has_error:
            raise self._errors.first  # type: ignore[misc]
        if self._errors.is_cancelled:
            raise self._errors.cancel_error  # type: ignore[misc]
        if self._check_cancelled is not None:
            try:
                self._check_cancelled()
            except Exception as exc:
                self._errors.record_cancellation(exc)
                raise

    def __call__(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]:
        self._check_guards()

        results: dict[str, str] = {}
        try:
            for name in components_to_update:
                self._check_guards()

                if name not in self._specs:
                    raise KeyError(f"Unknown component requested for reflection: {name!r}")
                if name not in candidate or name not in reflective_dataset:
                    continue

                raw_rows = reflective_dataset[name]
                if not raw_rows:
                    continue

                spec = self._specs[name]
                filtered_rows = filter_reflective_records(spec, raw_rows)
                if not filtered_rows:
                    continue

                delegate = self._delegates[name]
                if self._module_monitor is not None:
                    with self._module_monitor.suspend_for_reflection():
                        proposed = delegate(
                            {name: candidate[name]},
                            {name: filtered_rows},
                            [name],
                        )
                else:
                    proposed = delegate(
                        {name: candidate[name]},
                        {name: filtered_rows},
                        [name],
                    )

                if name not in proposed or not isinstance(proposed[name], str) or not proposed[name].strip():
                    raise ValueError(
                        f"Reflection LM returned an empty or missing instruction for component {name!r}"
                    )
                results[name] = proposed[name].strip()
        except Exception as exc:
            if self._errors.is_cancelled and exc is self._errors.cancel_error:
                raise
            # Check if this exception came from cancellation inside reflection LM.
            if self._check_cancelled is not None:
                try:
                    self._check_cancelled()
                except Exception as cancel_exc:
                    if type(exc) is type(cancel_exc) or exc is cancel_exc:
                        self._errors.record_cancellation(exc)
                        raise
            if (
                not self._errors.has_error
                and not self._errors.is_cancelled
                and self._is_budget_exhausted is not None
                and self._is_budget_exhausted(exc)
            ):
                if self._on_budget_exhausted is not None:
                    self._on_budget_exhausted(exc)
                raise
            self._errors.record(exc, code="PROPOSAL", source="reflection")
            raise

        return results
