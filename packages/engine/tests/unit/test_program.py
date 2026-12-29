"""Unit tests for program specification, builder, custom validation and controlled JSON adapter."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Literal

import dspy
import pytest
from dspy.teleprompt.gepa import InstructionProposer
from dspy.utils import DummyLM
from dspy.utils.exceptions import AdapterParseError

from sprint.engine._contracts import ClassificationTarget
from sprint.engine.program import (
    RESERVED_OUTPUT_STATUS_FIELD,
    ClassificationJSONAdapter,
    ClassificationProgramBuilder,
    ClassificationProgramSpec,
    InputSpec,
    ProgramContractError,
    _RawScriptedLM,
    build_classification_program,
    describe_predictor_contract,
    id_to_type,
    probe_program_error_propagation,
    type_to_id,
    validate_program_inputs,
    validate_program_structure,
)
from sprint.engine.results import PredictionStatus


def _target() -> ClassificationTarget:
    return ClassificationTarget("completeness", ("A", "B", "C"))


class SafeTwoStep(dspy.Module):
    """Custom two-step classifier that propagates upstream failures without leaking synopsis to step 1."""

    def __init__(self) -> None:
        super().__init__()
        self.standalone = dspy.Predict(
            dspy.Signature(
                {
                    "review": (str, dspy.InputField(desc="Reader review")),
                    "is_complete": (bool, dspy.OutputField()),
                },
                instructions="Judge whether review is self-contained.",
            )
        )
        self.repair = dspy.Predict(
            dspy.Signature(
                {
                    "review": (str, dspy.InputField(desc="Reader review")),
                    "synopsis": (str, dspy.InputField(desc="Context synopsis")),
                    "label": (Literal[("A", "B", "C")], dspy.OutputField()),
                },
                instructions="Choose B if synopsis uniquely resolves ambiguity else C.",
            )
        )

    def forward(self, review: str, synopsis: str) -> dspy.Prediction:
        first = self.standalone(review=review)
        if first.get(RESERVED_OUTPUT_STATUS_FIELD) != PredictionStatus.VALID.value:
            return dspy.Prediction(
                label=None,
                output_status=first.get(RESERVED_OUTPUT_STATUS_FIELD, PredictionStatus.INVALID_OUTPUT.value),
            )
        if first.is_complete:
            return dspy.Prediction(label="A", output_status=PredictionStatus.VALID.value)
        return self.repair(review=review, synopsis=synopsis)


class UnsafeTwoStep(SafeTwoStep):
    """Bad custom module that treats upstream failure (is_complete=None) as False."""

    def forward(self, review: str, synopsis: str) -> dspy.Prediction:
        first = self.standalone(review=review)
        if first.is_complete:
            return dspy.Prediction(label="A", output_status=PredictionStatus.VALID.value)
        return dspy.Prediction(label="B", output_status=PredictionStatus.VALID.value)


def test_input_spec_and_type_ids() -> None:
    for dtype, expected_id in (
        (str, "str"),
        (int, "int"),
        (float, "float"),
        (bool, "bool"),
        (dspy.Image, "dspy.Image"),
        (str | None, "str|None"),
        (float | None, "float|None"),
    ):
        tid = type_to_id(dtype)
        assert tid == expected_id
        assert id_to_type(tid) == dtype

    assert id_to_type("Literal", allowed_values=("A", "B")) == Literal[("A", "B")]

    with pytest.raises(ProgramContractError):
        InputSpec("output_status", str)
    with pytest.raises(ProgramContractError):
        InputSpec("sample_id", str)
    with pytest.raises(ProgramContractError):
        InputSpec("not valid", str)
    with pytest.raises(ProgramContractError):
        InputSpec("payload", dict)


def test_classification_program_spec_validation() -> None:
    target = _target()
    inputs = (InputSpec("review", str, "Reader text"), InputSpec("synopsis", str, "Optional context"))

    # Rationale instructions forbidden when rationale output is disabled
    with pytest.raises(ProgramContractError):
        ClassificationProgramSpec(
            instructions="Classify.",
            inputs=inputs,
            target=target,
            enable_rationale_output=False,
            rationale_instructions="Explain briefly.",
        )

    # Duplicate input names
    with pytest.raises(ProgramContractError):
        ClassificationProgramSpec(
            instructions="Classify.",
            inputs=(InputSpec("review", str), InputSpec("review", str)),
            target=target,
        )

    # Input/output collision
    with pytest.raises(ProgramContractError):
        ClassificationProgramSpec(
            instructions="Classify.",
            inputs=(InputSpec("label", str),),
            target=target,
        )

    # Output/output collision
    with pytest.raises(ProgramContractError):
        ClassificationProgramSpec(
            instructions="Classify.",
            inputs=inputs,
            target=ClassificationTarget("t", ("A", "B"), prediction_field="rationale"),
            enable_rationale_output=True,
        )


def test_builder_dynamic_signature_and_ordering() -> None:
    target = _target()
    spec = ClassificationProgramSpec(
        instructions="A self-contained; B uniquely resolved; C ambiguous.",
        inputs=(
            InputSpec("review", str, "Reader review"),
            InputSpec("synopsis", str, "Booklist synopsis"),
            InputSpec("cover", dspy.Image | None, "Optional cover image"),
        ),
        target=target,
        enable_rationale_output=True,
        rationale_instructions="Cite one decisive piece of evidence.",
        enable_confidence_output=True,
    )
    program = build_classification_program(spec, temperature=0.2)
    assert isinstance(program, dspy.Predict)
    assert [name for name, _ in program.named_predictors()] == ["self"]
    assert tuple(program.signature.input_fields.keys()) == ("review", "synopsis", "cover")
    assert tuple(program.signature.output_fields.keys()) == ("rationale", "label", "confidence")
    assert program.config == {"temperature": 0.2}

    prompt = dspy.JSONAdapter().format(
        program.signature, [], {"review": "Great translation.", "synopsis": "", "cover": None}
    )
    assert "Cite one decisive piece of evidence." in prompt.system

    contract_note = describe_predictor_contract(program.signature, targets=(target,))
    assert "Outputs in order:" in contract_note
    assert "label (one of: A, B, C)" in contract_note

    # Credentials rejected in predict_config
    with pytest.raises(ProgramContractError):
        ClassificationProgramBuilder.build(spec, api_key="sk-secret")


@pytest.mark.parametrize("score", ["confidence", "custom_score"])
def test_strict_response_schema_does_not_expose_parser_defaults(score):
    target = _target()
    program = build_classification_program(ClassificationProgramSpec(
        instructions="Choose a label.", inputs=(InputSpec("review", str),), target=target,
        enable_rationale_output=True, enable_confidence_output=True, confidence_field=score,
    ))
    adapter = ClassificationJSONAdapter.for_program(program, (target,))
    kwargs = {}
    lm = SimpleNamespace(supported_params=["response_format"], supports_response_schema=True)
    adapter._prepare_response_format(lm, kwargs, program.signature)
    schema = kwargs["response_format"].model_json_schema()
    assert schema["required"] == ["rationale", "label", score]
    assert schema["additionalProperties"] is False
    props = schema["properties"]
    assert all("default" not in field for field in props.values())
    assert props["rationale"]["type"] == "string"
    assert props["label"]["enum"] == ["A", "B", "C"]
    assert props[score]["anyOf"] == [{"type": "number"}, {"type": "null"}]
    for raw in ('{"label":"A"}', f'{{"label":"A","{score}":2}}'):
        parsed = adapter.parse(program.signature, raw)
        assert parsed["label"] == "A" and parsed["rationale"] == "" and parsed[score] is None


def test_controlled_adapter_normalizes_all_failure_modes_and_auxiliary_fields() -> None:
    target = _target()
    spec = ClassificationProgramSpec(
        instructions="Classify review.",
        inputs=(InputSpec("review", str), InputSpec("synopsis", str)),
        target=target,
        enable_rationale_output=True,
        enable_confidence_output=True,
    )
    program = ClassificationProgramBuilder.build(spec)
    adapter = ClassificationJSONAdapter.for_program(program, (target,))

    cases = [
        # Empty response (DSPy skips parse() on empty response!)
        ("", PredictionStatus.FORMAT_ERROR.value, None, None, None),
        # Non-JSON
        ("definitely not json", PredictionStatus.FORMAT_ERROR.value, None, None, None),
        # JSON array instead of object
        ('["A"]', PredictionStatus.FORMAT_ERROR.value, None, None, None),
        # Missing label
        ('{"rationale": "short"}', PredictionStatus.MISSING_LABEL.value, None, "short", None),
        # Null label
        ('{"label": null}', PredictionStatus.MISSING_LABEL.value, None, "", None),
        # Out-of-enum label
        ('{"label": "D", "rationale": "bad"}', PredictionStatus.INVALID_LABEL.value, None, "bad", None),
        # Wrong label type
        ('{"label": 123}', PredictionStatus.INVALID_LABEL.value, None, "", None),
        # Model spoofing output_status ignored in both directions
        (
            '{"label": "A", "output_status": "FORMAT_ERROR"}',
            PredictionStatus.VALID.value,
            "A",
            "",
            None,
        ),
        (
            '{"label": "Z", "output_status": "VALID"}',
            PredictionStatus.INVALID_LABEL.value,
            None,
            "",
            None,
        ),
        # Invalid auxiliary rationale & confidence discarded without invalidating valid label
        (
            '{"label": "B", "rationale": ["not", "str"], "confidence": 1.5}',
            PredictionStatus.VALID.value,
            "B",
            "",
            None,
        ),
        (
            '{"label": "C", "rationale": "ok", "confidence": "high"}',
            PredictionStatus.VALID.value,
            "C",
            "ok",
            None,
        ),
        (
            '{"label": "A", "rationale": "clear", "confidence": true}',
            PredictionStatus.VALID.value,
            "A",
            "clear",
            None,
        ),
        # Fully valid
        (
            '{"label": "A", "rationale": "mentions title", "confidence": 0.85}',
            PredictionStatus.VALID.value,
            "A",
            "mentions title",
            0.85,
        ),
    ]

    for raw_text, expected_status, expected_label, expected_rat, expected_conf in cases:
        lm = _RawScriptedLM([raw_text])
        trace: list[object] = []
        with dspy.context(lm=lm, adapter=adapter, trace=trace, disable_history=True):
            pred = program(review="The translation is great.", synopsis="")
        assert pred.output_status == expected_status, raw_text
        assert pred.label == expected_label, raw_text
        assert pred.rationale == expected_rat, raw_text
        assert pred.confidence == expected_conf, raw_text
        assert len(trace) == 1

    # Auxiliary diagnostics recorded for bad rationale and bad confidence values
    diag_fields = [d.field_name for d in adapter.diagnostics]
    assert "rationale" in diag_fields
    assert "confidence" in diag_fields


def test_controlled_adapter_priority_and_unregistered_proposer_passthrough() -> None:
    t1 = ClassificationTarget("t1", ("A", "B"), gold_field="g1", prediction_field="p1")
    t2 = ClassificationTarget("t2", ("X", "Y"), gold_field="g2", prediction_field="p2")
    sig = dspy.Signature(
        {
            "text": (str, dspy.InputField()),
            "p1": (Literal[("A", "B")], dspy.OutputField()),
            "p2": (Literal[("X", "Y")], dspy.OutputField()),
            "score_flag": (bool, dspy.OutputField()),
        }
    )
    program = dspy.Predict(sig)
    adapter = ClassificationJSONAdapter.for_program(program, (t1, t2))

    # Missing p1 + invalid p2 + bad score_flag -> MISSING_LABEL wins over INVALID_LABEL & INVALID_OUTPUT
    lm = _RawScriptedLM(['{"p2": "BAD", "score_flag": "nope"}'])
    with dspy.context(lm=lm, adapter=adapter, disable_history=True):
        pred = program(text="hello")
    assert pred.output_status == PredictionStatus.MISSING_LABEL.value
    assert pred.p1 is None and pred.p2 is None and pred.score_flag is None

    # Invalid p2 + bad score_flag -> INVALID_LABEL wins over INVALID_OUTPUT
    lm = _RawScriptedLM(['{"p1": "A", "p2": "BAD", "score_flag": "nope"}'])
    with dspy.context(lm=lm, adapter=adapter, disable_history=True):
        pred = program(text="hello")
    assert pred.output_status == PredictionStatus.INVALID_LABEL.value
    assert pred.p1 == "A" and pred.p2 is None and pred.score_flag is None

    # Only bad score_flag -> INVALID_OUTPUT
    lm = _RawScriptedLM(['{"p1": "A", "p2": "X", "score_flag": "nope"}'])
    with dspy.context(lm=lm, adapter=adapter, disable_history=True):
        pred = program(text="hello")
    assert pred.output_status == PredictionStatus.INVALID_OUTPUT.value

    # Unregistered proposer signature MUST NOT be swallowed as FORMAT_ERROR
    proposer_sig = dspy.Signature(
        {"current_instruction": (str, dspy.InputField()), "new_instruction": (str, dspy.OutputField())}
    )
    with pytest.raises(AdapterParseError):
        adapter.parse(proposer_sig, "not json at all")


def test_gepa_child_denominator_preserved_with_controlled_adapter() -> None:
    """Reproduces adapter-tests.mdx: invalid child output preserves denominator and enters feedback."""
    target = ClassificationTarget("completeness", ("A", "B"))
    spec = ClassificationProgramSpec(
        instructions="Classify text.",
        inputs=(InputSpec("text", str),),
        target=target,
    )
    program = ClassificationProgramBuilder.build(spec)
    adapter = ClassificationJSONAdapter.for_program(program, (target,))

    feedback_statuses: list[str] = []

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        valid = pred.get("output_status") == PredictionStatus.VALID.value and pred.label in ("A", "B")
        score = float(valid and gold.label == pred.label)
        if pred_name is not None:
            feedback_statuses.append(pred.get("output_status", "MISSING"))
            return dspy.Prediction(score=score, feedback=f"Expected {gold.label}")
        values = {"valid": float(valid)}
        if gold.label == "A":
            values["recall_A"] = score
        return dspy.Prediction(score=score, objective_scores=values, feedback=None)

    def row(text: str, label: str) -> dspy.Example:
        return dspy.Example(text=text, label=label).with_inputs("text")

    opt = dspy.GEPA(
        metric=metric,
        num_threads=1,
        seed=42,
        use_merge=False,
        track_stats=True,
        reflection_lm=DummyLM([{"new_instruction": "Check the evidence carefully."}]),
        instruction_proposer=InstructionProposer(),
        max_metric_calls=6,
        reflection_minibatch_size=1,
        gepa_kwargs={"frontier_type": "objective", "cache_evaluation": False},
    )
    # Seed val: A, B; Train parent/child: A, B; Child val: D (invalid!), A
    task_lm = DummyLM([{"label": p} for p in "ABABDA"])
    with dspy.context(lm=task_lm, adapter=adapter, disable_history=True):
        best = opt.compile(
            student=program,
            trainset=[row("train-1", "B")],
            valset=[row("v0", "A"), row("v1", "A")],
        )

    details = best.detailed_results
    assert details.val_aggregate_scores == [0.5, 0.5]
    # Crucial: child denominator is NOT lost (0.5, not inflated to 1.0)
    assert details.val_aggregate_subscores[1] == {"valid": 0.5, "recall_A": 0.5}
    assert feedback_statuses == [PredictionStatus.VALID.value]


def test_custom_twostep_validation_and_error_propagation_probe() -> None:
    target = _target()
    safe_mod = SafeTwoStep()
    unsafe_mod = UnsafeTwoStep()

    assert validate_program_structure(safe_mod, (target,)) == ("standalone", "repair")
    validate_program_inputs(safe_mod, {"review": "Good book.", "synopsis": ""})

    with pytest.raises(ProgramContractError):
        validate_program_inputs(safe_mod, {"review": "Good book."})

    # Safe TwoStep passes synthetic error propagation probe
    probe_program_error_propagation(
        safe_mod, (target,), {"review": "Good book.", "synopsis": "Only mentions Ferry."}
    )

    # Unsafe TwoStep swallows upstream error and emits label="B" -> rejected!
    with pytest.raises(ProgramContractError):
        probe_program_error_propagation(
            unsafe_mod, (target,), {"review": "Good book.", "synopsis": "Only mentions Ferry."}
        )
