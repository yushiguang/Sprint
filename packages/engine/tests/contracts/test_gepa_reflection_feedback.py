"""Contract tests for reflection filtering, component contracts, and feedback providers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import dspy
import pytest
from dspy.teleprompt.gepa import InstructionProposer
from dspy.utils import DummyLM

from sprint.engine._contracts import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    EvaluationPolicy,
    GEPAConfig,
    RuntimeConfig,
)
from sprint.engine._integrations.callbacks import ExecutionErrorTracker
from sprint.engine._integrations.gepa import search
from sprint.engine._integrations.reflection import (
    CLASSIFICATION_GUIDANCE,
    ClassificationInstructionProposer,
    ReflectionConfig,
    build_component_specs,
    filter_reflective_records,
)
from sprint.engine.feedback import (
    AnnotationFeedback,
    ClassificationFeedback,
    CompositeFeedback,
    ContrastFeedback,
    ContrastGroup,
    ContrastLibrary,
    ErrorCostFeedback,
    FeedbackContext,
    LabelPairRetriever,
    annotation_feedback,
    cost_feedback,
)
from sprint.engine.program import ClassificationProgramSpec, InputSpec, build_classification_program
from sprint.engine.results import (
    PredictionRecord,
    PredictionStatus,
    RuntimeStatistics,
)


class _RecordingDummyLM(DummyLM):
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        super().__init__(responses)
        self.recorded_messages: list[Any] = []
        orig_complete = self._engine_spec._complete_messages

        def _wrapped_complete(messages):
            self.recorded_messages.append(messages)
            return orig_complete(messages)

        self._engine_spec._complete_messages = _wrapped_complete


# ---------------------------------------------------------------------------
# 1. Reflection filtering, immutability, multimodal preservation, contracts
# ---------------------------------------------------------------------------


def test_reflection_proposer_filters_diagnostics_and_preserves_original_records() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))

    class _ClassifySig(dspy.Signature):
        """Classify review completeness."""

        review: str = dspy.InputField(desc="reader text")
        synopsis: str = dspy.InputField(desc="optional book synopsis")
        rationale: str = dspy.OutputField(desc="short evidence")
        label: str = dspy.OutputField()
        confidence: float | None = dspy.OutputField(default=None)

    class _Prog(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.classify = dspy.Predict(_ClassifySig)

        def forward(self, review: str, synopsis: str = ""):
            return self.classify(review=review, synopsis=synopsis)

    prog = _Prog()
    cfg = ReflectionConfig(
        enable_classification_guidance=True,
        additional_instructions="Check whether book title came only from synopsis.",
    )
    specs = build_component_specs(prog, (target,), cfg)
    errors = ExecutionErrorTracker()
    proposer = ClassificationInstructionProposer(specs, error_tracker=errors)

    # Must inherit from official InstructionProposer so DSPy preserves structured values
    assert isinstance(proposer, InstructionProposer)

    records: dict[str, list[dict[str, Any]]] = {
        "classify": [
            {
                "Inputs": {
                    "review": "这本译得好。",
                    "synopsis": "只介绍《渡口》。",
                    "private_meta": "SECRET_META",
                },
                "Generated Outputs": {
                    "label": "A",
                    "rationale": "摘要给出书名。",
                    "confidence": 0.98765,
                    "logprobs": ["DIAGNOSTIC_ONLY"],
                    "reasoning": "INTERNAL_THINKING",
                    "output_status": "VALID",
                },
                "Feedback": "Result: Incorrect\nExpected: B; predicted: A.",
            },
            {
                "Inputs": {"review": "这本不错。", "synopsis": ""},
                "Generated Outputs": {
                    "label": None,
                    "output_status": "FORMAT_ERROR",
                    "rationale": "RAW_RESPONSE_ONLY",
                },
                "Feedback": "Result: Output failure (FORMAT_ERROR)",
            },
        ]
    }

    lm = _RecordingDummyLM([{"new_instruction": "先看原文，缺少对象时再查摘要。"}])
    with dspy.context(lm=lm, disable_history=True):
        updates = proposer({"classify": "Classify review completeness."}, records, ["classify"])

    assert updates == {"classify": "先看原文，缺少对象时再查摘要。"}
    assert len(lm.recorded_messages) == 1
    sent = str(lm.recorded_messages[0])

    # Allowed evidence & contract present
    assert "Classify review completeness." in sent
    assert "Expected: B; predicted: A." in sent
    assert "摘要给出书名。" in sent
    assert "FORMAT_ERROR" in sent
    assert "Component: classify" in sent
    assert "one of: A, B, C" in sent
    assert "Check whether book title came only from synopsis." in sent
    assert "Preserve the intended semantics" in sent

    # Forbidden diagnostics and raw error text stripped
    assert "DIAGNOSTIC_ONLY" not in sent
    assert "0.98765" not in sent
    assert "INTERNAL_THINKING" not in sent
    assert "RAW_RESPONSE_ONLY" not in sent
    assert "SECRET_META" not in sent

    # Original records dictionary must NOT be mutated
    assert "confidence" in records["classify"][0]["Generated Outputs"]
    assert "logprobs" in records["classify"][0]["Generated Outputs"]
    assert records["classify"][1]["Generated Outputs"]["rationale"] == "RAW_RESPONSE_ONLY"


def test_reflection_separates_diagnosis_from_targeted_edits_and_filters_custom_score():
    target = ClassificationTarget("topic", ("A", "B"))
    program = build_classification_program(ClassificationProgramSpec(
        instructions="Choose the topic.", inputs=(InputSpec("review", str),), target=target,
        enable_confidence_output=True, confidence_field="custom_score",
    ))
    spec = build_component_specs(program, (target,), ReflectionConfig())["self"]
    contract = spec.additional_instructions
    assert "For reflection only" in contract
    assert "Never include this guidance, diagnostics, or revision steps in new_instruction" in contract
    assert "minimal targeted edits" in contract
    assert "constraints not contradicted by evidence" in contract
    assert "custom_score" not in contract
    assert "custom_score" not in spec.allowed_output_fields
    rows = filter_reflective_records(spec, [{
        "Inputs": {"review": {"text": "hi", "custom_score": 0.25}},
        "Generated Outputs": {"label": "A", "custom_score": 0.25, "confidence": 0.5},
        "Feedback": "Incorrect.",
    }])
    assert rows[0]["Generated Outputs"] == {"label": "A"}
    assert rows[0]["Inputs"] == {"review": {"text": "hi"}}


def test_reflection_disable_guidance_keeps_contract_and_filtering() -> None:
    target = ClassificationTarget("completeness", ("A", "B"))
    prog = dspy.Predict("review -> label")
    specs = build_component_specs(
        prog,
        (target,),
        ReflectionConfig(enable_classification_guidance=False),
    )
    spec = specs["self"]
    assert CLASSIFICATION_GUIDANCE not in spec.additional_instructions
    assert "Component: self" in spec.additional_instructions
    assert "one of: A, B" in spec.additional_instructions
    assert "Do not add output fields" in spec.additional_instructions


def test_reflection_preserves_multimodal_dspy_image_inputs() -> None:
    target = ClassificationTarget("completeness", ("A", "B"))

    class _ImageSig(dspy.Signature):
        image: dspy.Image = dspy.InputField()
        label: str = dspy.OutputField()

    prog = dspy.Predict(_ImageSig)
    specs = build_component_specs(prog, (target,), ReflectionConfig())
    img = dspy.Image(url="data:image/png;base64,iVBORw0KGgo=")
    rows = [
        {
            "Inputs": {"image": img, "extra": "DROP_ME"},
            "Generated Outputs": {"label": "A", "confidence": 0.9},
            "Feedback": "Result: Incorrect\nExpected: B; predicted: A.",
        }
    ]
    filtered = filter_reflective_records(specs["self"], rows)
    assert len(filtered) == 1
    assert filtered[0]["Inputs"]["image"] is img
    assert "extra" not in filtered[0]["Inputs"]
    assert filtered[0]["Generated Outputs"] == {"label": "A"}


def test_reflection_rejects_inconsistent_and_unnormalized_outputs() -> None:
    target = ClassificationTarget("completeness", ("A", "B"))
    prog = dspy.Predict("review -> label")
    spec = build_component_specs(prog, (target,), ReflectionConfig())["self"]

    # Non-dict Generated Outputs (e.g. raw completion text) must fail
    with pytest.raises(ValueError, match="normalized predictor output"):
        filter_reflective_records(
            spec,
            [{"Inputs": {"review": "hi"}, "Generated Outputs": "RAW TEXT", "Feedback": "bad"}],
        )

    # Explicit VALID status with illegal label must fail
    with pytest.raises(ValueError, match="inconsistent predictor output"):
        filter_reflective_records(
            spec,
            [
                {
                    "Inputs": {"review": "hi"},
                    "Generated Outputs": {"label": "Z", "output_status": "VALID"},
                    "Feedback": "bad",
                }
            ],
        )

    # Without explicit output_status (plain JSONAdapter), illegal label normalizes to INVALID_LABEL
    normalized = filter_reflective_records(
        spec,
        [
            {
                "Inputs": {"review": "hi"},
                "Generated Outputs": {"label": "Z"},
                "Feedback": "Result: Output failure (INVALID_LABEL)",
            }
        ],
    )
    assert normalized[0]["Generated Outputs"] == {"status": "INVALID_LABEL"}


def test_reflection_recursively_filters_nested_diagnostics_preserving_images() -> None:
    """Nested diagnostic keys (e.g. extra.wrapper.reasoning) must be stripped while preserving dspy.Image."""
    target = ClassificationTarget("completeness", ("A", "B"))

    class _NestedSig(dspy.Signature):
        extra: dict[str, Any] = dspy.InputField()
        label: str = dspy.OutputField()
        details: dict[str, Any] = dspy.OutputField()

    prog = dspy.Predict(_NestedSig)
    spec = build_component_specs(prog, (target,), ReflectionConfig())["self"]
    img = dspy.Image(url="data:image/png;base64,iVBORw0KGgo=")

    raw_rows: list[dict[str, Any]] = [
        {
            "Inputs": {
                "extra": {
                    "wrapper": {
                        "reasoning": "SECRET_INPUT_REASONING",
                        "thinking": "SECRET_THINKING",
                        "image": img,
                        "items": [{"logprobs": [0.1, 0.2], "keep": "ok"}],
                    }
                }
            },
            "Generated Outputs": {
                "label": "A",
                "details": {
                    "wrapper": {
                        "reasoning": "SECRET_OUTPUT_REASONING",
                        "confidence": 0.99,
                        "evidence": "book title present",
                        "media": (img, {"thought": "HIDDEN_THOUGHT", "note": "visible"}),
                    }
                },
            },
            "Feedback": "Result: Incorrect\nExpected: B; predicted: A.",
        }
    ]

    filtered = filter_reflective_records(spec, raw_rows)
    assert len(filtered) == 1

    filt_in = filtered[0]["Inputs"]["extra"]["wrapper"]
    assert "reasoning" not in filt_in
    assert "thinking" not in filt_in
    assert filt_in["image"] is img
    assert filt_in["items"] == [{"keep": "ok"}]

    filt_out = filtered[0]["Generated Outputs"]["details"]["wrapper"]
    assert "reasoning" not in filt_out
    assert "confidence" not in filt_out
    assert filt_out["evidence"] == "book title present"
    assert filt_out["media"][0] is img
    assert filt_out["media"][1] == {"note": "visible"}

    # Originals must remain unmutated
    assert raw_rows[0]["Inputs"]["extra"]["wrapper"]["reasoning"] == "SECRET_INPUT_REASONING"
    assert raw_rows[0]["Generated Outputs"]["details"]["wrapper"]["reasoning"] == "SECRET_OUTPUT_REASONING"


# ---------------------------------------------------------------------------
# 2. Feedback providers (L1, L2, ErrorCost, L4 Contrast, Composite)
# ---------------------------------------------------------------------------


def test_feedback_reexports_data_contrast_types_and_guards_explanation() -> None:
    from sprint.engine.data import (
        ContrastGroup as DataContrastGroup,
    )
    from sprint.engine.data import (
        ContrastLibrary as DataContrastLibrary,
    )

    assert ContrastGroup is DataContrastGroup
    assert ContrastLibrary is DataContrastLibrary

    target = ClassificationTarget("completeness", ("A", "B"))
    ex_a = dspy.Example(sample_id="c1", review="r1", label="A").with_inputs("review")
    ex_b = dspy.Example(sample_id="c2", review="r2", label="B").with_inputs("review")
    grp_blank = ContrastGroup(
        group_id="g-blank",
        target="completeness",
        examples=[ex_a, ex_b],
        source="synthetic",
        explanation="   ",
    )
    lib = ContrastLibrary(groups=[grp_blank], version="v1")
    rec = PredictionRecord(
        candidate_id="0",
        sample_id="s1",
        entity_ids={},
        gold={"completeness": "B"},
        predicted={"completeness": "A"},
        status=PredictionStatus.VALID,
        score=0.0,
        target_scores={"completeness": 0.0},
    )
    fb = ContrastFeedback()(
        FeedbackContext(
            example=ex_b,
            prediction=dspy.Prediction(label="A"),
            targets=(target,),
            record=rec,
            predictor_name="classify",
            contrast_library=lib,
        )
    )
    assert fb is not None
    assert "Contrast (g-blank):" in fb
    assert "Boundary:" not in fb


def test_classification_feedback_distinguishes_nonzero_utility_from_correct() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    ex = dspy.Example(sample_id="s1", review="短评", label="A").with_inputs("review")
    pred = dspy.Prediction(label="B")

    # Partial utility 0.6 is STILL Incorrect (gold != pred)!
    rec_partial = PredictionRecord(
        candidate_id="0",
        sample_id="s1",
        entity_ids={},
        gold={"completeness": "A"},
        predicted={"completeness": "B"},
        status=PredictionStatus.VALID,
        score=0.6,
        target_scores={"completeness": 0.6},
    )
    fb_partial = ClassificationFeedback()(
        FeedbackContext(example=ex, prediction=pred, targets=(target,), record=rec_partial, predictor_name="classify")
    )
    assert fb_partial is not None
    assert "Result: Incorrect" in fb_partial
    assert "Expected: A; predicted: B; score: 0.6/1.0" in fb_partial

    # Exact match -> Correct
    rec_ok = PredictionRecord(
        candidate_id="0",
        sample_id="s1",
        entity_ids={},
        gold={"completeness": "A"},
        predicted={"completeness": "A"},
        status=PredictionStatus.VALID,
        score=1.0,
        target_scores={"completeness": 1.0},
    )
    fb_ok = ClassificationFeedback()(
        FeedbackContext(example=ex, prediction=dspy.Prediction(label="A"), targets=(target,), record=rec_ok, predictor_name="classify")
    )
    assert fb_ok is not None and "Result: Correct" in fb_ok

    # Output failure -> Output failure status without leaking raw text
    rec_fail = PredictionRecord(
        candidate_id="0",
        sample_id="s1",
        entity_ids={},
        gold={"completeness": "A"},
        predicted={"completeness": None},
        status=PredictionStatus.FORMAT_ERROR,
        score=0.0,
        target_scores={"completeness": 0.0},
    )
    fb_fail = ClassificationFeedback()(
        FeedbackContext(example=ex, prediction=None, targets=(target,), record=rec_fail, predictor_name="classify")
    )
    assert fb_fail is not None
    assert "Result: Output failure (FORMAT_ERROR)" in fb_fail


def test_annotation_and_error_cost_feedback() -> None:
    target = ClassificationTarget("completeness", ("A", "B"))
    ex = dspy.Example(
        sample_id="s1",
        review="这本译得好。",
        label="B",
        metadata={"annotation_reason": "原文未提书名，摘要唯一指向《渡口》。"},
    ).with_inputs("review")
    rec = PredictionRecord(
        candidate_id="0",
        sample_id="s1",
        entity_ids={},
        gold={"completeness": "B"},
        predicted={"completeness": "A"},
        status=PredictionStatus.VALID,
        score=0.0,
        target_scores={"completeness": 0.0},
    )
    ctx = FeedbackContext(
        example=ex,
        prediction=dspy.Prediction(label="A"),
        targets=(target,),
        record=rec,
        predictor_name="classify",
    )

    assert annotation_feedback(ctx) == "Annotation rationale: 原文未提书名，摘要唯一指向《渡口》。"
    assert AnnotationFeedback()(ctx) == annotation_feedback(ctx)

    matrix = {"A": {"A": 1.0, "B": 0.6}, "B": {"A": 0.0, "B": 1.0}}
    assert cost_feedback(matrix, "B", "A") == "Target loss: B → A: 1; A → B: 0.4."
    assert cost_feedback(matrix, "A", "A") is None
    assert cost_feedback(matrix, "B", None, valid=False) is None
    assert cost_feedback(None, "A", "B") is None
    # Symmetric matrix produces None
    sym = {"A": {"A": 1.0, "B": 0.0}, "B": {"A": 0.0, "B": 1.0}}
    assert cost_feedback(sym, "A", "B") is None

    assert ErrorCostFeedback(matrix)(ctx) == "Target loss: B → A: 1; A → B: 0.4."


def test_contrast_feedback_retrieval_and_composite_end_to_end_in_search() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    g1 = ContrastGroup(
        group_id="grp-ab",
        target="completeness",
        source="synthetic",
        examples=[
            dspy.Example(sample_id="c1", review="《渡口》的译文更好。", synopsis="", label="A").with_inputs("review", "synopsis"),
            dspy.Example(sample_id="c2", review="这本的译文更好。", synopsis="只介绍《渡口》。", label="B").with_inputs("review", "synopsis"),
        ],
        explanation="判断原文是否自足时，不能借用摘要中的书名。",
    )
    g2 = ContrastGroup(
        group_id="grp-bc",
        target="completeness",
        source="synthetic",
        examples=[
            dspy.Example(sample_id="c3", review="这本不错。", synopsis="只介绍《渡口》。", label="B").with_inputs("review", "synopsis"),
            dspy.Example(sample_id="c4", review="这本不错。", synopsis="介绍《渡口》和《旧城》。", label="C").with_inputs("review", "synopsis"),
        ],
        explanation=None,
    )
    library = ContrastLibrary(groups=[g1, g2], version="v1")

    ex = dspy.Example(
        sample_id="tr-1",
        review="这本的译文更好。",
        synopsis="只介绍《渡口》。",
        label="B",
        metadata={"annotation_reason": "依赖摘要补足书名。"},
    ).with_inputs("review", "synopsis")

    composite = CompositeFeedback(
        [
            ClassificationFeedback(),
            AnnotationFeedback(),
            ContrastFeedback(retriever=LabelPairRetriever(max_groups=2)),
        ]
    )

    # Verify ContrastFeedback retrieves grp-ab for B vs A, NOT grp-bc
    rec_err = PredictionRecord(
        candidate_id="0",
        sample_id="tr-1",
        entity_ids={},
        gold={"completeness": "B"},
        predicted={"completeness": "A"},
        status=PredictionStatus.VALID,
        score=0.0,
        target_scores={"completeness": 0.0},
    )
    fb_text = composite(
        FeedbackContext(
            example=ex,
            prediction=dspy.Prediction(label="A"),
            targets=(target,),
            record=rec_err,
            predictor_name="classify",
            contrast_library=library,
        )
    )
    assert fb_text is not None
    assert "Result: Incorrect" in fb_text
    assert "Annotation rationale: 依赖摘要补足书名。" in fb_text
    assert "Contrast (grp-ab):" in fb_text
    assert "Boundary: 判断原文是否自足时，不能借用摘要中的书名。" in fb_text
    assert "grp-bc" not in fb_text

    # Verify ContrastFeedback does NOT retrieve on output failure or correct prediction
    rec_fmt = PredictionRecord(
        candidate_id="0",
        sample_id="tr-1",
        entity_ids={},
        gold={"completeness": "B"},
        predicted={"completeness": None},
        status=PredictionStatus.FORMAT_ERROR,
        score=0.0,
        target_scores={"completeness": 0.0},
    )
    assert (
        ContrastFeedback()(
            FeedbackContext(
                example=ex,
                prediction=None,
                targets=(target,),
                record=rec_fmt,
                predictor_name="classify",
                contrast_library=library,
            )
        )
        is None
    )

    # End-to-end inside official dspy.GEPA search: confirm contrast + annotation reach reflection LM
    val = [
        dspy.Example(sample_id="v1", review="《山路》不错。", synopsis="", label="A").with_inputs("review", "synopsis")
    ]
    task_lm = _RecordingDummyLM([{"label": x} for x in ("A", "A", "B", "A")])
    refl_lm = _RecordingDummyLM([{"new_instruction": "不要把摘要书名当原文证据。"}])

    @dataclass
    class _Ctx:
        task_lm: Any
        reflection_lm: Any
        sample_evaluator: Any
        run_id: str = "run-fb-e2e"
        task_adapter: Any = None
        runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
        control: Any = field(default_factory=lambda: type("C", (), {"stop_requested": False})())

        def check(self) -> None:
            pass

        def statistics(self) -> RuntimeStatistics:
            return RuntimeStatistics()

        def emit(self, stage: str, **details: Any) -> None:
            pass

    class _Eval:
        def evaluate(self, gold, pred, *, status=None, candidate_id="0", signals=None):
            pl = pred.label if pred is not None and pred.label in ("A", "B", "C") else None
            st = PredictionStatus.VALID if pl is not None else PredictionStatus.INVALID_LABEL
            sc = float(st == PredictionStatus.VALID and gold.label == pl)
            return PredictionRecord(
                candidate_id=candidate_id,
                sample_id=gold.sample_id,
                entity_ids={},
                gold={"completeness": gold.label},
                predicted={"completeness": pl},
                status=st,
                score=sc,
                target_scores={"completeness": sc},
            )

        def objectives(self, record):
            return {}

    task = ClassificationTask(
        program=dspy.Predict("review, synopsis -> label"),
        targets=(target,),
        dataset=Dataset(train=[ex], validation=val),
        evaluation=EvaluationPolicy(feedback=composite),
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
        contrast_library=library,
    )
    res = search(task, _Ctx(task_lm=task_lm, reflection_lm=refl_lm, sample_evaluator=_Eval()))
    assert len(res.candidates) == 2
    assert len(refl_lm.recorded_messages) == 1
    refl_prompt = str(refl_lm.recorded_messages[0])
    assert "Annotation rationale: 依赖摘要补足书名。" in refl_prompt
    assert "Contrast (grp-ab):" in refl_prompt
    assert "不能借用摘要中的书名" in refl_prompt


def test_reflection_request_excludes_inference_spec_and_model_id_inv_006() -> None:
    """INV-006: reflection ModelRequest has response_format='text', response_schema=None, and zero InferenceSpec/model_id metadata."""
    import json

    from sprint.engine import (
        InferenceSpec,
        ModelCapabilities,
        ModelRequest,
        ModelResponse,
        SprintEngine,
        TokenUsage,
    )
    from sprint.engine.storage import MemoryTaskStorage

    task_model_id = "secret-task-model-id-xyz"
    refl_model_id = "secret-refl-model-id-abc"
    task_inf = InferenceSpec(temperature=0.35, max_tokens=256, reasoning_effort="low")
    refl_inf = InferenceSpec(temperature=0.15, max_tokens=128)

    refl_requests: list[ModelRequest] = []
    task_labels = iter(["B", "B", "A", "A"])

    class _InspectingGateway:
        def describe(self, model_id: str) -> ModelCapabilities:
            return ModelCapabilities(model_id=model_id, supports_response_schema=True, revision="r1")

        def complete(self, request: ModelRequest) -> ModelResponse:
            if request.role == "reflection":
                refl_requests.append(request)
                text = json.dumps({"new_instruction": "Only cite the review text."})
            else:
                text = json.dumps({"label": next(task_labels, "A")})
            return ModelResponse(
                text=text,
                usage=TokenUsage(input_tokens=10, output_tokens=5),
                provider_request_id="req-inv006",
                response_model=request.model_id,
                http_status=200,
            )

    target = ClassificationTarget("completeness", ("A", "B"))
    task_def = ClassificationTask(
        program=dspy.Predict("review -> label"),
        targets=(target,),
        dataset=Dataset(
            train=[dspy.Example(sample_id="t1", review="good", label="A").with_inputs("review")],
            validation=[dspy.Example(sample_id="v1", review="ok", label="A").with_inputs("review")],
            version="v1",
        ),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
    )

    engine = SprintEngine(storage=MemoryTaskStorage(), gateway=_InspectingGateway())
    task = engine.tasks.create(task_def)
    seed_program = task.programs.create(
        task.definition.seed_spec_id, task_model_id, inference=task_inf
    )
    res = task.refresh().optimize(
        seed_program.program_id,
        mode="search",
        reflection_model_id=refl_model_id,
        reflection_inference=refl_inf,
    ).execute()

    assert len(res.candidates) == 2
    assert len(refl_requests) == 1
    req = refl_requests[0]
    assert req.response_format == "text"
    assert req.response_schema is None

    prompt_text = json.dumps(
        [{"role": m.role, "content": str(m.content)} for m in req.messages],
        ensure_ascii=False,
    )
    for forbidden in (
        task_model_id,
        refl_model_id,
        "temperature",
        "0.35",
        "max_tokens",
        "256",
        "reasoning_effort",
        "InferenceSpec",
        "frequency_penalty",
        "presence_penalty",
    ):
        assert forbidden not in prompt_text, f"Reflection prompt leaked {forbidden!r}"

