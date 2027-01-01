"""Unit tests for the host-injected ModelGateway port, InferenceSpec, and capability preflight."""

from __future__ import annotations

import json
import math

import dspy
import pytest
from dspy.utils.exceptions import LMUnexpectedError

from sprint.engine import (
    ChatMessage,
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    EvaluationPolicy,
    GEPAConfig,
    ImageContent,
    InferenceSpec,
    ModelBudgetExhaustedError,
    ModelCapabilities,
    ModelGateway,
    ModelGatewayError,
    ModelRequest,
    ModelRequestCancelled,
    ModelResponse,
    NumericRange,
    SprintEngine,
    TextContent,
    TokenUsage,
)
from sprint.engine._contracts import _validate_predictor_options
from sprint.engine._runtime import (
    ExecutionCancelled,
    ExecutionContext,
    ExecutionControl,
    ExecutionFailed,
)
from sprint.engine.gateway import (
    compute_model_fingerprint,
    create_template_lm,
    validate_inference,
)
from sprint.engine.program import (
    ClassificationJSONAdapter,
    ClassificationProgramBuilder,
    ClassificationProgramSpec,
    InputSpec,
)
from sprint.engine.results import PredictionStatus
from sprint.engine.storage import MemoryTaskStorage


class _RecordingGateway:
    """Thread-safe in-memory stub ModelGateway with configurable capabilities and responses."""

    def __init__(
        self,
        *,
        capabilities: dict[str, ModelCapabilities] | None = None,
        responses: list[ModelResponse | Exception] | None = None,
    ) -> None:
        self.capabilities = capabilities or {}
        self._responses = list(responses or [])
        self.described: list[str] = []
        self.requests: list[ModelRequest] = []

    def describe(self, model_id: str) -> ModelCapabilities:
        self.described.append(model_id)
        if model_id not in self.capabilities:
            raise KeyError(f"Unknown model: {model_id}")
        return self.capabilities[model_id]

    def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if not self._responses:
            return ModelResponse(
                text=json.dumps({"label": "A"}),
                usage=TokenUsage(input_tokens=10, output_tokens=5),
                provider_request_id="req-default",
                response_model=request.model_id,
                http_status=200,
            )
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_model_gateway_protocol_conformance_and_token_usage() -> None:
    gw = _RecordingGateway(
        capabilities={
            "m1": ModelCapabilities("m1", supports_response_schema=True, revision="r1")
        }
    )
    assert isinstance(gw, ModelGateway)

    usage = TokenUsage(input_tokens=12, output_tokens=8)
    assert usage.total_tokens == 20

    with pytest.raises(ValueError):
        TokenUsage(input_tokens=-1)
    with pytest.raises(ValueError):
        TokenUsage(input_tokens=5, reasoning_tokens=10, output_tokens=4)

    # ModelResponse.text is never JSON-validated in __post_init__ (INV-007).
    raw = ModelResponse(text="not json at all", usage=usage)
    assert raw.text == "not json at all"
    assert raw.attempt_count == 1

    with pytest.raises(ValueError):
        NumericRange(min=1.0, max=0.5)
    with pytest.raises(ValueError):
        NumericRange(min=math.inf)


def test_inference_spec_normalization_and_fingerprint_determinism() -> None:
    a = InferenceSpec(temperature=-0.0, reasoning_effort="none", stop=["END"])
    b = InferenceSpec(temperature=0.0, reasoning_effort="off", stop=("END",))
    c = InferenceSpec(temperature=0.2, reasoning_effort="off", stop=("END",))
    assert a._canonical_dict() == b._canonical_dict()

    caps_r1 = ModelCapabilities("m1", supports_response_schema=True, revision="r1")
    caps_r2 = ModelCapabilities("m1", supports_response_schema=True, revision="r2")
    caps_no_schema = ModelCapabilities("m1", supports_response_schema=False, revision="r1")

    fp_a = compute_model_fingerprint("m1", caps_r1, a)
    fp_b = compute_model_fingerprint("m1", caps_r1, b)
    assert fp_a == fp_b
    assert fp_a != compute_model_fingerprint("m1", caps_r1, c)
    assert fp_a != compute_model_fingerprint("m1", caps_r2, a)
    assert fp_a != compute_model_fingerprint("m1", caps_no_schema, a)
    assert fp_a != compute_model_fingerprint("m2", caps_r1, a)


def test_validate_inference_against_param_specs() -> None:
    caps = ModelCapabilities(
        model_id="m1",
        supports_response_schema=True,
        revision="r1",
        param_specs={
            "temperature": NumericRange(0.0, 1.0),
            "max_tokens": NumericRange(1, 512),
            "reasoning_effort": frozenset({"low", "high"}),
            "stop": None,
        },
    )
    assert validate_inference(caps, InferenceSpec(temperature=0.5, max_tokens=128)) == ()
    assert validate_inference(caps, InferenceSpec(reasoning_effort="low", stop=("STOP",))) == ()

    # Out of range numeric
    errs = validate_inference(caps, InferenceSpec(temperature=1.5))
    assert errs and any("temperature" in e for e in errs)

    # Unsupported parameter (absent from param_specs)
    errs = validate_inference(caps, InferenceSpec(seed=7))
    assert errs and any("seed" in e for e in errs)

    # Disallowed enum value
    errs = validate_inference(caps, InferenceSpec(reasoning_effort="medium"))
    assert errs and any("reasoning_effort" in e for e in errs)


def test_supports_response_schema_true_vs_false_and_malformed_json_scores_format_error() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    program = ClassificationProgramBuilder.build(
        ClassificationProgramSpec(
            instructions="Classify review.",
            inputs=(InputSpec("review", str),),
            target=target,
            enable_confidence_output=True,
        )
    )
    adapter = ClassificationJSONAdapter.for_program(program, (target,))

    # 1. supports_response_schema=True -> response_format="json", strict response_schema present.
    caps_true = ModelCapabilities("m-schema", supports_response_schema=True, revision="r1")
    gw_true = _RecordingGateway(
        capabilities={"m-schema": caps_true},
        responses=[ModelResponse(text='{"label": "B", "confidence": 0.9}')],
    )
    ctx_true = ExecutionContext(
        gateway=gw_true,
        task_model_id="m-schema",
        task_inference=InferenceSpec(temperature=0.0),
        task_capabilities=caps_true,
        task_adapter=adapter,
    )
    ex = dspy.Example(sample_id="s1", review="good", label="B").with_inputs("review")
    pred = ctx_true.predict(program, ex)
    assert pred.label == "B"
    assert len(gw_true.requests) == 1
    req = gw_true.requests[0]
    assert req.response_format == "json"
    assert req.response_schema is not None
    assert "default" not in req.response_schema["schema"]["properties"]["confidence"]

    # 2. supports_response_schema=False -> response_format="json", response_schema=None.
    caps_false = ModelCapabilities("m-noschema", supports_response_schema=False, revision="r1")
    lm_false = create_template_lm(
        _RecordingGateway(capabilities={"m-noschema": caps_false}),
        "m-noschema",
        InferenceSpec(),
        capabilities=caps_false,
        role="task",
    )
    assert "response_format" not in lm_false.engine.supported_params

    gw_false = _RecordingGateway(
        capabilities={"m-noschema": caps_false},
        responses=[
            ModelResponse(text='{"label": "A", "confidence": 0.7}'),
            ModelResponse(text="I cannot answer this request."),
        ],
    )
    ctx_false = ExecutionContext(
        gateway=gw_false,
        task_model_id="m-noschema",
        task_inference=InferenceSpec(),
        task_capabilities=caps_false,
        task_adapter=adapter,
    )
    pred_ok = ctx_false.predict(program, ex)
    assert pred_ok.label == "A"
    pred_bad = ctx_false.predict(program, ex)
    assert pred_bad.output_status == PredictionStatus.FORMAT_ERROR.value
    assert pred_bad.label is None
    assert all(r.response_format == "json" and r.response_schema is None for r in gw_false.requests)


def test_reflection_role_excludes_response_format_and_sends_text() -> None:
    caps = ModelCapabilities("refl", supports_response_schema=True, revision="r1")
    gw = _RecordingGateway(
        capabilities={"refl": caps},
        responses=[ModelResponse(text="New instruction text.")],
    )
    lm = create_template_lm(gw, "refl", InferenceSpec(temperature=0.3), capabilities=caps, role="reflection")
    assert "response_format" not in lm.engine.supported_params
    ctx = ExecutionContext(
        gateway=gw,
        reflection_model_id="refl",
        reflection_inference=InferenceSpec(),
        reflection_capabilities=caps,
    )
    from dspy.lm15 import Message, Request

    ctx.reflection_lm(
        Request(
            model="refl",
            messages=(Message.user("Propose an edit."),),
        )
    )
    assert len(gw.requests) == 1
    assert gw.requests[0].role == "reflection"
    assert gw.requests[0].response_format == "text"
    assert gw.requests[0].response_schema is None


def test_gateway_error_aborts_and_cancelled_raises_execution_cancelled() -> None:
    caps = ModelCapabilities("m1", supports_response_schema=True, revision="r1")
    prog = dspy.Predict("review -> label")
    ex = dspy.Example(sample_id="s1", review="hi", label="A").with_inputs("review")

    # ModelGatewayError aborts instead of becoming FORMAT_ERROR (INV-007).
    gw_err = _RecordingGateway(
        capabilities={"m1": caps},
        responses=[
            ModelGatewayError(
                "upstream 503",
                error_code="HTTP_503",
                http_status=503,
                usage=TokenUsage(input_tokens=4, output_tokens=0),
                attempt_count=2,
            )
        ],
    )
    ctx_err = ExecutionContext(gateway=gw_err, task_model_id="m1", task_capabilities=caps)
    with pytest.raises(LMUnexpectedError):
        ctx_err.predict(prog, ex)
    with pytest.raises(ExecutionFailed) as exc_info:
        ctx_err.check()
    assert exc_info.value.code == "MODEL"
    stats = ctx_err.statistics()
    assert stats.attempts[0].attempt_count == 2
    assert stats.attempts[0].usage.input_tokens == 4

    # ModelRequestCancelled raises ExecutionCancelled (INV-005).
    gw_cancel = _RecordingGateway(
        capabilities={"m1": caps},
        responses=[ModelRequestCancelled(request_id="req-c")],
    )
    control = ExecutionControl("c-run")
    ctx_cancel = ExecutionContext(
        gateway=gw_cancel,
        task_model_id="m1",
        task_capabilities=caps,
        control=control,
    )
    with pytest.raises(ExecutionCancelled):
        ctx_cancel.predict(prog, ex)


def test_multimodal_image_content_passthrough() -> None:
    caps = ModelCapabilities("mm", supports_response_schema=True, revision="r1")
    gw = _RecordingGateway(
        capabilities={"mm": caps},
        responses=[ModelResponse(text='{"label": "A"}')],
    )
    image = dspy.Image(url="data:image/png;base64,iVBORw0KGgo=")
    prog = dspy.Predict("photo -> label")
    ex = dspy.Example(sample_id="img-1", photo=image, label="A").with_inputs("photo")
    ctx = ExecutionContext(gateway=gw, task_model_id="mm", task_capabilities=caps)
    ctx.predict(prog, ex)
    assert len(gw.requests) == 1
    parts = [
        part
        for msg in gw.requests[0].messages
        if isinstance(msg.content, tuple)
        for part in msg.content
    ]
    assert any(isinstance(p, TextContent) for p in parts)
    assert any(isinstance(p, ImageContent) for p in parts)


def test_preflight_unknown_model_and_param_specs_rejection_zero_complete_calls() -> None:
    caps = ModelCapabilities(
        model_id="m1",
        supports_response_schema=True,
        revision="r1",
        param_specs={"temperature": NumericRange(0.0, 1.0)},
    )
    gw = _RecordingGateway(capabilities={"m1": caps})
    engine = SprintEngine(storage=MemoryTaskStorage(), gateway=gw)
    task = engine.tasks.create(
        ClassificationTask(
            program=dspy.Predict("review -> label"),
            targets=(ClassificationTarget("t", ("A", "B")),),
            dataset=Dataset(
                train=[dspy.Example(sample_id="t1", review="a", label="A").with_inputs("review")],
                validation=[dspy.Example(sample_id="v1", review="b", label="B").with_inputs("review")],
                version="v1",
            ),
            evaluation=EvaluationPolicy(),
            optimizer=GEPAConfig(max_metric_calls=2, reflection_minibatch_size=1),
        )
    )
    with pytest.raises(KeyError):
        task.programs.create(task.definition.seed_spec_id, "unknown-model")
    with pytest.raises(ValueError, match="temperature"):
        task.programs.create(
            task.definition.seed_spec_id,
            "m1",
            inference=InferenceSpec(temperature=1.5),
        )
    assert gw.requests == []

    # Predictor options validator rejects InferenceSpec overrides.
    with pytest.raises(ValueError, match="InferenceSpec"):
        _validate_predictor_options({"temperature": 0.5})


def test_gateway_message_types_have_zero_dspy_objects() -> None:
    msg = ChatMessage(role="user", content=(TextContent("hi"), ImageContent(url="https://x.test/a.png")))
    req = ModelRequest(
        model_id="m1",
        messages=(msg,),
        inference=InferenceSpec(temperature=0.0),
        response_format="json",
        response_schema={"type": "object", "properties": {"label": {"type": "string"}}},
    )
    assert type(req.inference) is InferenceSpec
    assert not hasattr(req, "lm15_request")


def test_model_budget_exhausted_error_metering_and_non_budget_429_still_fails_closed() -> None:
    assert issubclass(ModelBudgetExhaustedError, ModelGatewayError)
    caps = ModelCapabilities("m1", supports_response_schema=True, revision="r1")
    prog = dspy.Predict("review -> label")
    ex = dspy.Example(sample_id="s1", review="hi", label="A").with_inputs("review")

    # 1. Explicit ModelBudgetExhaustedError during SEARCHING meters error and latches scope abort.
    budget_err = ModelBudgetExhaustedError(
        "quota reached",
        error_code="QUOTA_EXCEEDED",
        http_status=429,
        usage=TokenUsage(input_tokens=10, output_tokens=0),
    )
    gw_search = _RecordingGateway(capabilities={"m1": caps}, responses=[budget_err])
    ctx_search = ExecutionContext(
        gateway=gw_search,
        task_model_id="m1",
        task_capabilities=caps,
        mode="search",
    )
    ctx_search.enter_phase("SEARCHING")
    with pytest.raises(LMUnexpectedError) as search_err:
        ctx_search.predict(prog, ex)
    assert search_err.value.__cause__ is budget_err
    ctx_search.check()
    assert not ctx_search.control.cancel_requested
    assert ctx_search.budget_exhausted_error is budget_err
    assert ctx_search.is_budget_exhausted_error(RuntimeError("wrap")) is False
    assert ctx_search.is_budget_exhausted_error(budget_err) is True
    stats = ctx_search.statistics()
    assert stats.attempts[0].outcome == "error"
    assert stats.attempts[0].error_code == "QUOTA_EXCEEDED"
    assert stats.attempts[0].http_status == 429
    assert stats.attempts[0].usage.input_tokens == 10
    assert stats.attempts[0].usage.output_tokens == 0

    # Subsequent queued SEARCHING worker aborts locally without calling gateway or cancelling.
    with pytest.raises(LMUnexpectedError) as cancel_exc:
        ctx_search.predict(prog, ex)
    assert isinstance(cancel_exc.value.__cause__, ModelRequestCancelled)
    assert len(gw_search.requests) == 1
    assert ctx_search._is_budget_interception(cancel_exc.value) is True
    assert ctx_search._is_cancellation_exception(cancel_exc.value) is False

    # 2. Non-budget ModelGatewayError(http_status=429) still fails closed as MODEL error.
    gw_429 = _RecordingGateway(
        capabilities={"m1": caps},
        responses=[ModelGatewayError("rate limit", error_code="RATE_LIMIT", http_status=429)],
    )
    ctx_429 = ExecutionContext(
        gateway=gw_429,
        task_model_id="m1",
        task_capabilities=caps,
        mode="search",
    )
    ctx_429.enter_phase("SEARCHING")
    with pytest.raises(LMUnexpectedError):
        ctx_429.predict(prog, ex)
    assert ctx_429.budget_exhausted_error is None
    with pytest.raises(ExecutionFailed) as fatal_429:
        ctx_429.check()
    assert fatal_429.value.code == "MODEL"

    # 3. ModelBudgetExhaustedError during EVALUATING fails closed.
    gw_eval = _RecordingGateway(
        capabilities={"m1": caps},
        responses=[ModelBudgetExhaustedError("eval quota", error_code="QUOTA_EXCEEDED", http_status=429)],
    )
    ctx_eval = ExecutionContext(
        gateway=gw_eval,
        task_model_id="m1",
        task_capabilities=caps,
        mode="evaluate",
    )
    with pytest.raises(LMUnexpectedError):
        ctx_eval.predict(prog, ex)
    with pytest.raises(ExecutionFailed) as eval_fatal:
        ctx_eval.check()
    assert eval_fatal.value.code == "MODEL"
