"""Unit tests for the safe allowlisted dataclass JSON codec and object envelopes."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, fields
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import dspy
import pytest
from dspy.lm15 import Usage

from sprint.engine import ObserverConfig, _contracts
from sprint.engine._contracts import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    EvaluationPolicy,
    GEPAConfig,
    InferenceSpec,
    Program,
    RuntimeConfig,
)
from sprint.engine._integrations.callbacks import SearchSnapshot, SearchStatistics
from sprint.engine._persistence import (
    OBJECT_REF_PREFIX,
    SCHEMA_VERSION,
    TYPE_TAG,
    Codec,
    decode_cursor,
    decode_object_envelope,
    decode_root_envelope,
    empty_root,
    encode_cursor,
    encode_object_envelope,
    encode_root_envelope,
)
from sprint.engine._wire_types import WIRE_TYPES
from sprint.engine.gateway import (
    AttemptRecord,
    ChatMessage,
    ModelBudgetExhaustedError,
    ModelCapabilities,
    ModelRequest,
    ModelResponse,
    TokenUsage,
    summarize_attempts,
)
from sprint.engine.results import (
    EvaluationResult,
    OptimizationResult,
    PredictionInput,
    PredictionRecord,
    PredictionStatus,
    RuntimeStatistics,
    SearchCandidate,
    SearchIterationRecord,
    SearchResult,
    TargetSignal,
)
from sprint.engine.scoring import Scorer, ScoringContext
from sprint.engine.storage import (
    CursorError,
    MemoryTaskStorage,
    SerializationError,
    StorageCorruptionError,
)
from sprint.engine.tasks import RunRecord, Task


@pytest.mark.parametrize("value", [RuntimeConfig(), PredictionStatus.VALID])
def test_schema_v2_wire_roundtrip_and_rejects_v1(value):
    assert SCHEMA_VERSION == 2
    assert OBJECT_REF_PREFIX == "obj:v2:"
    assert TYPE_TAG == "__sprint_type__"

    codec = Codec()
    encoded = codec.encode(value)
    assert TYPE_TAG in encoded
    assert encoded["module"] == type(value).__module__
    assert "classification_engine" not in encoded["module"]
    assert codec.decode(encoded) == value
    assert codec.encode(codec.decode(encoded)) == encoded

    # Reject legacy v1 module alias and untrusted modules.
    legacy_module = type(value).__module__.replace("sprint.engine", "classification_engine")
    for module in (legacy_module, "sprint.utils", "sprintXengine.results", "classification_engine_extra"):
        with pytest.raises(StorageCorruptionError, match="allowlist"):
            codec.decode({**encoded, "module": module})

    # Reject legacy v1 object envelope and obj:v1: key.
    ref, raw = encode_object_envelope("task-1", value, codec=codec)
    assert ref.startswith("obj:v2:")
    env = json.loads(raw.decode("utf-8"))
    assert env["schema_version"] == 2
    v1_env = {**env, "schema_version": 1}
    with pytest.raises(StorageCorruptionError, match="schema_version"):
        decode_object_envelope("task-1", ref, json.dumps(v1_env).encode("utf-8"), codec=codec)
    with pytest.raises(StorageCorruptionError):
        decode_object_envelope("task-1", "obj:v1:" + env["sha256"], raw, codec=codec)

    # Reject legacy v1 root envelope.
    root_raw = encode_root_envelope("task-1", empty_root())
    root_env = json.loads(root_raw.decode("utf-8"))
    assert root_env["schema_version"] == 2
    with pytest.raises(StorageCorruptionError, match="schema_version"):
        decode_root_envelope("task-1", json.dumps({**root_env, "schema_version": 1}).encode("utf-8"))

    # Reject legacy v1 cursor.
    import base64

    v1_cursor = base64.urlsafe_b64encode(
        json.dumps(
            {"v": 1, "task_id": "task-1", "revision": 1, "scope": "runs", "params": {}, "offset": 0}
        ).encode("utf-8")
    ).decode("ascii")
    with pytest.raises(CursorError):
        decode_cursor(
            v1_cursor,
            expected_task_id="task-1",
            expected_revision=1,
            expected_scope="runs",
            expected_params={},
        )
    v2_cursor = encode_cursor(task_id="task-1", revision=1, scope="runs", params={}, offset=2)
    assert (
        decode_cursor(
            v2_cursor,
            expected_task_id="task-1",
            expected_revision=1,
            expected_scope="runs",
            expected_params={},
        )
        == 2
    )


def test_inference_spec_and_program_roundtrip_and_validation() -> None:
    inf_a = InferenceSpec(
        temperature=0,
        top_p=0.9,
        max_tokens=512,
        reasoning_effort="low",
        seed=42,
        presence_penalty=0.1,
        stop=["END"],
    )
    inf_b = InferenceSpec(
        temperature=0.0,
        top_p=0.9,
        max_tokens=512,
        reasoning_effort="low",
        seed=42,
        presence_penalty=0.1,
        stop=("END",),
    )
    inf_c = InferenceSpec(temperature=0.7)

    assert inf_a._canonical_dict() == inf_b._canonical_dict()
    assert inf_a._canonical_dict() != inf_c._canonical_dict()
    assert inf_a.stop == ("END",)
    assert _roundtrip(inf_a) == inf_a

    program = Program(
        program_id="prog-1",
        spec_id="spec-1",
        spec_digest="a" * 64,
        model_id="gpt-4o-mini",
        inference=inf_a,
    )
    assert _roundtrip(program) == program

    # Crafted legacy ModelProfile wire envelope must fail closed (ADR-0006, INV-003).
    crafted_model_profile = {
        TYPE_TAG: "dataclass",
        "module": "sprint.engine._contracts",
        "name": "ModelProfile",
        "fields": {"profile_id": "p", "endpoint_id": "ep", "model": "m"},
    }
    with pytest.raises(StorageCorruptionError, match="allowlist"):
        Codec().decode(crafted_model_profile)

    # Validation checks on InferenceSpec.
    with pytest.raises(ValueError):
        InferenceSpec(temperature=2.5)
    with pytest.raises(ValueError):
        InferenceSpec(stop=("",))


@dataclass(frozen=True)
class _UnlistedRecord:
    value: int


@dataclass(frozen=True)
class _ExplicitExtraRecord:
    name: str
    dtype: type
    tags: frozenset[str]


@dataclass(frozen=True)
class _LocalScorer(Scorer):
    weight: float

    def __call__(self, context: ScoringContext) -> float:
        return 1.0 if context.gold_label == context.predicted_label else self.weight


def _legacy_scorer_payload() -> dict[str, Any]:
    # Original v2 extension ID and field layout, independent of today's encoder.
    return {
        "__sprint_type__": "dataclass",
        "module": __name__,
        "name": "_LocalScorer",
        "fields": {"weight": 0.25},
    }


def test_explicit_policy_extension_reads_original_v2_scorer() -> None:
    raw = _legacy_scorer_payload()
    with pytest.raises(StorageCorruptionError):
        Codec().decode(raw)
    with pytest.raises(SerializationError):
        Codec().encode(_LocalScorer(0.25))
    codec = Codec(extra_types=(_LocalScorer,))
    assert codec.decode(raw) == _LocalScorer(0.25)
    assert codec.encode(_LocalScorer(0.25)) == raw
    with pytest.raises(SerializationError):
        codec.encode(_LocalScorer(ObserverConfig()))  # type: ignore[arg-type]


def test_task_load_reads_original_v2_policy_with_explicit_scorer() -> None:
    storage = MemoryTaskStorage()
    payload = {
        "__sprint_type__": "dataclass",
        "module": "sprint.engine._contracts",
        "name": "EvaluationPolicy",
        "fields": {"scorers": {"label": _legacy_scorer_payload()}},
    }
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(data).hexdigest()
    ref = f"obj:v2:{digest}"
    envelope = {
        "schema_version": 2,
        "kind": "object",
        "task_id": "task",
        "key": ref,
        "sha256": digest,
        "payload": payload,
    }
    storage.put_object("task", ref, json.dumps(envelope).encode())
    storage.commit_root(
        "task",
        expected_revision=0,
        commit_id="first",
        data=encode_root_envelope("task", {**empty_root(), "definition": ref}),
    )
    with pytest.raises(StorageCorruptionError):
        _ = Task.load(storage, "task", revision=1).definition
    task = Task.load(storage, "task", revision=1, extra_types=(_LocalScorer,))
    assert task.revision == 1
    assert task.definition == EvaluationPolicy(scorers={"label": _LocalScorer(0.25)})


def test_policy_protocol_cannot_override_reserved_extension_id_or_base() -> None:
    for module, name in (
        ("builtins", "str"),
        ("sprint.engine.scoring", "Scorer"),
        ("sprint.engine._contracts", "RuntimeConfig"),
        ("sprint.engine.gateway", "ModelRequest"),
        ("classification_engine.scoring", "LegacyScorer"),
        ("dspy.lm15", "Usage"),
    ):
        shadow = type(name, (_LocalScorer,), {"__module__": module})
        with pytest.raises(TypeError):
            Codec(extra_types=(shadow,))
    for base in (RuntimeConfig, Usage):
        mixed = type("Mixed", (_LocalScorer, base), {})
        with pytest.raises(TypeError):
            Codec(extra_types=(mixed,))


class _UnlistedEnum(StrEnum):
    A = "A"


class _CustomModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pred = dspy.Predict("review -> label")

    def forward(self, review: str) -> dspy.Prediction:
        return self.pred(review=review)


def _roundtrip(value: Any, *, extra_types: tuple[type, ...] = ()) -> Any:
    codec = Codec(extra_types=extra_types)
    ref, raw = encode_object_envelope("task-1", value, codec=codec)
    return decode_object_envelope("task-1", ref, raw, codec=codec)


@pytest.mark.parametrize(
    "value",
    [
        ModelCapabilities(model_id="m1", supports_response_schema=True, revision="r1"),
        ModelRequest(
            model_id="m1",
            messages=(ChatMessage(role="user", content="private-marker"),),
            inference=InferenceSpec(),
            response_format="text",
        ),
        ModelResponse(text="private-marker"),
        ObserverConfig(),
    ],
    ids=lambda value: type(value).__name__,
)
def test_runtime_only_types_rejected_by_codec(value: Any) -> None:
    codec = Codec()
    cls = type(value)

    def _raw_fields(obj: Any) -> dict[str, Any]:
        return {
            TYPE_TAG: "dataclass",
            "module": type(obj).__module__,
            "name": type(obj).__qualname__,
            "fields": {
                f.name: (
                    {"__sprint_type__": "tuple", "items": [_raw_fields(i) for i in getattr(obj, f.name)]}
                    if f.name == "messages" and isinstance(getattr(obj, f.name), tuple)
                    else codec.encode(getattr(obj, f.name))
                )
                for f in fields(obj)
                if f.init
            },
        }

    # Recreate an otherwise valid payload without encoding the forbidden type.
    raw = _raw_fields(value)
    for obj in (value, {"nested": [RuntimeStatistics(attempts=(value,))]}):
        with pytest.raises(SerializationError) as write_error:
            encode_object_envelope("task-1", obj)
        assert "private-marker" not in str(write_error.value)
    nested = codec.encode(RuntimeStatistics())
    nested["fields"]["attempts"]["items"].append(raw)
    for payload in (raw, {"nested": [nested]}):
        with pytest.raises(StorageCorruptionError, match="allowlist") as read_error:
            codec.decode(payload)
        assert "private-marker" not in str(read_error.value)
    with pytest.raises(TypeError):
        Codec(extra_types=(cls,))
    with pytest.raises(TypeError):
        Codec(extra_types=(type("ExternalSubclass", (cls,), {}),))
    indirect = type("Indirect", (type("Intermediate", (cls,), {}), Scorer), {})
    with pytest.raises(TypeError):
        Codec(extra_types=(indirect,))


def test_wire_admission_requires_canonical_identity_and_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codec = Codec()
    for module, name, kind in WIRE_TYPES:
        cls = codec._resolve_type(module, name, expect=kind)
        assert (cls.__module__, cls.__qualname__) == (module, name)

    future = StrEnum("FutureStatus", {"OK": "ok"}, module=_contracts.__name__)
    monkeypatch.setattr(_contracts, "FutureStatus", future, raising=False)
    with pytest.raises(SerializationError):
        codec.encode({future.OK: "not admitted"})
    with pytest.raises(StorageCorruptionError):
        codec.decode(
            {TYPE_TAG: "enum", "module": future.__module__, "name": future.__name__, "value": "ok"}
        )

    for module, name in (
        ("sprint.engine._contracts", "FutureRecord"),
        ("sprint.engine._contracts", "RuntimeConfig"),
        ("sprint.engine.gateway", "ModelRequest"),
        ("classification_engine.results", "LegacyRecord"),
        ("dspy.lm15", "Usage"),
    ):
        impostor = type(name, (_UnlistedRecord,), {"__module__": module})
        if name == "FutureRecord":
            monkeypatch.setattr(_contracts, name, impostor, raising=False)
            with pytest.raises(StorageCorruptionError):
                codec.decode(
                    {TYPE_TAG: "dataclass", "module": module, "name": name, "fields": {"value": 1}}
                )
        with pytest.raises(SerializationError):
            codec.encode(impostor(1))
        with pytest.raises(TypeError):
            Codec(extra_types=(impostor,))

    raw = codec.encode(RuntimeConfig())
    with pytest.raises(StorageCorruptionError):
        codec.decode({**raw, "module": "sprint.engine"})  # Re-export.
    with pytest.raises(StorageCorruptionError):
        codec.decode({TYPE_TAG: "enum", "module": raw["module"], "name": raw["name"], "value": "x"})
    monkeypatch.setattr(_contracts, "RuntimeConfig", ObserverConfig)
    with pytest.raises(SerializationError):
        codec.encode(RuntimeConfig())
    with pytest.raises(StorageCorruptionError):
        codec.decode(raw)


def test_unlisted_wire_id_rejected_before_module_import(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_import(name: str) -> None:
        pytest.fail(f"Attempted import of unlisted module {name}")

    monkeypatch.setattr("sprint.engine._persistence.importlib.import_module", unexpected_import)
    with pytest.raises(StorageCorruptionError, match="allowlist"):
        Codec().decode(
            {
                TYPE_TAG: "dataclass",
                "module": "sprint.engine.future",
                "name": "Unknown",
                "fields": {},
            }
        )


def test_wire_admission_keeps_metering_and_search_values() -> None:
    attempt = AttemptRecord(
        run_id="run",
        phase="EVALUATING",
        role="task",
        model="m",
        request_id="req",
        attempt_id="a",
        attempt_no=1,
        outcome="ok",
        usage=TokenUsage(input_tokens=2, output_tokens=3),
        elapsed_seconds=0.5,
        http_status=200,
        model_id="m",
    )
    runtime = RuntimeStatistics(task_requests=1, attempts=(attempt,))
    values = (
        RuntimeConfig(num_threads=2),
        InferenceSpec(temperature=0.2),
        TokenUsage(input_tokens=2, output_tokens=3),
        runtime,
        summarize_attempts(runtime.attempts),
        SearchSnapshot(0, 1, 1, 0.5, runtime),
        SearchStatistics(
            budget_limit=3,
            metric_calls=1,
            num_full_val_evals=1,
            stop_reason="BUDGET",
            iterations=0,
            candidates=1,
            skipped_iterations=0,
            accepted_proposals=0,
            rejected_proposals=0,
            merge_attempts=0,
            merge_accepted=0,
            merge_rejected=0,
            failed_iterations=0,
            unknown_iterations=0,
        ),
    )
    assert _roundtrip(values) == values
    assert _roundtrip(_UnlistedEnum.A, extra_types=(_UnlistedEnum,)) is _UnlistedEnum.A


def test_model_budget_exhausted_error_rejected_by_codec() -> None:
    err = ModelBudgetExhaustedError(
        "private-quota-marker", error_code="QUOTA_EXCEEDED", http_status=429
    )
    with pytest.raises(SerializationError) as write_err:
        encode_object_envelope("task-1", err)
    assert "private-quota-marker" not in str(write_err.value)
    payload = {
        TYPE_TAG: "dataclass",
        "module": ModelBudgetExhaustedError.__module__,
        "name": ModelBudgetExhaustedError.__qualname__,
        "fields": {"error_code": "QUOTA_EXCEEDED", "http_status": 429},
    }
    with pytest.raises(StorageCorruptionError, match="allowlist"):
        Codec().decode(payload)
    with pytest.raises(TypeError):
        Codec(extra_types=(ModelBudgetExhaustedError,))
    with pytest.raises(TypeError):
        Codec(extra_types=(type("SubBudgetError", (ModelBudgetExhaustedError,), {}),))


def test_search_statistics_budget_exhausted_roundtrip_and_default_compat() -> None:
    stats = SearchStatistics(
        budget_limit=5,
        metric_calls=3,
        num_full_val_evals=1,
        stop_reason="GATEWAY_BUDGET",
        iterations=1,
        candidates=1,
        skipped_iterations=0,
        accepted_proposals=0,
        rejected_proposals=0,
        merge_attempts=0,
        merge_accepted=0,
        merge_rejected=0,
        failed_iterations=0,
        unknown_iterations=0,
        budget_exhausted_iterations=1,
    )
    assert _roundtrip(stats) == stats
    encoded = Codec().encode(stats)
    del encoded["fields"]["budget_exhausted_iterations"]
    decoded = Codec().decode(encoded)
    assert isinstance(decoded, SearchStatistics)
    assert decoded.budget_exhausted_iterations == 0


def test_primitives_and_containers_roundtrip() -> None:
    payload = {
        "none": None,
        "bool_true": True,
        "bool_false": False,
        "int_val": 42,
        "float_val": 3.25,
        "str_val": "书评分类",
        "list_val": [1, "two", True, None],
        "tuple_val": (1, "two", (3, 4)),
        "frozenset_val": frozenset({"SUSPECTED_LABEL", "BOUNDARY", "LOW_MARGIN"}),
        "proxy_map": MappingProxyType({"a": 1, "b": (2, 3)}),
        "reserved_key_dict": {"__sprint_type__": "not-a-tag", "x": 1},
    }
    decoded = _roundtrip(payload)
    assert decoded["none"] is None
    assert decoded["bool_true"] is True and type(decoded["bool_true"]) is bool
    assert decoded["bool_false"] is False and type(decoded["bool_false"]) is bool
    assert decoded["int_val"] == 42 and type(decoded["int_val"]) is int
    assert decoded["float_val"] == 3.25
    assert decoded["str_val"] == "书评分类"
    assert decoded["list_val"] == [1, "two", True, None]
    assert type(decoded["list_val"]) is list
    assert decoded["tuple_val"] == (1, "two", (3, 4))
    assert type(decoded["tuple_val"]) is tuple
    assert decoded["frozenset_val"] == frozenset({"SUSPECTED_LABEL", "BOUNDARY", "LOW_MARGIN"})
    assert type(decoded["frozenset_val"]) is frozenset
    assert decoded["proxy_map"] == {"a": 1, "b": (2, 3)}
    assert decoded["reserved_key_dict"] == {"__sprint_type__": "not-a-tag", "x": 1}


def test_tuple_keys_and_strenum_keys_roundtrip() -> None:
    mapping = {
        ("completeness", "SUSPECTED_LABEL"): 5,
        ("completeness", "BOUNDARY"): 12,
        ("targets", "completeness", "A", "recall"): 0.125,
        ("SEARCHING", "task", "gpt-4o"): {"calls": 4},
        PredictionStatus.VALID: 10,
        PredictionStatus.INVALID_LABEL: 2,
    }
    decoded = _roundtrip(mapping)
    assert decoded == mapping
    for key in decoded:
        if isinstance(key, str):
            assert type(key) is PredictionStatus
        else:
            assert type(key) is tuple


def test_frozenset_canonical_ref_is_deterministic() -> None:
    ref_a, bytes_a = encode_object_envelope("task-1", frozenset(["c", "a", "b"]))
    ref_b, bytes_b = encode_object_envelope("task-1", frozenset(["b", "c", "a"]))
    assert ref_a == ref_b
    assert bytes_a == bytes_b


def test_builtin_type_objects_roundtrip_and_nonallowlisted_rejected() -> None:
    for tp in (str, int, float, bool, type(None), list, dict, tuple, frozenset):
        assert _roundtrip(tp) is tp

    rec = _ExplicitExtraRecord(name="review", dtype=str, tags=frozenset({"A"}))
    decoded = _roundtrip(rec, extra_types=(_ExplicitExtraRecord,))
    assert decoded == rec
    assert decoded.dtype is str

    with pytest.raises(SerializationError):
        encode_object_envelope("task-1", _UnlistedRecord)
    with pytest.raises(SerializationError):
        encode_object_envelope("task-1", dspy.Module)


def test_dspy_example_with_inputs_and_prediction_roundtrip() -> None:
    ex_with = dspy.Example(
        {
            "base": "keeps-base-field",
            "sample_id": "s1",
            "review": "《山路》很好读。",
            "synopsis": "",
            "label": "A",
            "metadata": {"tags": frozenset({"BOUNDARY"}), "pair": ("B", "C")},
        }
    ).with_inputs("review", "synopsis", "base")
    ex_none = dspy.Example(review="no inputs set", label="B")
    ex_empty = dspy.Example(review="empty inputs", label="C").with_inputs()
    pred = dspy.Prediction({"base": "pred-base", "label": "A", "score": 0.75})

    decoded_with = _roundtrip(ex_with)
    assert type(decoded_with) is dspy.Example
    assert decoded_with == ex_with
    assert decoded_with._input_keys == {"review", "synopsis", "base"}
    assert decoded_with.inputs().toDict() == {
        "review": "《山路》很好读。",
        "synopsis": "",
        "base": "keeps-base-field",
    }
    assert decoded_with.labels().toDict()["label"] == "A"
    assert decoded_with.metadata["tags"] == frozenset({"BOUNDARY"})
    assert decoded_with.metadata["pair"] == ("B", "C")

    decoded_none = _roundtrip(ex_none)
    assert type(decoded_none) is dspy.Example
    assert decoded_none._input_keys is None

    decoded_empty = _roundtrip(ex_empty)
    assert type(decoded_empty) is dspy.Example
    assert decoded_empty._input_keys == set()

    decoded_pred = _roundtrip(pred)
    assert type(decoded_pred) is dspy.Prediction
    assert decoded_pred == pred
    assert decoded_pred.base == "pred-base"
    assert decoded_pred.label == "A"
    assert float(decoded_pred) == 0.75


def test_contract_and_result_dataclasses_roundtrip() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    ex = dspy.Example(sample_id="s1", review="good", label="A").with_inputs("review")
    dataset = Dataset(train=[ex], validation=[ex], test=[ex], version="v1", group_by=("book_id",))
    eval_ds = dataset.partition("validation")
    policy = EvaluationPolicy(scorers={"completeness": {"matrix": "v1"}}, objectives=("acc",))
    gepa_cfg = GEPAConfig(max_metric_calls=50, seed=7)
    runtime_cfg = RuntimeConfig(num_threads=1, evaluation_num_threads=4)
    signal = TargetSignal(
        profile_id="prof-1",
        probabilities={"A": 0.51, "B": 0.47, "C": 0.02},
        confidence=0.51,
    )
    pred_in = PredictionInput(
        sample_id="s1",
        prediction=dspy.Prediction(label="A"),
        status=PredictionStatus.VALID,
        signals={"completeness": signal},
    )
    pred_rec = PredictionRecord(
        candidate_id="0",
        sample_id="s1",
        entity_ids={"book_id": "b1"},
        gold={"completeness": "A"},
        predicted={"completeness": "A"},
        status=PredictionStatus.VALID,
        score=1.0,
        target_scores={"completeness": 1.0},
        call_ids=("call-1",),
        rationale="Clear",
        signals={"completeness": signal},
    )
    usage = Usage(input_tokens=100, output_tokens=30, reasoning_tokens=0)
    stats = RuntimeStatistics(task_requests=4, reflection_requests=1, attempts=(usage,))
    cand = SearchCandidate(
        candidate_id="0",
        program=None,
        parent_ids=(),
        validation_score=0.9,
        objective_scores={"acc": 0.9},
        validation_sample_scores={"s1": 1.0},
        discovery_metric_calls=1,
        program_id="prog-0",
    )
    iteration = SearchIterationRecord(
        iteration=1,
        branch="mutate",
        parent_ids=("0",),
        minibatches=(("s1",),),
        outcome="accepted",
        candidate_id="1",
    )
    search_res = SearchResult(
        run_id="run-1",
        candidates=(cand,),
        baseline_id="0",
        optimizer_best_id="0",
        seed=7,
        iterations=(iteration,),
        statistics={"evals": 10},
        runtime_statistics=stats,
        sample_sets=None,
    )
    # Earlier Schema v2 snapshots missing optional fields decode defaults cleanly.
    codec = Codec()
    old_search = codec.encode(search_res)
    assert old_search["module"] == "sprint.engine.results"
    del old_search["fields"]["validation_records"]
    del old_search["fields"]["validation_dataset_version"]
    assert codec.decode(old_search) == search_res
    old_config = codec.encode(RuntimeConfig())
    del old_config["fields"]["capture_search_predictions"]
    assert not codec.decode(old_config).capture_search_predictions
    opt_res = OptimizationResult(
        search=search_res,
        evaluation=EvaluationResult(reports={"0": {"score": 0.9}}, comparisons={}),
        runtime_statistics=stats,
    )
    run_rec = RunRecord(
        run_id="run-1",
        mode="run",
        status="SUCCEEDED",
        dataset_version="v1",
        program_id="prog-0",
        has_sample_sets=True,
        request_key="req-1",
    )

    for obj in (
        target,
        dataset,
        eval_ds,
        policy,
        gepa_cfg,
        runtime_cfg,
        signal,
        pred_in,
        pred_rec,
        usage,
        stats,
        cand,
        iteration,
        search_res,
        opt_res,
        run_rec,
    ):
        decoded = _roundtrip(obj)
        assert decoded == obj


def test_live_dspy_module_is_never_serialized() -> None:
    pred_mod = dspy.Predict("review -> label")
    custom_mod = _CustomModule()
    cand_with_mod = SearchCandidate(
        candidate_id="0",
        program=pred_mod,
        parent_ids=(),
        validation_score=1.0,
        objective_scores={},
        validation_sample_scores={},
        discovery_metric_calls=1,
    )
    task_with_mod = ClassificationTask(
        program=custom_mod,
        targets=(ClassificationTarget("t", ("A", "B")),),
        dataset=Dataset(train=[], validation=[]),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=10),
    )
    ex_with_mod = dspy.Example(mod=pred_mod)

    for forbidden in (pred_mod, custom_mod, cand_with_mod, task_with_mod, ex_with_mod):
        with pytest.raises(SerializationError, match="dspy.Module"):
            encode_object_envelope("task-1", forbidden)


def test_disallowed_values_and_nonfinite_floats_rejected() -> None:
    for bad in (
        math.nan,
        math.inf,
        -math.inf,
        {"score": float("nan")},
        lambda x: x,
        _UnlistedRecord(1),
        _UnlistedEnum.A,
        {"a", "b"},
        b"raw-bytes",
        object(),
    ):
        with pytest.raises(SerializationError):
            encode_object_envelope("task-1", bad)


def test_decode_rejects_unallowlisted_classes_and_tampered_envelopes() -> None:
    codec = Codec()
    # Craft a valid envelope wrapping a malicious/non-allowlisted dataclass reference.
    malicious_payloads = [
        {"__sprint_type__": "dataclass", "module": "os", "name": "system", "fields": {}},
        {"__sprint_type__": "dataclass", "module": "builtins", "name": "eval", "fields": {}},
        {
            "__sprint_type__": "dataclass",
            "module": "sprint.engine.storage",
            "name": "RLock",
            "fields": {},
        },
        {
            "__sprint_type__": "dataclass",
            "module": "sprint.engine._contracts",
            "name": "ClassificationTarget",
            "fields": {
                "name": "t",
                "labels": {"__sprint_type__": "tuple", "items": ["A"]},
                "extra": 1,
            },
        },
        {
            "__sprint_type__": "enum",
            "module": "sprint.engine.results",
            "name": "PredictionStatus",
            "value": "NOT_A_REAL_STATUS",
        },
        {"__sprint_type__": "builtin_type", "name": "object"},
        {"__sprint_type__": "unknown_tag"},
    ]
    for payload in malicious_payloads:
        with pytest.raises(StorageCorruptionError):
            codec.decode(payload)

    # Valid envelope tampered in various ways.
    ref, raw = encode_object_envelope("task-1", {"ok": 1})
    env = json.loads(raw.decode("utf-8"))

    # Wrong task_id
    with pytest.raises(StorageCorruptionError):
        decode_object_envelope("task-2", ref, raw)

    # Wrong key
    with pytest.raises(StorageCorruptionError):
        decode_object_envelope("task-1", "obj:v2:" + "0" * 64, raw)

    # Unsupported schema_version
    bad_ver = dict(env, schema_version=99)
    with pytest.raises(StorageCorruptionError):
        decode_object_envelope("task-1", ref, json.dumps(bad_ver).encode("utf-8"))

    # Tampered payload without updating sha256
    bad_payload = dict(env, payload={"ok": 2})
    with pytest.raises(StorageCorruptionError):
        decode_object_envelope("task-1", ref, json.dumps(bad_payload).encode("utf-8"))

    # Duplicate JSON keys
    dup_json = b'{"a": 1, "a": 2}'
    with pytest.raises(StorageCorruptionError):
        decode_object_envelope("task-1", ref, dup_json)

    # Non-finite JSON constant
    nan_json = b'{"schema_version": 1, "payload": NaN}'
    with pytest.raises(StorageCorruptionError):
        decode_object_envelope("task-1", ref, nan_json)


def test_root_envelope_validation_and_integrity() -> None:
    root = empty_root()
    assert {"specs", "programs", "definition"}.issubset(root.keys())
    assert "models" not in root
    root["specs"]["s1"] = "obj:v2:" + "c" * 64
    root["programs"]["p1"] = "obj:v2:" + "e" * 64
    root["runs"]["r2"] = "obj:v2:" + "a" * 64
    root["runs"]["r1"] = "obj:v2:" + "b" * 64
    raw = encode_root_envelope("task-1", root)
    decoded = decode_root_envelope("task-1", raw)
    # Insertion order inside root sections must be preserved!
    assert list(decoded["runs"].keys()) == ["r2", "r1"]
    assert decoded["specs"] == {"s1": "obj:v2:" + "c" * 64}
    assert decoded["programs"] == {"p1": "obj:v2:" + "e" * 64}

    with pytest.raises(StorageCorruptionError):
        decode_root_envelope("other-task", raw)

    tampered = raw.replace(b'"r2"', b'"r3"')
    with pytest.raises(StorageCorruptionError):
        decode_root_envelope("task-1", tampered)


def test_real_sibling_domain_dataclasses_roundtrip_without_extra_types() -> None:
    from sprint.engine.assets import SpecDefinition, export_spec
    from sprint.engine.diagnostics import DiagnosticPolicy, diagnose_dataset
    from sprint.engine.metrics import (
        F1,
        Accuracy,
        BusinessUtility,
        EvaluationAccumulator,
        EvaluationComparison,
        EvaluationReport,
        MacroF1,
        Precision,
        Recall,
        ValidOutputRate,
    )
    from sprint.engine.program import (
        ClassificationProgramBuilder,
        ClassificationProgramSpec,
        InputSpec,
    )
    from sprint.engine.scoring import MatrixScorer, WeightedAverageAggregator

    target = ClassificationTarget("completeness", ("A", "B", "C"))
    spec = ClassificationProgramSpec(
        instructions="Classify completeness.",
        inputs=(
            InputSpec("review", str, "reader review"),
            InputSpec("synopsis", str | None, "optional synopsis"),
        ),
        target=target,
        enable_rationale_output=True,
        enable_confidence_output=True,
    )
    definition = SpecDefinition(
        definition_id="def-v1",
        feature_version="feat-v1",
        label_versions={"completeness": "lbl-v1"},
        targets=(target,),
        spec=spec,
    )
    prog = ClassificationProgramBuilder.build(spec, temperature=0.0)
    asset = export_spec(prog, spec_id="spec-seed", definition=definition)

    scorer = MatrixScorer(
        {
            "A": {"A": 1.0, "B": 0.4, "C": 0.0},
            "B": {"A": 0.3, "B": 1.0, "C": 0.2},
            "C": {"A": 0.0, "B": 0.2, "C": 1.0},
        }
    )
    aggregator = WeightedAverageAggregator({"completeness": 1.0})
    policy = EvaluationPolicy(
        scorers={"completeness": scorer},
        aggregator=aggregator,
        objectives=(Accuracy(target), Precision(target, "A"), Recall(target, "C"), BusinessUtility()),
        additional_metrics=(F1(target, "B"), MacroF1(target), ValidOutputRate()),
    )

    ex = dspy.Example(sample_id="s1", review="great", synopsis="", label="A").with_inputs(
        "review", "synopsis"
    )
    rec = PredictionRecord(
        candidate_id="0",
        sample_id="s1",
        entity_ids={"book_id": "b1"},
        gold={"completeness": "A"},
        predicted={"completeness": "A"},
        status=PredictionStatus.VALID,
        score=1.0,
        target_scores={"completeness": 1.0},
    )
    acc = EvaluationAccumulator((target,))
    acc.add(rec)
    stats = acc.finalize(records=(rec,))
    report = EvaluationReport(
        run_id="eval-1",
        search_run_id=None,
        candidate_id="0",
        prediction_source="program",
        dataset_version="v1",
        split="train",
        total_count=stats.total_count,
        valid_count=stats.valid_count,
        invalid_count=stats.invalid_count,
        valid_output_rate=stats.valid_output_rate,
        mean_score=stats.mean_score,
        exact_match_accuracy=stats.exact_match_accuracy,
        targets=stats.targets,
        custom_metrics={"macro_f1": None},
        runtime_statistics=RuntimeStatistics(task_requests=1),
        records=(rec,),
    )
    comparison = EvaluationComparison(
        baseline=("eval-1", "0"),
        candidate=("eval-2", "1"),
        both_correct=1,
        fixed=0,
        regressed=0,
        both_wrong=0,
        mean_score_delta=0.0,
        metric_deltas={("targets", "completeness", "A", "recall"): 0.0},
    )
    diag_policy = DiagnosticPolicy(
        version="diag-v1",
        min_support={("completeness", "C"): 5},
        max_margin={("completeness", "prof-1"): 0.1},
    )
    eval_ds = Dataset(train=[ex], validation=[ex], version="v1").partition("train")
    diag_report = diagnose_dataset(dataset=eval_ds, targets=(target,), policy=diag_policy)

    # Every real sibling dataclass must round-trip with the default allowlist (no extra_types)!
    for obj in (definition, asset, policy, report, comparison, diag_policy, diag_report):
        decoded = _roundtrip(obj)
        assert decoded == obj


def test_removed_replay_plan_wire_envelope_fails_closed_and_stateless_eval_preserved() -> None:
    import sprint.engine as se
    from sprint.engine._evaluation import DatasetEvaluator

    assert not hasattr(se, "ReplayPlan")
    assert not hasattr(se.Task, "replay")
    assert ("sprint.engine.plans", "ReplayPlan", "dataclass") not in WIRE_TYPES

    # Crafted ReplayPlan wire envelope must fail closed per INV-003 / INV-015.
    raw_value = {
        TYPE_TAG: "dataclass",
        "module": "sprint.engine.plans",
        "name": "ReplayPlan",
        "fields": {},
    }
    payload_bytes = json.dumps(raw_value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(payload_bytes).hexdigest()
    key = f"{OBJECT_REF_PREFIX}{digest}"
    encoded = json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "kind": "object",
            "task_id": "task-1",
            "key": key,
            "sha256": digest,
            "payload": raw_value,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    with pytest.raises(StorageCorruptionError, match="not in the deserialization allowlist"):
        decode_object_envelope("task-1", key, encoded)

    # Stateless DatasetEvaluator.evaluate_predictions works with zero LM / storage writes.
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    ex = dspy.Example(sample_id="s1", review="good", label="A").with_inputs("review")
    ds = Dataset(train=[ex], validation=[ex], version="v1").partition("validation")
    report = DatasetEvaluator((target,)).evaluate_predictions(
        ds,
        predictions=(PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),),
    )
    assert report.mean_score == 1.0
    assert report.runtime_statistics.task_requests == 0


def test_partial_run_state_legacy_inline_and_ref_backed_roundtrip() -> None:
    from sprint.engine._managed import PartialRunState

    search = SearchResult(
        run_id="run-1",
        candidates=(),
        baseline_id="0",
        optimizer_best_id=None,
        seed=0,
        iterations=(),
        statistics=None,
        runtime_statistics=RuntimeStatistics(),
    )
    codec = Codec()

    # Ref-backed PartialRunState encodes and decodes with search_ref preserved.
    ref_state = PartialRunState(search=None, search_ref=f"{OBJECT_REF_PREFIX}{'a' * 64}")
    assert codec.decode(codec.encode(ref_state)) == ref_state

    # Legacy inline PartialRunState payload omitting search_ref still decodes cleanly.
    inline_state = PartialRunState(search=search, runtime_statistics=search.runtime_statistics)
    legacy_encoded = codec.encode(inline_state)
    legacy_encoded["fields"].pop("search_ref", None)
    assert "search_ref" not in legacy_encoded["fields"]
    decoded_legacy = codec.decode(legacy_encoded)
    assert decoded_legacy == inline_state
    assert decoded_legacy.search == search
    assert decoded_legacy.search_ref is None
