"""Unit tests for the safe allowlisted dataclass JSON codec and object envelopes."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import dspy
import pytest
from dspy.lm15 import Usage

from sprint.engine._contracts import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    EvaluationPolicy,
    GEPAConfig,
    RuntimeConfig,
)
from sprint.engine._persistence import (
    Codec,
    decode_object_envelope,
    decode_root_envelope,
    empty_root,
    encode_object_envelope,
    encode_root_envelope,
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
from sprint.engine.storage import SerializationError, StorageCorruptionError
from sprint.engine.tasks import RunRecord


@pytest.mark.parametrize("value", [RuntimeConfig(), PredictionStatus.VALID])
def test_namespace_rename_preserves_v1_type_ids(value):
    codec = Codec()
    encoded = codec.encode(value)
    assert encoded["module"] == type(value).__module__.replace("sprint.engine", "classification_engine")
    assert codec.decode(encoded) == value
    assert codec.encode(codec.decode(encoded)) == encoded
    for module in ("sprint.utils", "sprintXengine.results", "classification_engine_extra"):
        with pytest.raises(StorageCorruptionError, match="allowlist"):
            codec.decode({**encoded, "module": module})


@dataclass(frozen=True)
class _UnlistedRecord:
    value: int


@dataclass(frozen=True)
class _ExplicitExtraRecord:
    name: str
    dtype: type
    tags: frozenset[str]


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
        "reserved_key_dict": {"__ce_type__": "not-a-tag", "x": 1},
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
    assert decoded["reserved_key_dict"] == {"__ce_type__": "not-a-tag", "x": 1}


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
    # v1 snapshots from before opt-in capture contain neither field.
    codec = Codec()
    old_search = codec.encode(search_res)
    assert old_search["module"] == "classification_engine.results"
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
        {"__ce_type__": "dataclass", "module": "os", "name": "system", "fields": {}},
        {"__ce_type__": "dataclass", "module": "builtins", "name": "eval", "fields": {}},
        {
            "__ce_type__": "dataclass",
            "module": "sprint.engine.storage",
            "name": "RLock",
            "fields": {},
        },
        {
            "__ce_type__": "dataclass",
            "module": "sprint.engine._contracts",
            "name": "ClassificationTarget",
            "fields": {"name": "t", "labels": {"__ce_type__": "tuple", "items": ["A"]}, "extra": 1},
        },
        {
            "__ce_type__": "enum",
            "module": "sprint.engine.results",
            "name": "PredictionStatus",
            "value": "NOT_A_REAL_STATUS",
        },
        {"__ce_type__": "builtin_type", "name": "object"},
        {"__ce_type__": "unknown_tag"},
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
        decode_object_envelope("task-1", "obj:v1:" + "0" * 64, raw)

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
    root["runs"]["r2"] = "obj:v1:" + "a" * 64
    root["runs"]["r1"] = "obj:v1:" + "b" * 64
    raw = encode_root_envelope("task-1", root)
    decoded = decode_root_envelope("task-1", raw)
    # Insertion order inside root sections must be preserved!
    assert list(decoded["runs"].keys()) == ["r2", "r1"]

    with pytest.raises(StorageCorruptionError):
        decode_root_envelope("other-task", raw)

    tampered = raw.replace(b'"r2"', b'"r3"')
    with pytest.raises(StorageCorruptionError):
        decode_root_envelope("task-1", tampered)


def test_real_sibling_domain_dataclasses_roundtrip_without_extra_types() -> None:
    from sprint.engine.assets import ProgramDefinition, export_program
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
    definition = ProgramDefinition(
        definition_id="def-v1",
        feature_version="feat-v1",
        label_versions={"completeness": "lbl-v1"},
        targets=(target,),
        spec=spec,
    )
    prog = ClassificationProgramBuilder.build(spec, temperature=0.0)
    asset = export_program(prog, program_id="prog-seed", definition=definition)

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
