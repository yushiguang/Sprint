"""Unit tests for safe program asset export, JSON roundtrip, restoration and verification."""

from __future__ import annotations

import dataclasses
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import dspy
import pytest
from dspy.utils import DummyLM

from sprint.engine._contracts import ClassificationTarget, ModelProfile, Program
from sprint.engine.assets import (
    SCHEMA_VERSION,
    AssetCompatibilityError,
    AssetError,
    AssetSerializationError,
    ClassificationSpec,
    ProgramFactoryRegistry,
    SpecContract,
    SpecDefinition,
    bind_program,
    build_verification_cases,
    deserialize_spec,
    export_spec,
    restore_spec,
    serialize_spec,
    verify_spec,
)
from sprint.engine.program import (
    ClassificationProgramBuilder,
    ClassificationProgramSpec,
    InputSpec,
)


def _target() -> ClassificationTarget:
    return ClassificationTarget("completeness", ("A", "B", "C"))


class TwoStep(dspy.Module):
    def __init__(self, *, temperature: float = 0.0) -> None:
        super().__init__()
        self.standalone = dspy.Predict("review -> is_complete: bool", temperature=temperature)
        self.repair = dspy.Predict("review, synopsis -> label", temperature=temperature)

    def forward(self, review: str, synopsis: str) -> dspy.Prediction:
        if self.standalone(review=review).is_complete:
            return dspy.Prediction(label="A")
        return self.repair(review=review, synopsis=synopsis)


class SwappedTwoStep(dspy.Module):
    """Incompatible factory that swaps review and synopsis order (DSPy 3.5.1 zip trap)."""

    def __init__(self, *, temperature: float = 0.0) -> None:
        super().__init__()
        self.standalone = dspy.Predict("review -> is_complete: bool", temperature=temperature)
        self.repair = dspy.Predict("synopsis, review -> label", temperature=temperature)

    def forward(self, review: str, synopsis: str) -> dspy.Prediction:
        if self.standalone(review=review).is_complete:
            return dspy.Prediction(label="A")
        return self.repair(review=review, synopsis=synopsis)


def test_plain_predict_roundtrip_without_explicit_definition() -> None:
    """Plain dspy.Predict('review, synopsis -> label') works with definition=None for scripted workflow."""
    original = dspy.Predict("review, synopsis -> label", temperature=0.4)
    original.signature = original.signature.with_instructions("Judge completeness carefully.")
    original.demos = [
        dspy.Example(review="Mountain Road reads well.", synopsis="", label="A").with_inputs(
            "review", "synopsis"
        )
    ]
    # Simulate runtime artifacts that must NEVER be exported
    original.traces = [("fake_trace",)]
    original.train = ["private_train_row"]
    original.lm = DummyLM([{"label": "A"}])

    asset = export_spec(
        original,
        spec_id="spec-plain-0",
        search_run_id="search-1",
        candidate_id="1",
    )
    assert isinstance(asset, ClassificationSpec)
    assert asset.spec_id == "spec-plain-0"
    assert asset.search_run_id == "search-1"
    assert asset.candidate_id == "1"
    assert asset.definition_id is None

    # Dataclass fields are directly JSON-serializable via dataclasses.asdict
    raw_asdict = json.dumps(dataclasses.asdict(asset))
    assert "private_train_row" not in raw_asdict
    assert "fake_trace" not in raw_asdict

    # Strict serialize / deserialize roundtrip
    raw_json = serialize_spec(asset)
    reloaded = deserialize_spec(raw_json)
    assert reloaded == asset

    restored = restore_spec(reloaded)
    assert isinstance(restored, dspy.Predict)
    assert restored is not original
    assert restored.lm is None
    assert restored.traces == []
    assert restored.train == []
    assert restored.config == {"temperature": 0.4}
    assert restored.signature.instructions == "Judge completeness carefully."

    adapter = dspy.JSONAdapter()
    sample_inputs = {"review": "That one is better.", "synopsis": "Only Ferry."}
    assert adapter.format(restored.signature, restored.demos, sample_inputs) == adapter.format(
        original.signature, original.demos, sample_inputs
    )

    # Fixture verification against original
    cases = build_verification_cases(
        original,
        cases=[("c1", sample_inputs, [{"label": "B"}])],
        profile="task-profile-v1",
    )
    report = verify_spec(restored, spec=reloaded, cases=cases)
    assert report.structure_verified is True
    assert report.rendering_verified is True
    assert report.cases_checked == 1


def test_standard_spec_definition_roundtrip_and_incompatibility_checks() -> None:
    target = _target()
    spec = ClassificationProgramSpec(
        instructions="Seed rule.",
        inputs=(InputSpec("review", str, "Reader review"), InputSpec("synopsis", str, "Synopsis")),
        target=target,
        enable_rationale_output=True,
        rationale_instructions="One short sentence.",
        enable_confidence_output=True,
    )
    definition = SpecDefinition(
        definition_id="review-single-v3",
        feature_version="review-fields-v2",
        label_versions={target.name: "meaning-v1"},
        targets=(target,),
        spec=spec,
    )
    program = ClassificationProgramBuilder.build(spec, temperature=0.1)
    # Candidate mutates instructions after GEPA search
    program.signature = program.signature.with_instructions("Evolved GEPA rule: inspect review first.")

    asset = export_spec(
        program,
        spec_id="spec-std-1",
        definition=definition,
        search_run_id="search-7",
        candidate_id="1",
    )
    reloaded = deserialize_spec(serialize_spec(asset))

    # Restore with explicit definition
    restored = restore_spec(reloaded, definition=definition)
    assert restored.signature.instructions == "Evolved GEPA rule: inspect review first."
    assert restored.config == {"temperature": 0.1}
    assert tuple(restored.signature.output_fields.keys()) == ("rationale", "label", "confidence")

    # Restore without re-passing definition also works from embedded spec_data
    restored_no_def = restore_spec(reloaded)
    assert restored_no_def.signature.instructions == "Evolved GEPA rule: inspect review first."

    # Verification without fixtures marks structure_verified=True, rendering_verified=False
    report = verify_spec(restored, spec=reloaded)
    assert report.structure_verified is True
    assert report.rendering_verified is False

    # Reject reordered inputs in a mutated definition
    reordered_spec = ClassificationProgramSpec(
        instructions="Seed rule.",
        inputs=(InputSpec("synopsis", str, "Synopsis"), InputSpec("review", str, "Reader review")),
        target=target,
        enable_rationale_output=True,
        rationale_instructions="One short sentence.",
        enable_confidence_output=True,
    )
    bad_def = SpecDefinition(
        definition_id="review-single-v3",
        feature_version="review-fields-v2",
        label_versions={target.name: "meaning-v1"},
        targets=(target,),
        spec=reordered_spec,
    )
    with pytest.raises(AssetCompatibilityError, match="field names/order mismatch"):
        restore_spec(reloaded, definition=bad_def)

    # Reject label version mismatch
    bad_label_ver = SpecDefinition(
        definition_id="review-single-v3",
        feature_version="review-fields-v2",
        label_versions={target.name: "meaning-v2"},
        targets=(target,),
        spec=spec,
    )
    with pytest.raises(AssetCompatibilityError, match="label_versions mismatch"):
        restore_spec(reloaded, definition=bad_label_ver)


def test_custom_module_factory_registry_swapped_fields_and_information_isolation() -> None:
    target = _target()
    definition = SpecDefinition(
        definition_id="two-step-v1",
        feature_version="review-fields-v2",
        label_versions={target.name: "meaning-v1"},
        targets=(target,),
        factory_id="two_step_v1",
        factory_kwargs={"temperature": 0.2},
    )
    original = TwoStep(temperature=0.2)
    original.standalone.signature = original.standalone.signature.with_instructions(
        "Judge standalone completeness only."
    )
    original.repair.signature = original.repair.signature.with_instructions(
        "Pick B if synopsis uniquely resolves, else C."
    )

    # Exporting custom module without definition must fail
    with pytest.raises(AssetCompatibilityError, match="requires a SpecDefinition"):
        export_spec(original, spec_id="bad-custom")

    asset = export_spec(
        original,
        spec_id="spec-two-step-1",
        definition=definition,
        search_run_id="search-9",
        candidate_id="2",
    )

    # Missing factory registry rejected
    with pytest.raises(AssetCompatibilityError, match="factory registry"):
        restore_spec(asset, definition=definition)

    # Swapped fields factory rejected BEFORE loading state (prevents DSPy zip silent prefix swap)
    bad_registry = ProgramFactoryRegistry({"two_step_v1": SwappedTwoStep})
    with pytest.raises(AssetCompatibilityError, match="field names/order mismatch"):
        restore_spec(asset, definition=definition, factories=bad_registry)

    # Factory that binds an LM rejected
    def lm_binding_factory(**kwargs):
        mod = TwoStep(**kwargs)
        mod.standalone.lm = DummyLM([{"is_complete": True}])
        return mod

    with pytest.raises(AssetCompatibilityError, match="explicitly bound LM"):
        restore_spec(asset, definition=definition, factories={"two_step_v1": lm_binding_factory})

    # Reversed predictor parameter order in asset still binds strictly by predictor name
    reversed_asset = dataclasses.replace(asset, predictors=tuple(reversed(asset.predictors)))
    registry = ProgramFactoryRegistry({"two_step_v1": TwoStep})
    restored = restore_spec(reversed_asset, definition=definition, factories=registry)

    # Verify TwoStep short-circuit and information isolation offline
    lm = DummyLM([{"is_complete": True}, {"is_complete": False}, {"label": "B"}])
    with dspy.context(lm=lm, adapter=dspy.JSONAdapter(), disable_history=False):
        p1 = restored(review="Ferry has great prose.", synopsis="MUST_NOT_LEAK")
        p2 = restored(review="This one has great prose.", synopsis="Only Mountain Road.")
    assert p1.label == "A" and p2.label == "B"
    assert len(lm.history) == 3
    for entry, name in zip(lm.history, ("standalone", "standalone", "repair"), strict=True):
        joined = str(entry["messages"])
        assert "MUST_NOT_LEAK" not in joined
        assert ("Only Mountain Road." in joined) == (name == "repair")

    cases = build_verification_cases(
        original,
        cases=[
            ("short-circuit", {"review": "Ferry is great.", "synopsis": "HIDDEN"}, [{"is_complete": True}]),
            (
                "repair-branch",
                {"review": "This is great.", "synopsis": "Only Ferry."},
                [{"is_complete": False}, {"label": "B"}],
            ),
        ],
    )
    report = verify_spec(restored, spec=asset, cases=cases)
    assert report.structure_verified is True and report.rendering_verified is True


def test_restore_program_rejects_conflicting_factory_kwargs_before_invoking_factory() -> None:
    target = _target()

    class BehavioralTwoStep(TwoStep):
        def __init__(self, *, mode: str = "strict") -> None:
            super().__init__(temperature=0.0)
            self.mode = mode

    orig_def = SpecDefinition(
        definition_id="behav-v1",
        feature_version="review-fields-v2",
        label_versions={target.name: "meaning-v1"},
        targets=(target,),
        factory_id="behav_two_step",
        factory_kwargs={"mode": "strict"},
    )
    asset = export_spec(
        BehavioralTwoStep(mode="strict"),
        spec_id="spec-behav-1",
        definition=orig_def,
    )

    conflicting_def = SpecDefinition(
        definition_id="behav-v1",
        feature_version="review-fields-v2",
        label_versions={target.name: "meaning-v1"},
        targets=(target,),
        factory_id="behav_two_step",
        factory_kwargs={"mode": "lenient"},
    )

    invocations = 0

    def tracked_factory(**kwargs):
        nonlocal invocations
        invocations += 1
        return BehavioralTwoStep(**kwargs)

    with pytest.raises(AssetCompatibilityError, match="factory_kwargs mismatch"):
        restore_spec(asset, definition=conflicting_def, factories={"behav_two_step": tracked_factory})
    assert invocations == 0


def test_safe_deserialization_rejects_pickle_duplicates_nan_unknown_fields_and_credentials() -> None:
    p = dspy.Predict("review -> label")
    asset = export_spec(p, spec_id="spec-safe-0")
    raw = serialize_spec(asset)

    # Pickle rejected
    with pytest.raises(AssetSerializationError, match="Pickle"):
        deserialize_spec(pickle.dumps(asset))

    # Oversized payload rejected
    with pytest.raises(AssetSerializationError, match="max_bytes"):
        deserialize_spec(raw, max_bytes=32)

    # Duplicate JSON keys rejected
    dup_json = '{"spec_id": "a", "spec_id": "b"}'
    with pytest.raises(AssetSerializationError, match="Duplicate JSON key"):
        deserialize_spec(dup_json)

    # Non-finite NaN / Infinity rejected
    nan_json = raw.replace('"schema_version": 2', '"schema_version": NaN')
    with pytest.raises(AssetSerializationError, match="Non-finite"):
        deserialize_spec(nan_json)

    # Unknown top-level field rejected
    parsed = json.loads(raw)
    parsed["__import__"] = "os.system"
    with pytest.raises(AssetSerializationError, match="Unknown field"):
        deserialize_spec(json.dumps(parsed))

    # Unsupported schema_version rejected
    bad_ver = json.loads(raw)
    bad_ver["schema_version"] = 99
    with pytest.raises(AssetCompatibilityError, match="schema_version"):
        deserialize_spec(json.dumps(bad_ver))

    # Bool passed for int schema_version rejected
    bool_ver = json.loads(raw)
    bool_ver["schema_version"] = True
    with pytest.raises(AssetSerializationError, match="schema_version"):
        deserialize_spec(json.dumps(bool_ver))

    # Credential keys in predictor config rejected on export AND deserialization
    bad_pred = dspy.Predict("review -> label", api_key="sk-secret")
    with pytest.raises(AssetSerializationError, match="forbidden"):
        export_spec(bad_pred, spec_id="cred-fail")

    bad_cfg = json.loads(raw)
    bad_cfg["contract"]["predictors"][0]["config"] = {"base_url": "https://internal.example"}
    with pytest.raises(AssetSerializationError, match="forbidden"):
        deserialize_spec(json.dumps(bad_cfg))

    # Unrecoverable dspy.Image demo rejected on export (no silent drop!)
    img_pred = dspy.Predict(
        dspy.Signature({"cover": (dspy.Image, dspy.InputField()), "label": (str, dspy.OutputField())})
    )
    img_pred.demos = [dspy.Example(cover=dspy.Image(url="https://example.com/1.png"), label="A")]
    with pytest.raises(AssetSerializationError, match="dspy.Image"):
        export_spec(img_pred, spec_id="img-demo")


def test_cross_process_gepa_candidate_restoration() -> None:
    """Reproduces restoration.mdx: restores non-best_idx GEPA candidate in a fresh subprocess from JSON."""

    def row(review: str, label: str) -> dspy.Example:
        return dspy.Example(review=review, label=label).with_inputs("review")

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        return dspy.Prediction(score=float(pred.label == gold.label), feedback=f"Expected {gold.label}")

    optimizer = dspy.GEPA(
        metric=metric,
        max_metric_calls=4,
        num_threads=1,
        track_stats=True,
        use_merge=False,
        reflection_minibatch_size=1,
        reflection_lm=DummyLM([{"new_instruction": "Inspect review evidence first."}]),
        gepa_kwargs={"cache_evaluation": False},
    )
    with dspy.context(
        lm=DummyLM([{"label": x} for x in "AACA"]),
        adapter=dspy.JSONAdapter(),
        disable_history=True,
    ):
        best = optimizer.compile(
            student=dspy.Predict("review -> label"),
            trainset=[row("That one is better.", "C")],
            valset=[row("Mountain Road is short.", "A")],
        )

    details = best.detailed_results
    assert details.best_idx == 0 and details.parents == [[None], [0]]
    chosen = details.candidates[1]

    asset = export_spec(
        chosen,
        spec_id="gepa-cand-1",
        search_run_id="search-7",
        candidate_id="1",
    )
    inputs = {"review": "This edition is longer."}
    expected_prompt = dspy.JSONAdapter().format(chosen.signature, chosen.demos, inputs)

    worker_payload = {
        "asset_json": serialize_spec(asset),
        "inputs": inputs,
        "expected_system": expected_prompt.system,
        "expected_user": expected_prompt.messages[0].parts[0].text,
    }
    worker_code = """
import json, sys, dspy
from dspy.utils import DummyLM
from sprint.engine.assets import deserialize_spec, restore_spec

data = json.load(sys.stdin)
asset = deserialize_spec(data["asset_json"])
assert asset.spec_id == "gepa-cand-1"
assert asset.search_run_id == "search-7" and asset.candidate_id == "1"
restored = restore_spec(asset)
assert restored.lm is None
adapter = dspy.JSONAdapter()
actual = adapter.format(restored.signature, restored.demos, data["inputs"])
assert actual.system == data["expected_system"]
assert actual.messages[0].parts[0].text == data["expected_user"]
with dspy.context(lm=DummyLM([{"label": "C"}]), adapter=adapter, disable_history=True):
    pred = restored(**data["inputs"])
assert pred.label == "C"
"""
    src_path = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_path + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(
        [sys.executable, "-c", worker_code],
        input=json.dumps(worker_payload),
        text=True,
        check=True,
        timeout=20,
        env=env,
    )


def test_three_layer_spec_profile_program_roundtrip_and_inheritance() -> None:
    """Verifies ClassificationSpec x ModelProfile -> Program, JSON roundtrip, INV-010, INV-015, and inheritance."""
    assert SCHEMA_VERSION == 2
    import sprint.engine.assets as assets_mod

    assert not hasattr(assets_mod, "ProgramAsset")

    target = _target()
    definition = SpecDefinition(
        definition_id="two-step-v2",
        feature_version="review-fields-v2",
        label_versions={target.name: "meaning-v2"},
        targets=(target,),
        factory_id="two_step_v2",
        factory_kwargs={"temperature": 0.0},
    )

    # Parent module carries instructions + validated demos on BOTH predictors
    parent_module = TwoStep(temperature=0.0)
    parent_module.standalone.signature = parent_module.standalone.signature.with_instructions(
        "Parent standalone rule."
    )
    parent_module.standalone.demos = [
        dspy.Example(review="Complete standalone review.", is_complete=True).with_inputs("review")
    ]
    parent_module.repair.signature = parent_module.repair.signature.with_instructions(
        "Parent repair rule."
    )
    parent_module.repair.demos = [
        dspy.Example(review="This one is great.", synopsis="Only Ferry.", label="B").with_inputs(
            "review", "synopsis"
        )
    ]

    parent_spec = export_spec(
        parent_module,
        spec_id="spec-parent-0",
        definition=definition,
        search_run_id="search-1",
        candidate_id="0",
    )
    assert isinstance(parent_spec, ClassificationSpec)
    assert isinstance(parent_spec.contract, SpecContract)
    assert parent_spec.schema_version == 2
    assert not hasattr(parent_spec, "profile_id")

    # Digest is deterministic and invariant to identity metadata & predictor ordering
    reordered_parent = dataclasses.replace(
        parent_spec,
        spec_id="spec-parent-copy",
        search_run_id="search-999",
        candidate_id="42",
        predictors=tuple(reversed(parent_spec.predictors)),
    )
    assert reordered_parent.spec_digest == parent_spec.spec_digest

    # Bind the SAME ClassificationSpec with TWO distinct ModelProfiles -> two Programs
    profile_a = ModelProfile(
        profile_id="gpt-det-v1",
        endpoint_id="openai-main",
        model="gpt-4.1-mini",
        temperature=0.0,
        max_tokens=256,
    )
    profile_b = ModelProfile(
        profile_id="gpt-warm-v1",
        endpoint_id="azure-proxy",
        model="gpt-4.1-mini",
        temperature=0.7,
        max_tokens=256,
    )
    program_a = bind_program("prog-a", parent_spec, profile_a)
    program_b = bind_program("prog-b", parent_spec, profile_b)
    assert isinstance(program_a, Program) and isinstance(program_b, Program)
    assert program_a.spec_id == program_b.spec_id == parent_spec.spec_id
    assert program_a.spec_digest == program_b.spec_digest == parent_spec.spec_digest
    assert program_a.model_profile_id == "gpt-det-v1"
    assert program_b.model_profile_id == "gpt-warm-v1"
    assert program_a.model_profile_digest != program_b.model_profile_digest

    # Reject binding wrong types
    with pytest.raises(AssetError, match="ClassificationSpec"):
        bind_program("bad", object(), profile_a)  # type: ignore[arg-type]
    with pytest.raises(AssetError, match="ModelProfile"):
        bind_program("bad", parent_spec, "gpt-det-v1")  # type: ignore[arg-type]

    # Child candidate cloned from restored parent mutates ONLY standalone instructions
    registry = ProgramFactoryRegistry({"two_step_v2": TwoStep})
    child_module = restore_spec(parent_spec, definition=definition, factories=registry)
    child_module.standalone.signature = child_module.standalone.signature.with_instructions(
        "Child standalone rule: prefer explicit book titles."
    )
    child_spec = export_spec(
        child_module,
        spec_id="spec-child-1",
        definition=definition,
        search_run_id="search-1",
        candidate_id="1",
    )
    assert child_spec.contract == parent_spec.contract
    assert child_spec.spec_digest != parent_spec.spec_digest
    by_name = {pa.name: pa for pa in child_spec.predictors}
    parent_by_name = {pa.name: pa for pa in parent_spec.predictors}
    assert by_name["standalone"].instructions == "Child standalone rule: prefer explicit book titles."
    # Inherited demos on mutated predictor and inherited instructions+demos on untouched predictor
    assert by_name["standalone"].demos == parent_by_name["standalone"].demos
    assert by_name["repair"].instructions == parent_by_name["repair"].instructions
    assert by_name["repair"].demos == parent_by_name["repair"].demos

    # Strict JSON roundtrip & rejection checks
    raw_spec = serialize_spec(child_spec)
    reloaded = deserialize_spec(raw_spec)
    assert reloaded == child_spec
    assert reloaded.spec_digest == child_spec.spec_digest

    # Reject v1 schema_version
    v1_payload = json.loads(raw_spec)
    v1_payload["schema_version"] = 1
    with pytest.raises(AssetCompatibilityError, match="schema_version"):
        deserialize_spec(json.dumps(v1_payload))

    # Reject profile_id leaking into ClassificationSpec payload
    with_profile = json.loads(raw_spec)
    with_profile["profile_id"] = "gpt-det-v1"
    with pytest.raises(AssetSerializationError, match="Unknown field"):
        deserialize_spec(json.dumps(with_profile))

    # Reject pickle, duplicate keys, and NaN
    with pytest.raises(AssetSerializationError, match="Pickle"):
        deserialize_spec(pickle.dumps(child_spec))
    with pytest.raises(AssetSerializationError, match="Duplicate JSON key"):
        deserialize_spec('{"spec_id": "a", "spec_id": "b"}')
    with pytest.raises(AssetSerializationError, match="Non-finite"):
        deserialize_spec(raw_spec.replace('"schema_version": 2', '"schema_version": NaN'))

    # Secret & URL rejection (INV-015) on ClassificationSpec and ModelProfile
    with pytest.raises(AssetSerializationError, match="forbidden"):
        export_spec(dspy.Predict("review -> label", api_key="sk-secret"), spec_id="bad-secret")
    with pytest.raises(AssetSerializationError, match="forbidden"):
        export_spec(
            dspy.Predict("review -> label", base_url="https://proxy.example/v1"),
            spec_id="bad-url-key",
        )
    with pytest.raises(AssetSerializationError, match="forbidden"):
        export_spec(
            dspy.Predict("review -> label", note="https://proxy.example/v1"),
            spec_id="bad-url-value",
        )
    with pytest.raises(ValueError, match="URL"):
        ModelProfile(
            profile_id="bad-url",
            endpoint_id="https://proxy.example/v1",
            model="gpt-4.1-mini",
        )
    with pytest.raises(ValueError, match="Forbidden key"):
        ModelProfile(
            profile_id="bad-opt",
            endpoint_id="openai-main",
            model="gpt-4.1-mini",
            extra_options={"headers": {"Authorization": "Bearer secret"}},
        )

    # Verify child restoration & fixtures offline
    restored_child = restore_spec(reloaded, definition=definition, factories=registry)
    cases = build_verification_cases(
        child_module,
        cases=[
            ("short", {"review": "Ferry is great.", "synopsis": "HIDDEN"}, [{"is_complete": True}]),
            (
                "repair",
                {"review": "This is great.", "synopsis": "Only Ferry."},
                [{"is_complete": False}, {"label": "B"}],
            ),
        ],
    )
    report = verify_spec(restored_child, spec=reloaded, cases=cases)
    assert report.structure_verified is True
    assert report.rendering_verified is True
    assert report.cases_checked == 2

    # Cross-process restoration of ClassificationSpec + ModelProfile + Program (INV-010)
    program_child = bind_program("prog-child-a", reloaded, profile_a)
    worker_payload = {
        "spec_json": raw_spec,
        "profile_fields": {
            "profile_id": profile_a.profile_id,
            "endpoint_id": profile_a.endpoint_id,
            "model": profile_a.model,
            "temperature": profile_a.temperature,
            "max_tokens": profile_a.max_tokens,
        },
        "expected_program_id": program_child.program_id,
        "expected_spec_digest": program_child.spec_digest,
        "expected_profile_digest": program_child.model_profile_digest,
    }
    worker_code = """
import json, sys, dspy
from dspy.utils import DummyLM
from sprint.engine._contracts import ClassificationTarget, ModelProfile
from sprint.engine.assets import (
    ProgramFactoryRegistry,
    SpecDefinition,
    bind_program,
    deserialize_spec,
    restore_spec,
    verify_spec,
)

class TwoStep(dspy.Module):
    def __init__(self, *, temperature: float = 0.0) -> None:
        super().__init__()
        self.standalone = dspy.Predict("review -> is_complete: bool", temperature=temperature)
        self.repair = dspy.Predict("review, synopsis -> label", temperature=temperature)

    def forward(self, review: str, synopsis: str) -> dspy.Prediction:
        if self.standalone(review=review).is_complete:
            return dspy.Prediction(label="A")
        return self.repair(review=review, synopsis=synopsis)

data = json.load(sys.stdin)
spec = deserialize_spec(data["spec_json"])
assert spec.schema_version == 2
assert not hasattr(spec, "profile_id")
profile = ModelProfile(**data["profile_fields"])
program = bind_program(data["expected_program_id"], spec, profile)
assert program.spec_digest == data["expected_spec_digest"]
assert program.model_profile_digest == data["expected_profile_digest"]

target = ClassificationTarget("completeness", ("A", "B", "C"))
defn = SpecDefinition(
    definition_id="two-step-v2",
    feature_version="review-fields-v2",
    label_versions={target.name: "meaning-v2"},
    targets=(target,),
    factory_id="two_step_v2",
    factory_kwargs={"temperature": 0.0},
)
mod = restore_spec(spec, definition=defn, factories=ProgramFactoryRegistry({"two_step_v2": TwoStep}))
assert mod.standalone.signature.instructions == "Child standalone rule: prefer explicit book titles."
assert mod.repair.signature.instructions == "Parent repair rule."
assert len(mod.standalone.demos) == 1 and len(mod.repair.demos) == 1
assert verify_spec(mod, spec=spec).structure_verified is True
with dspy.context(lm=DummyLM([{"is_complete": False}, {"label": "B"}]), adapter=dspy.JSONAdapter()):
    pred = mod(review="This is great.", synopsis="Only Ferry.")
assert pred.label == "B"
"""
    src_path = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_path + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(
        [sys.executable, "-c", worker_code],
        input=json.dumps(worker_payload),
        text=True,
        check=True,
        timeout=20,
        env=env,
    )
