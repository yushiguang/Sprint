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

from classification_engine._contracts import ClassificationTarget
from classification_engine.assets import (
    AssetCompatibilityError,
    AssetSerializationError,
    ProgramAsset,
    ProgramDefinition,
    ProgramFactoryRegistry,
    build_verification_cases,
    deserialize_asset,
    export_program,
    restore_program,
    serialize_asset,
    verify_program,
)
from classification_engine.program import (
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

    asset = export_program(
        original,
        program_id="prog-plain-0",
        profile="task-profile-v1",
        search_run_id="search-1",
        candidate_id="1",
    )
    assert isinstance(asset, ProgramAsset)
    assert asset.program_id == "prog-plain-0"
    assert asset.search_run_id == "search-1"
    assert asset.candidate_id == "1"
    assert asset.definition_id is None
    assert asset.profile_id == "task-profile-v1"

    # Dataclass fields are directly JSON-serializable via dataclasses.asdict
    raw_asdict = json.dumps(dataclasses.asdict(asset))
    assert "private_train_row" not in raw_asdict
    assert "fake_trace" not in raw_asdict

    # Strict serialize / deserialize roundtrip
    raw_json = serialize_asset(asset)
    reloaded = deserialize_asset(raw_json)
    assert reloaded == asset

    restored = restore_program(reloaded)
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
    report = verify_program(restored, asset=reloaded, profile="task-profile-v1", cases=cases)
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
    definition = ProgramDefinition(
        definition_id="review-single-v3",
        feature_version="review-fields-v2",
        label_versions={target.name: "meaning-v1"},
        targets=(target,),
        spec=spec,
    )
    program = ClassificationProgramBuilder.build(spec, temperature=0.1)
    # Candidate mutates instructions after GEPA search
    program.signature = program.signature.with_instructions("Evolved GEPA rule: inspect review first.")

    asset = export_program(
        program,
        program_id="prog-std-1",
        definition=definition,
        search_run_id="search-7",
        candidate_id="1",
    )
    reloaded = deserialize_asset(serialize_asset(asset))

    # Restore with explicit definition
    restored = restore_program(reloaded, definition=definition)
    assert restored.signature.instructions == "Evolved GEPA rule: inspect review first."
    assert restored.config == {"temperature": 0.1}
    assert tuple(restored.signature.output_fields.keys()) == ("rationale", "label", "confidence")

    # Restore without re-passing definition also works from embedded spec_data
    restored_no_def = restore_program(reloaded)
    assert restored_no_def.signature.instructions == "Evolved GEPA rule: inspect review first."

    # Verification without fixtures marks structure_verified=True, rendering_verified=False
    report = verify_program(restored, asset=reloaded)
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
    bad_def = ProgramDefinition(
        definition_id="review-single-v3",
        feature_version="review-fields-v2",
        label_versions={target.name: "meaning-v1"},
        targets=(target,),
        spec=reordered_spec,
    )
    with pytest.raises(AssetCompatibilityError, match="field names/order mismatch"):
        restore_program(reloaded, definition=bad_def)

    # Reject label version mismatch
    bad_label_ver = ProgramDefinition(
        definition_id="review-single-v3",
        feature_version="review-fields-v2",
        label_versions={target.name: "meaning-v2"},
        targets=(target,),
        spec=spec,
    )
    with pytest.raises(AssetCompatibilityError, match="label_versions mismatch"):
        restore_program(reloaded, definition=bad_label_ver)


def test_custom_module_factory_registry_swapped_fields_and_information_isolation() -> None:
    target = _target()
    definition = ProgramDefinition(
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
    with pytest.raises(AssetCompatibilityError, match="requires a ProgramDefinition"):
        export_program(original, program_id="bad-custom")

    asset = export_program(
        original,
        program_id="prog-two-step-1",
        definition=definition,
        search_run_id="search-9",
        candidate_id="2",
    )

    # Missing factory registry rejected
    with pytest.raises(AssetCompatibilityError, match="factory registry"):
        restore_program(asset, definition=definition)

    # Swapped fields factory rejected BEFORE loading state (prevents DSPy zip silent prefix swap)
    bad_registry = ProgramFactoryRegistry({"two_step_v1": SwappedTwoStep})
    with pytest.raises(AssetCompatibilityError, match="field names/order mismatch"):
        restore_program(asset, definition=definition, factories=bad_registry)

    # Factory that binds an LM rejected
    def lm_binding_factory(**kwargs):
        mod = TwoStep(**kwargs)
        mod.standalone.lm = DummyLM([{"is_complete": True}])
        return mod

    with pytest.raises(AssetCompatibilityError, match="explicitly bound LM"):
        restore_program(asset, definition=definition, factories={"two_step_v1": lm_binding_factory})

    # Reversed predictor parameter order in asset still binds strictly by predictor name
    reversed_asset = dataclasses.replace(asset, predictors=tuple(reversed(asset.predictors)))
    registry = ProgramFactoryRegistry({"two_step_v1": TwoStep})
    restored = restore_program(reversed_asset, definition=definition, factories=registry)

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
    report = verify_program(restored, asset=asset, cases=cases)
    assert report.structure_verified is True and report.rendering_verified is True


def test_restore_program_rejects_conflicting_factory_kwargs_before_invoking_factory() -> None:
    target = _target()

    class BehavioralTwoStep(TwoStep):
        def __init__(self, *, mode: str = "strict") -> None:
            super().__init__(temperature=0.0)
            self.mode = mode

    orig_def = ProgramDefinition(
        definition_id="behav-v1",
        feature_version="review-fields-v2",
        label_versions={target.name: "meaning-v1"},
        targets=(target,),
        factory_id="behav_two_step",
        factory_kwargs={"mode": "strict"},
    )
    asset = export_program(
        BehavioralTwoStep(mode="strict"),
        program_id="prog-behav-1",
        definition=orig_def,
    )

    conflicting_def = ProgramDefinition(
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
        restore_program(asset, definition=conflicting_def, factories={"behav_two_step": tracked_factory})
    assert invocations == 0


def test_safe_deserialization_rejects_pickle_duplicates_nan_unknown_fields_and_credentials() -> None:
    p = dspy.Predict("review -> label")
    asset = export_program(p, program_id="prog-safe-0")
    raw = serialize_asset(asset)

    # Pickle rejected
    with pytest.raises(AssetSerializationError, match="Pickle"):
        deserialize_asset(pickle.dumps(asset))

    # Oversized payload rejected
    with pytest.raises(AssetSerializationError, match="max_bytes"):
        deserialize_asset(raw, max_bytes=32)

    # Duplicate JSON keys rejected
    dup_json = '{"program_id": "a", "program_id": "b"}'
    with pytest.raises(AssetSerializationError, match="Duplicate JSON key"):
        deserialize_asset(dup_json)

    # Non-finite NaN / Infinity rejected
    nan_json = raw.replace('"schema_version": 1', '"schema_version": NaN')
    with pytest.raises(AssetSerializationError, match="Non-finite"):
        deserialize_asset(nan_json)

    # Unknown top-level field rejected
    parsed = json.loads(raw)
    parsed["__import__"] = "os.system"
    with pytest.raises(AssetSerializationError, match="Unknown field"):
        deserialize_asset(json.dumps(parsed))

    # Unsupported schema_version rejected
    bad_ver = json.loads(raw)
    bad_ver["schema_version"] = 99
    with pytest.raises(AssetCompatibilityError, match="schema_version"):
        deserialize_asset(json.dumps(bad_ver))

    # Bool passed for int schema_version rejected
    bool_ver = json.loads(raw)
    bool_ver["schema_version"] = True
    with pytest.raises(AssetSerializationError, match="schema_version"):
        deserialize_asset(json.dumps(bool_ver))

    # Credential keys in predictor config rejected on export AND deserialization
    bad_pred = dspy.Predict("review -> label", api_key="sk-secret")
    with pytest.raises(AssetSerializationError, match="forbidden"):
        export_program(bad_pred, program_id="cred-fail")

    bad_cfg = json.loads(raw)
    bad_cfg["contract"]["predictors"][0]["config"] = {"base_url": "https://internal.local"}
    with pytest.raises(AssetSerializationError, match="forbidden"):
        deserialize_asset(json.dumps(bad_cfg))

    # Unrecoverable dspy.Image demo rejected on export (no silent drop!)
    img_pred = dspy.Predict(
        dspy.Signature({"cover": (dspy.Image, dspy.InputField()), "label": (str, dspy.OutputField())})
    )
    img_pred.demos = [dspy.Example(cover=dspy.Image(url="https://example.com/1.png"), label="A")]
    with pytest.raises(AssetSerializationError, match="dspy.Image"):
        export_program(img_pred, program_id="img-demo")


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

    asset = export_program(
        chosen,
        program_id="gepa-cand-1",
        search_run_id="search-7",
        candidate_id="1",
    )
    inputs = {"review": "This edition is longer."}
    expected_prompt = dspy.JSONAdapter().format(chosen.signature, chosen.demos, inputs)

    worker_payload = {
        "asset_json": serialize_asset(asset),
        "inputs": inputs,
        "expected_system": expected_prompt.system,
        "expected_user": expected_prompt.messages[0].parts[0].text,
    }
    worker_code = """
import json, sys, dspy
from dspy.utils import DummyLM
from classification_engine.assets import deserialize_asset, restore_program

data = json.load(sys.stdin)
asset = deserialize_asset(data["asset_json"])
assert asset.program_id == "gepa-cand-1"
assert asset.search_run_id == "search-7" and asset.candidate_id == "1"
restored = restore_program(asset)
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
