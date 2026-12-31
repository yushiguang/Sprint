"""Read original v2 program bindings without treating legacy digests as evidence."""

import hashlib
import json
from dataclasses import replace

import pytest
from test_baseline_reuse import _build_task, _make_gateway

from sprint.engine import ExecutionControl, GatewayConfig, ModelProfile, SprintEngine
from sprint.engine._persistence import Repository, encode_object_envelope
from sprint.engine.storage import MemoryTaskStorage, StorageCorruptionError
from sprint.engine.workflows.validation import load_program_bundle, report_evidence

# Frozen from 24971855, independent of the current ModelProfile constructor and fingerprint.
_COMBINED = {
    "adapter_strategy": "json",
    "reasoning_effort": "none",
    "extra_options": {"presence_penalty": 1, "stop": "END"},
}
_COMBINED_DIGEST = "97f6589dfab433981499e1310d779988280b92e46588d24e9d207e6dbd2fd917"


def _put_v2(storage, task_id, name, fields):
    def canonical(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()

    payload = {
        "__sprint_type__": "dataclass", "module": "sprint.engine._contracts",
        "name": name, "fields": fields,
    }
    digest = hashlib.sha256(canonical(payload)).hexdigest()
    key = "obj:v2:" + digest
    storage.put_object(task_id, key, canonical({
        "schema_version": 2, "kind": "object", "task_id": task_id,
        "key": key, "sha256": digest, "payload": payload,
    }))
    return key


def _original_binding(options, digest):
    storage = MemoryTaskStorage()
    task = SprintEngine(storage=storage).tasks.create(_build_task())
    spec_id = task.definition.seed_spec_id
    prog = task.programs.create(spec_id, ModelProfile("p", "ep", "m"))
    repo = Repository(storage, task.task_id)
    fields = {
        "profile_id": "p", "endpoint_id": "ep", "model": "m",
        "temperature": None, "top_p": None, "max_tokens": None,
        "reasoning_effort": None, "seed": None, "adapter_strategy": None, "extra_options": {},
        **options,
    }
    repo.root["models"]["p"] = _put_v2(storage, task.task_id, "ModelProfile", fields)
    repo.root["programs"][prog.program_id] = _put_v2(storage, task.task_id, "Program", {
        "program_id": prog.program_id, "spec_id": spec_id, "model_profile_id": "p",
        "spec_digest": repo.get(repo.root["specs"][spec_id]).spec_digest,
        "model_profile_digest": digest,
    })
    repo.commit(repo.revision, commit_id="original-v2")
    return storage, task.task_id, prog.program_id


@pytest.mark.parametrize(("declaration", "digest", "effective"), [
    (
        {"adapter_strategy": "json"},
        "06a5d4cb6440b626dca21acc9407b22928b2486bace7426cfc42fbf86d6c42f1",
        {},
    ),
    (
        {"reasoning_effort": "none"},
        "c15fa53b8ee5151c91308415eddb1d44c686d924f8b22af220c565cb0a80b8d6",
        {"reasoning_effort": "off"},
    ),
    (
        {"extra_options": {"stop": "END"}},
        "55080c528575ef85336f6e9cbfbbb14e7decfffc4a5c333d6521064dee80e8cc",
        {"extra_options": {"stop": ("END",)}},
    ),
    (
        {"extra_options": {"presence_penalty": 1}},
        "669c820420664959590c29de446b418cadb0e073f5a67462627768e1a1a0ac9c",
        {"extra_options": {"presence_penalty": 1.0}},
    ),
    (
        {"temperature": -0.0, "top_p": -0.0, "extra_options": {"frequency_penalty": -0.0}},
        "8f9da9c55e9f7b5fd00f8386da0057995865800ae8d21e0de60c50209698b551",
        {"temperature": 0.0, "top_p": 0.0, "extra_options": {"frequency_penalty": 0.0}},
    ),
])
def test_original_v2_program_preserves_declaration_and_uses_current_behavior(
    declaration, digest, effective,
):
    storage, task_id, prog_id = _original_binding(declaration, digest)
    repo = Repository(storage, task_id)
    program, _, profile = load_program_bundle(repo, prog_id)
    assert program.model_profile_digest == digest
    current = ModelProfile("p", "ep", "m", **effective)
    assert digest != profile.model_fingerprint == current.model_fingerprint
    assert profile._generation_options() == current._generation_options()
    for section, key, value in (("models", "p", profile), ("programs", prog_id, program)):
        ref = repo.root[section][key]
        assert encode_object_envelope(task_id, value) == (ref, storage.read_object(task_id, ref))


@pytest.mark.parametrize("options", [
    # Even an equivalent declaration cannot borrow a different legacy digest.
    {**_COMBINED, "extra_options": {"presence_penalty": 1.0, "stop": "END"}},
    {**_COMBINED, "seed": 42},
    {**_COMBINED, "adapter_strategy": "invalid"},
    {**_COMBINED, "extra_options": {"unknown": 1}},
])
def test_original_v2_digest_does_not_authorize_a_different_declaration(options):
    storage, task_id, prog_id = _original_binding(options, _COMBINED_DIGEST)
    with pytest.raises(StorageCorruptionError):
        load_program_bundle(Repository(storage, task_id), prog_id)


def test_new_evidence_from_original_program_requires_current_fingerprint():
    storage, task_id, prog_id = _original_binding(_COMBINED, _COMBINED_DIGEST)
    gateway, transport = _make_gateway(["A", "B"], [])
    engine = SprintEngine(storage=storage, gateway=GatewayConfig(
        endpoints={"ep": gateway.endpoints["task-ep"]}, transport=transport,
    ))
    task = engine.tasks.get(task_id)
    task.evaluate(prog_id, split="validation").execute(control=ExecutionControl("fresh"))
    assert len(transport.task_requests) == 2
    for body in transport.task_requests:
        assert body["reasoning_effort"] == "none" and body["stop"] == ["END"]
        assert type(body["presence_penalty"]) is float
    plan = task.refresh().optimize(prog_id, baseline_evaluation="fresh")
    assert plan.ok and plan.baseline_reuse.reused
    repo = Repository(storage, task_id)
    meta = repo.get(repo.root["run_metadata"]["fresh"])
    assert meta.model_profile_digest == (
        "5baa4ac67e5b6489f79a620316fbf48cb23d642e57c8a15888fd874cc002e676"
    )
    repo.root["run_metadata"]["fresh"] = repo.put(
        replace(meta, model_profile_digest=_COMBINED_DIGEST)
    )
    repo.commit(repo.revision, commit_id="unverified")
    with pytest.raises(ValueError, match="model_profile_digest mismatch"):
        report_evidence(Repository(storage, task_id), "fresh", "v1", "validation", baseline=True)
    assert not task.refresh().optimize(prog_id, baseline_evaluation="fresh").ok
    assert not task.refresh().optimize(prog_id).baseline_reuse.reused
    assert len(transport.task_requests) == 2
