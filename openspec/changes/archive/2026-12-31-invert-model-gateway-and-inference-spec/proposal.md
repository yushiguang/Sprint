## Why

Maintaining concrete provider HTTP protocols (OpenAI Chat, OpenAI Responses, internal Azure OpenAI proxies, `response_format` quirks, credential headers, retries, and rate-limiting) inside `sprint-engine` couples the optimization domain to host infrastructure and duplicates the host application's existing model catalog and gateway client. Inverting `ModelGateway` into a host-injected port (symmetric with `TaskStorage`) while retaining an engine-owned `InferenceSpec` value object eliminates provider maintenance inside the engine, preserves deterministic baseline-reuse fingerprinting without trusting host immutability for decoding params, and keeps future hyperparameter optimization open (Phase 3 of 3, after PR 1 and PR 2).

## What Changes

- **BREAKING**: Invert `ModelGateway` into a 2-method host-injected `Protocol` (`describe(model_id: str) -> ModelCapabilities` and `complete(request: ModelRequest) -> ModelResponse`) with clean, DSPy-free data types (`NumericRange`, `ModelCapabilities`, `InferenceSpec`, `TextContent`, `ImageContent`, `ChatMessage`, `ModelRequest`, `TokenUsage`, `ModelResponse`, `ModelGatewayError`, `ModelRequestCancelled`).
- **BREAKING**: Delete the engine's built-in HTTP/OpenAI/Azure gateway implementation and engine-side model registry: remove `_lm15_gateway.py`, `EndpointConfig`, `GatewayConfig`, `ModelCallExchange`, `ModelProfile` (including `adapter_strategy`), `ModelRegistry` (`engine.models`), `TaskModels` (`task.models`), `MODEL_CATALOG_TASK_ID`, and `ObserverConfig.trace_sink`.
- **BREAKING**: Embed engine-owned immutable `InferenceSpec` directly inside `Program` alongside business-owned `model_id` (`Program(program_id, spec_id, spec_digest, model_id, inference, model_fingerprint)`). Update `task.programs.create(spec_id, model_id, *, inference=InferenceSpec(), ...)` and `task.optimize(program_id, ..., reflection_model_id=None, reflection_inference=None, ...)`.
- Enforce strict preflight validation of `InferenceSpec` against `ModelCapabilities.param_specs` (`NumericRange` / `frozenset[str]`) with zero network calls, compute canonical `model_fingerprint` over `(model_id, capabilities.revision, capabilities.supports_response_schema, inference)`, and enforce `INV-006` so the reflection LM NEVER sees or optimizes `InferenceSpec`.
- Keep a thin internal bridge (~50–100 LOC) inside `gateway.py` translating DSPy/GEPA `dspy.lm15.Request` <-> `ModelRequest` / `ModelResponse`, passing `response_format="json"` + optional `response_schema` for task calls and `response_format="text"` for reflection calls.

## Capabilities

### Modified Capabilities

- `model-gateway`: Replace built-in HTTP gateway and `ModelProfile` registry with the host-injected `ModelGateway` port, `ModelCapabilities`, `InferenceSpec`, `response_format` contract, and logical-request metering.
- `task-management`: Remove `engine.models` / `task.models` and embed `(model_id, InferenceSpec)` directly into `Program`; update Schema v2 wire admission (`ModelProfile` -> `InferenceSpec`, `TokenUsage`).
- `optimization`: Anchor Scope I baseline reuse on `(program_id, model_id, model_fingerprint, dataset_version)` and forbid the reflection LM from viewing or mutating `InferenceSpec`.

## Impact

- **Affected modules**: `storage` (`_contracts.py`, `_wire_types.py`, `_persistence.py`, `tasks.py`), `runtime` (`gateway.py`, delete `_lm15_gateway.py`, `_runtime.py`), `core` (`assets.py`, `program.py`), `evaluation` (`_evaluation.py`), `optimization` (`_integrations/gepa.py`, `_integrations/reflection.py`), `engine` (`__init__.py`, `_engine.py`, `_managed.py`, `plans.py`, `workflows/_bindings.py`, `workflows/evaluation.py`, `workflows/optimization.py`, `workflows/validation.py`, `workflows/baseline_reuse.py`).
- **Impacted invariants**: `INV-003` (wire swap `ModelProfile` -> `InferenceSpec`, `TokenUsage`), `INV-005` (cancellation via `request.cancelled` + `ModelRequestCancelled`), `INV-006` (reflection MUST NOT see or optimize `InferenceSpec`), `INV-007` (`ModelResponse.text` malformed JSON -> `FORMAT_ERROR`; `ModelGatewayError` -> abort), `INV-008`, `INV-010`, `INV-011` (major public API simplification), `INV-012`, `INV-013`, `INV-014`, `INV-015`.
- **Compatibility**: Early-development **BREAKING** public API and Schema v2 wire change; requires `architecture/adr/0006-invert-model-gateway-and-inference-spec.md`, updating `architecture/registry/{modules,invariants}.yaml`, and regenerating `architecture/generated/*` with `--allow-breaking-wire-change`.

## Non-goals

- Do NOT optimize `InferenceSpec` during GEPA search in this PR (explicitly forbidden for reflection now; `param_specs` lays the foundation for future work).
- Do NOT implement concrete OpenAI/Azure/ModelHub HTTP clients in `sprint-engine` (host applications implement `ModelGateway`; tests use a lightweight in-memory stub gateway).
- Do NOT add new runtime dependencies to `packages/engine/pyproject.toml`.
