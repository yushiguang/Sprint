# ADR-0006: Invert ModelGateway into a host port and embed InferenceSpec in Program

- **Status:** Accepted
- **Date:** 2026-12-31
- **Related:** `openspec/changes/invert-model-gateway-and-inference-spec`
- **Follows:** [ADR-0004](0004-remove-persisted-replay.md), [ADR-0005](0005-decouple-task-creation-and-engine-ids.md) (Phase 3 of 3-PR refactor).

## Context

`sprint-engine` previously shipped concrete OpenAI Chat, OpenAI Responses, and internal Azure OpenAI HTTP transport code inside `gateway.py` and `_lm15_gateway.py`, along with an engine-persisted `ModelProfile` catalog (`engine.models`, `task.models`, `repo.root["models"]`). Maintaining provider wire protocols, URL rewriting, auth headers, retry loops, and raw HTTP exchange tracing inside the engine duplicated host-application model gateway infrastructure and coupled optimization logic to external HTTP providers.

## Decision

### 1. Invert `ModelGateway` into a two-method host-injected `Protocol` (INV-011, INV-015)

- Replace the concrete built-in HTTP `ModelGateway` class with a `@runtime_checkable` `Protocol` implemented by the host application and injected via `SprintEngine(storage=..., gateway=host_gateway)`:
  - `describe(self, model_id: str) -> ModelCapabilities` (pure data, thread-safe, zero network I/O)
  - `complete(self, request: ModelRequest) -> ModelResponse` (thread-safe)
- Define clean, DSPy/lm15-free port types in `sprint.engine.gateway`:
  `NumericRange`, `ModelCapabilities`, `TextContent`, `ImageContent`, `ChatMessage`, `ModelRequest`, `TokenUsage`, `ModelResponse`, `ModelGatewayError`, and `ModelRequestCancelled`.
- Delete `packages/engine/src/sprint/engine/_lm15_gateway.py` and remove `EndpointConfig`, `GatewayConfig`, `ModelCallExchange`, `AuthHeaderMode`, `EndpointProtocol`, `PathMode`, `ObserverConfig.trace_sink`, and `sanitize_headers`.
- Keep a thin internal DSPy `BaseLM` bridge (`_HostGatewayEngine`, `_BoundHostGatewayEngine`, `create_template_lm`, `bind_lm`) inside `gateway.py` translating `dspy.lm15.Request` <-> `ModelRequest`/`ModelResponse`.

### 2. Replace `ModelProfile` / `engine.models` with embedded `InferenceSpec` (INV-003, INV-010, INV-015)

- Replace `ModelProfile` with an immutable, pure-JSON `InferenceSpec` value object containing only decoding parameters:
  `temperature`, `top_p`, `max_tokens`, `reasoning_effort`, `seed`, `frequency_penalty`, `presence_penalty`, and `stop` (normalized to `tuple[str, ...] | None`).
- Remove `profile_id`, `endpoint_id`, `model`, `adapter_strategy`, and `extra_options`.
- Embed `(model_id: str, inference: InferenceSpec)` directly on `Program(program_id, spec_id, spec_digest, model_id, inference)`.
- Remove `ModelRegistry` (`engine.models`), `TaskModels` (`task.models`), `MODEL_CATALOG_TASK_ID`, and the `"models"` section from Schema v2 task catalog roots (`REQUIRED_ROOT_KEYS`, `ROOT_MAP_KEYS`).
- Update `task.programs.create(spec_id, model_id, *, inference=None, expected_revision=None, commit_id=None) -> Program` and `task.optimize(program_id, *, mode="search", optimizer=None, reflection_model_id=None, reflection_inference=None, ...)`.

### 3. Declarative capability preflight and drift fingerprinting (INV-004, INV-012, INV-013)

- `ModelCapabilities(model_id, supports_response_schema=True, revision=None, param_specs=None)` declares parameter bounds via `NumericRange(min, max)` / `frozenset[str]` / `None`.
- `validate_inference(capabilities, inference)` checks every non-`None` field at plan preflight with zero `complete` calls.
- `compute_model_fingerprint(model_id, capabilities, inference)` hashes `(model_id, capabilities.revision, capabilities.supports_response_schema, inference._canonical_dict())` for plan-to-execute drift checks, `_RunMetadata`, diagnostics, and Scope I baseline reuse.

### 4. Response format contract and failure isolation (INV-005, INV-007)

- `ModelRequest` declares `response_format: Literal["text", "json"]` and optional strict `response_schema` (without parser defaults) only when `role="task"` and `capabilities.supports_response_schema=True`.
- When `supports_response_schema=False` or `role="reflection"`, the DSPy bridge excludes `"response_format"` from `supported_params` so `JSONAdapter` never falls back to `{"type": "json_object"}`.
- `ModelResponse.text` remains plain `str` and is never JSON-validated in `__post_init__`, so malformed model outputs score as `PredictionStatus.FORMAT_ERROR`.
- `ModelGatewayError` aborts the run as an infrastructure error; `ModelRequestCancelled` (and preflight `request.cancelled()`) transitions the run to `CANCELLED`.
- Predictor overrides of `InferenceSpec` remain rejected.

### 5. Reflection isolation from `InferenceSpec` (INV-006)

- Reflection `ModelRequest`s use `response_format="text"` and `response_schema=None`.
- The reflection LM never sees, receives, or proposes modifications to `InferenceSpec` or `model_id`; every accepted child `Program` inherits the seed `Program`'s exact `(model_id, inference)` unchanged.

### 6. Logical request metering (INV-014)

- The host `ModelGateway` owns retries, rate-limiting, timeouts, and raw HTTP logs.
- `AttemptRecord` stores `TokenUsage` and `attempt_count` (`retry_count = max(0, attempt_count - 1)`); `summarize_attempts` aggregates logical requests, total attempts, retries, and cumulative token usage without storing prompts, URLs, or credentials.

### 7. Schema v2 wire and API breaking changes (INV-003, INV-011)

- `WIRE_TYPES` replaces `("sprint.engine._contracts", "ModelProfile", "dataclass")` with `("sprint.engine._contracts", "InferenceSpec", "dataclass")` and admits `("sprint.engine.gateway", "TokenUsage", "dataclass")`.
- Aligns `EvidenceSource.model_profile_digest` / `SearchEvidence.model_profile_digest` (and `diagnose_dataset` / `align_sources` `expected_model_profile_digest`) to `model_fingerprint` / `expected_model_fingerprint` to match `_RunMetadata.model_fingerprint`.
- Runtime-only port types (`NumericRange`, `ModelCapabilities`, `TextContent`, `ImageContent`, `ChatMessage`, `ModelRequest`, `ModelResponse`, `ModelGatewayError`) are NOT admitted to `WIRE_TYPES`.
- `Codec` retains decoding support for `dspy.lm15.Usage` solely for backwards read compatibility with existing wire-admission expectations; new `AttemptRecord` instances carry `TokenUsage`.
- Regenerate `architecture/generated/wire-types-v1.json` once via `tools/harness/cli.py generate --allow-breaking-wire-change`.

## Consequences

- **Breaking public API and Schema v2 wire change:** Early-development breaking change with no production legacy DBs. Callers must implement `ModelGateway` (`describe` + `complete`) and pass `(model_id, InferenceSpec)` instead of `GatewayConfig` / `EndpointConfig` / `ModelProfile`.
- **Large maintenance reduction:** Provider HTTP transport, retry loops, URL/header sanitization, and dual model catalogs are removed from `sprint-engine`.
- **Future extensibility:** Declarative `ModelCapabilities.param_specs` enables future hyperparameter optimization without changing the host gateway contract.
