# Design: invert-model-gateway-and-inference-spec

## Context

See `proposal.md` for motivation. This is Phase 3 of the 3-PR refactor and assumes PR 1 (`remove-persisted-replay`) and PR 2 (`decouple-task-creation-and-engine-ids`) are already merged, so persisted replay and `seed_program_id` / `tasks.create(..., model_profile=...)` no longer exist.

Currently, `gateway.py` (933 LOC) and `_lm15_gateway.py` (593 LOC) implement concrete OpenAI Chat, OpenAI Responses, and internal Azure OpenAI HTTP transports, retry loops, URL rewriting, header sanitization, and exchange tracing, while `engine.models` persists `ModelProfile` records in `__sprint_models__`.

## Goals / Non-Goals

**Goals:**
- Invert `ModelGateway` into a clean, thread-safe, 2-method host port (`describe` + `complete`) with zero `dspy.lm15` types exposed to host code.
- Replace `ModelProfile` and `engine.models` with an engine-owned `InferenceSpec` value object embedded inside `Program` alongside host-owned `model_id`.
- Validate `InferenceSpec` against `ModelCapabilities.param_specs` (`NumericRange` / `frozenset[str]`) at Plan preflight (0 calls) and hash `(model_id, revision, supports_response_schema, InferenceSpec)` into `model_fingerprint`.
- Explicitly guarantee via tests that the reflection LM cannot see or optimize `InferenceSpec` (`INV-006`).
- Shrink the `runtime` domain drastically by deleting `_lm15_gateway.py`, HTTP retry loops, URL/header sanitization, and built-in endpoint resolution.

**Non-Goals:**
- Optimizing `InferenceSpec` in GEPA search (future capability enabled by `param_specs`, explicitly excluded here).
- Shipping production OpenAI/Azure SDK adapters inside `packages/engine/src/` (host applications adapt their own client; tests use an in-memory stub gateway).
- Changing `Dataset`, `ClassificationSpec`, `SampleEvaluator`, or `TaskStorage` protocols.

## Decisions

1. **Two-method `ModelGateway` port (`describe` + `complete`) with declarative `ModelCapabilities.param_specs`**
   - Rationale: Keeping `describe(model_id) -> ModelCapabilities` pure data makes capability checks deterministic, hashable for plan-to-execute drift detection, and directly usable as a future hyperparameter search space without adding an opaque `validate(...)` callback.
   - `NumericRange(min, max)` covers numeric/int fields (`temperature`, `top_p`, `max_tokens`, `seed`, `frequency_penalty`, `presence_penalty`), `frozenset[str]` covers discrete enums (`reasoning_effort`), and `None` permits a parameter under engine default bounds (e.g. `stop`). Missing keys in `param_specs` are unsupported; `param_specs=None` falls back to engine default bounds for lightweight/test gateways.

2. **Keep `ModelResponse.text: str` (never JSON-validate in `ModelResponse.__post_init__`) and declare `ModelRequest.response_format: Literal["text", "json"]`**
   - Rationale:
     - `role="reflection"` legitimately outputs free-form text/markdown, not JSON.
     - For `role="task"`, malformed model outputs (refusals, truncation, garbage) MUST score as `PredictionStatus.FORMAT_ERROR` (preserving denominator and feeding GEPA reflection per `INV-007`), NOT raise a Python exception that aborts the run as an infrastructure failure.
   - Contract: when `response_format="json"`, the host adapter strips outer markdown code fences (e.g. ```` ```json ... ``` ````) if its underlying model emits them, and passes `response_schema` through to the provider when present (`response_schema` is `None` when `supports_response_schema=False`); genuinely non-JSON outputs are returned verbatim in `ModelResponse.text`.

3. **Embed `InferenceSpec` inside `Program` and remove `engine.models` / `ModelProfile` / `adapter_strategy`**
   - Rationale: `InferenceSpec` is a value object without independent lifecycle or primary key, while `model_id` is owned by the host application. Removing `engine.models` (`__sprint_models__`) and `task.models` eliminates dual-catalog drift and `profile_id` naming overhead. Removing `adapter_strategy` reflects that classification always expects JSON.
   - `Program` fields: `program_id`, `spec_id`, `spec_digest`, `model_id`, `inference: InferenceSpec`, `model_fingerprint: str` (computed at bind time from `(model_id, capabilities.revision, capabilities.supports_response_schema, inference)` when gateway is available, or validated against current capabilities during `evaluate`/`optimize` preflight).

4. **Thin internal DSPy bridge in `gateway.py` (~60–100 LOC)**
   - Rationale: DSPy 3.5.1 `BaseLM` + `ClassificationJSONAdapter` + GEPA still execute over a `BaseLM` engine implementing `complete(dspy.lm15.Request) -> dspy.lm15.Response`. A tiny internal `_HostGatewayEngine` / `_BoundHostGatewayEngine`:
     - Sets `supports_response_schema = capabilities.supports_response_schema` and removes `"response_format"` from `supported_params` when `False` (preventing DSPy's `JSONAdapter` fallback to `{"type": "json_object"}`).
     - Extracts `messages` (preserving `TextPart` / `ImagePart` for multimodal `INV-006`) and strict `response_schema` (for `role="task"` when enabled) into `ModelRequest`.
     - Rejects any predictor override of `InferenceSpec` (`INV-007`).
     - Calls host `gateway.complete(request)`, records logical attempt/usage into `ExecutionScope` / `AttemptLedger` (with monotonic elapsed fallback), maps `ModelRequestCancelled` cleanly (`INV-005`), propagates `ModelGatewayError` / exceptions (`INV-007`), and wraps `ModelResponse.text` + `TokenUsage` back into `dspy.lm15.Response`.

5. **Host owns retries, rate-limiting, timeouts, and raw HTTP logs**
   - Rationale: Eliminates `_lm15_gateway.py`, `ObserverConfig.trace_sink`, and `ModelCallExchange`. Engine `RuntimeStatistics` aggregates logical requests, `attempt_count` (`retry_count = max(0, attempt_count - 1)`), and cumulative `TokenUsage`.

## Blast Radius

| Module ID | Allowed Dependencies | Affected Files | Primary Tests |
| --- | --- | --- | --- |
| `storage` | `[]` | `_contracts.py`, `_wire_types.py`, `_persistence.py`, `tasks.py`, `results.py` | `tests/unit/test_storage_codec.py`, `tests/unit/test_storage_queries.py` |
| `runtime` | `storage` | `gateway.py`, delete `_lm15_gateway.py`, `_runtime.py` | `tests/unit/test_runtime.py`, `tests/unit/test_runtime_gateway.py`, `tests/unit/test_model_gateway.py` |
| `core` | `storage` | `assets.py`, `program.py` | `tests/unit/test_program.py`, `tests/unit/test_program_assets.py` |
| `evaluation` | `storage`, `core`, `runtime` | `_evaluation.py` | `tests/unit/test_evaluation_dataset.py` |
| `optimization` | `storage`, `core`, `evaluation` | `_integrations/gepa.py`, `_integrations/reflection.py` | `tests/contracts/test_gepa_search.py`, `tests/contracts/test_gepa_reflection_feedback.py` |
| `engine` | `storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization` | `__init__.py`, `_engine.py`, `_managed.py`, `plans.py`, `workflows/_bindings.py`, `workflows/evaluation.py`, `workflows/optimization.py`, `workflows/validation.py`, `workflows/baseline_reuse.py` | `tests/workflows/test_managed.py`, `tests/workflows/test_persisted.py`, `tests/workflows/test_plan_preparation.py`, `tests/workflows/test_execution_bindings.py`, `tests/workflows/test_baseline_reuse.py`, `tests/workflows/test_classification_parity.py`, `tests/workflows/test_acceptance.py` |

- **Circular imports (Issue #11)**: Deleting `_lm15_gateway.py` and `MODEL_CATALOG_TASK_ID` lookups simplifies imports; zero new cycles introduced.
- **File size (Issue #12)**: Large net line reduction (~1,200+ LOC removed from `gateway.py`, `_lm15_gateway.py`, `_engine.py`, `tasks.py`).

## Invariant & Compatibility Matrix

| Invariant | Impact | Enforcement |
| --- | --- | --- |
| `INV-003` | Replace `ModelProfile` with `InferenceSpec` and admit `TokenUsage` in `WIRE_TYPES` per ADR-0006; reject `ModelCapabilities`/`ModelRequest`/`ModelResponse` | `harness:wire-types-v1`, `tests/unit/test_storage_codec.py` |
| `INV-005` | Cancellation checked via `request.cancelled()` before dispatch and on `ModelRequestCancelled` | `tests/unit/test_runtime_gateway.py`, `tests/workflows/test_managed.py` |
| `INV-006` | Reflection prompts/traces MUST NOT include `InferenceSpec` or `model_id`; child `Program`s inherit `(model_id, inference)` unchanged; multimodal images preserved | `tests/contracts/test_gepa_reflection_feedback.py`, `tests/workflows/test_managed.py` |
| `INV-007` | Strict schema strips parser defaults when `supports_response_schema=True`; `supports_response_schema=False` sends `response_schema=None`; malformed text -> `FORMAT_ERROR`; `ModelGatewayError` -> abort; predictor overrides rejected | `tests/unit/test_program.py`, `tests/unit/test_model_gateway.py`, `tests/workflows/test_classification_parity.py` |
| `INV-010` | Multi-subprocess `Program` restoration preserves embedded `InferenceSpec` and `model_fingerprint` without requiring a gateway on read | `tests/unit/test_program_assets.py`, `tests/workflows/test_persisted.py` |
| `INV-011` | Breaking API migration (`ModelGateway` port, `InferenceSpec`, removal of `GatewayConfig`/`EndpointConfig`/`ModelProfile`/`engine.models`); update ADR-0006, `modules.yaml`, `api-snapshot.json` | `import-linter`, `griffe:api-snapshot`, `packaging-verify` |
| `INV-012` | Request identity pins `(model_id, model_fingerprint)` for both task and reflection roles | `tests/workflows/test_execution_bindings.py`, `tests/workflows/test_managed.py` |
| `INV-014` | `RuntimeStatistics` aggregates logical requests, `attempt_count`, and cumulative `TokenUsage` | `tests/unit/test_runtime_gateway.py`, `tests/workflows/test_acceptance.py` |
| `INV-015` | Pure-JSON persistence; runtime gateway port types rejected by `Codec`; zero secrets/URLs ever enter engine | `tests/unit/test_storage_codec.py`, `tests/unit/test_model_gateway.py` |

## Risks / Trade-offs

- [Binding `Program` offline when `SprintEngine(storage=storage, gateway=None)`] → `task.programs.create(spec_id, model_id, inference=...)` can either require `gateway` (to call `describe(model_id)` and compute full fingerprint including `revision`/`supports_response_schema`) or compute the `InferenceSpec` binding and validate capabilities during `Plan` preflight. **Chosen approach**: if `gateway` is configured, `task.programs.create` calls `describe(model_id)` to fail fast on invalid `model_id`/`InferenceSpec` and pins `model_fingerprint`; if `gateway is None` (offline), reject `task.programs.create` or compute deterministic `(model_id, inference)` digest and verify full capability fingerprint at `evaluate`/`optimize` preflight — prefer **requiring `gateway` on `task.programs.create` when `describe` is needed, or computing `model_fingerprint` canonically in `Plan` and storing `(model_id, inference)` on `Program` while storing `model_fingerprint` in `_RunMetadata` and `Program`**. Specifically: keep `Program` pure `(program_id, spec_id, spec_digest, model_id, inference: InferenceSpec)` so `task.programs.create` works cleanly even without a live gateway, and pin the full runtime capability fingerprint `sha256(model_id, revision, supports_response_schema, inference)` in `EvaluationPlan` / `OptimizationPlan` / `_RunMetadata` (checked on every `evaluate`, `optimize`, `diagnose`, and baseline reuse)!
- [Host adapter forgets to strip markdown code fences when `response_format="json"`] → Document clearly in `ModelGateway` / `ModelRequest` docstrings and test both valid JSON and malformed fenced/non-JSON responses (which degrade cleanly to `FORMAT_ERROR`, never crashing).
- [Removing `_lm15_gateway.py` requires updating `architecture/registry/modules.yaml` and LikeC4 model] → Include explicit registry/harness regeneration task before final verification.

## Verification

```sh
uv run --directory packages/engine ruff check src tests examples
uv run --directory packages/engine mypy src
uv run --directory packages/engine pytest
uv run --directory packages/engine lint-imports
uv run --directory packages/engine python tests/packaging/verify.py
uv run --directory packages/engine python ../../tools/harness/cli.py generate --allow-breaking-wire-change
uv run --directory packages/engine python ../../tools/harness/cli.py check
uv run --directory packages/engine pytest ../../tools/harness/tests -v
```
