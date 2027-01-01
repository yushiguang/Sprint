# Spec Delta: model-gateway

## REMOVED Requirements

### Requirement: Declarative ModelProfile registry without persisted secrets
**Reason**: Model base resources (display names, credentials, URLs, pricing, parameter bounds) belong to the host application; maintaining a parallel `engine.models` / `ModelProfile` catalog duplicated host state and lifecycle ownership.
**Migration**: Store model base resources in the host application keyed by `model_id`, and pass `(model_id, InferenceSpec(...))` when binding a `Program` via `task.programs.create(...)`.

### Requirement: Built-in ModelGateway with runtime endpoint resolution
**Reason**: Maintaining OpenAI Chat, OpenAI Responses, and internal Azure proxy HTTP routing, auth headers, and protocol quirks inside `sprint-engine` coupled the optimization core to infrastructure providers.
**Migration**: Implement the two-method `ModelGateway` protocol (`describe` and `complete`) in the host application and inject it via `SprintEngine(storage=..., gateway=host_gateway)`.

### Requirement: Native attempt metering and optional sanitized exchange tracing
**Reason**: Retries, rate-limiting, timeouts, and raw HTTP exchange logging belong to the host application's model client rather than the engine.
**Migration**: Handle retries and HTTP trace logging inside the host `ModelGateway.complete` implementation and return cumulative `TokenUsage` and `attempt_count` on `ModelResponse` (or attach partial `usage` to `ModelGatewayError`).

### Requirement: Canonical model behavior and role bindings
**Reason**: Replaced by engine-owned `InferenceSpec` value objects validated against `ModelCapabilities.param_specs` and combined with `(model_id, revision, supports_response_schema)` into deterministic role fingerprints.
**Migration**: Supply `InferenceSpec` and `ModelCapabilities` through `task.programs.create`, `task.optimize(..., reflection_model_id=..., reflection_inference=...)`, and `ModelGateway.describe`.

## ADDED Requirements

### Requirement: Host-injected ModelGateway port contract
`SprintEngine` SHALL accept a host-implemented `ModelGateway` protocol with thread-safe `describe(model_id) -> ModelCapabilities` (zero network I/O) and `complete(request: ModelRequest) -> ModelResponse`. Port types MUST require zero `dspy` or `lm15` imports (`tests/unit/test_model_gateway.py`, `packaging-verify`, INV-011, INV-015).

#### Scenario: Executing classification and reflection through a host gateway adapter
- **Given** a `SprintEngine(storage=storage, gateway=host_gateway)` with a thread-safe host `ModelGateway`
- **When** a caller evaluates a `Program` or runs `task.optimize(...)`
- **Then** the engine queries `gateway.describe(model_id)` during preflight with zero `complete` calls, dispatches thread-safe `ModelRequest` objects (including multimodal `TextContent` / `ImageContent` messages) during execution, and never imports or runs built-in HTTP provider clients.

#### Scenario: Rejecting unknown or unavailable model_id at preflight
- **Given** a `ModelGateway` whose `describe(model_id)` raises `KeyError` or `ValueError` for an unknown or disabled `model_id`
- **When** a caller plans `task.evaluate(...)` or `task.optimize(...)` referencing that `model_id`
- **Then** preflight returns `Plan(ok=False)` with an explicit error and zero `complete` calls or storage writes occur.

### Requirement: Engine-owned InferenceSpec value object and capability preflight
The engine SHALL own an immutable pure-JSON `InferenceSpec` value object. Plan preflight MUST validate every non-`None` field against `ModelCapabilities.param_specs` (`NumericRange` / `frozenset[str]`) before reservation and hash `(model_id, revision, supports_response_schema, InferenceSpec)` into `model_fingerprint` (`tests/unit/test_model_gateway.py`, `tests/workflows/test_plan_preparation.py`, INV-004, INV-012, INV-015).

#### Scenario: Rejecting unsupported or out-of-range inference parameters at preflight
- **Given** a `ModelGateway.describe("m1")` returning `param_specs={"temperature": NumericRange(0.0, 1.0), "reasoning_effort": frozenset({"low", "high"})}`
- **When** a caller plans evaluation or optimization with `InferenceSpec(temperature=1.5)` or `InferenceSpec(seed=7)` or `InferenceSpec(reasoning_effort="medium")`
- **Then** preflight returns `Plan(ok=False)` identifying the unsupported or out-of-range parameter with zero `complete` calls or storage writes.

#### Scenario: Detecting capability or revision drift between plan and execution
- **Given** a valid Plan created when `describe("m1")` reported `supports_response_schema=True` and `revision="r1"`
- **When** `describe("m1")` changes to `supports_response_schema=False` or `revision="r2"` before `plan.execute()` reserves the run
- **Then** execution fails closed before reservation and inference, requiring replanning, and the resulting `model_fingerprint` differs so baseline reuse never mixes incompatible runs.

### Requirement: Controlled response format contract and failure isolation
`ModelRequest` SHALL declare `response_format: Literal["text", "json"]` and optional `response_schema` (strict, without parser defaults, only when `role="task"` and `supports_response_schema=True`). `ModelResponse.text` MUST remain plain `str` so invalid JSON scores `FORMAT_ERROR`, while `ModelGatewayError` aborts and `ModelRequestCancelled` cancels (`tests/unit/test_model_gateway.py`, `tests/unit/test_program.py`, INV-005, INV-007).

#### Scenario: Respecting supports_response_schema=False without failing classification
- **Given** a `ModelGateway.describe("m-no-schema")` returning `supports_response_schema=False`
- **When** evaluating a classification `Program` bound to `"m-no-schema"`
- **Then** `ModelRequest` carries `response_format="json"` and `response_schema=None`, valid JSON returned in `ModelResponse.text` scores as `VALID`, and non-JSON model output (such as a refusal or truncation) scores as `FORMAT_ERROR` without aborting the run.

#### Scenario: Reflection requests text and infrastructure errors abort cleanly
- **Given** an optimization run whose reflection call runs via `ModelGateway.complete`
- **When** the reflection request is dispatched, or a task call raises `ModelGatewayError` or `ModelRequestCancelled`
- **Then** the reflection `ModelRequest` carries `response_format="text"` and `response_schema=None`, `ModelGatewayError` aborts execution instead of becoming `FORMAT_ERROR`, and `ModelRequestCancelled` transitions the run to `CANCELLED`.

### Requirement: Logical request metering without engine retry loops
The host `ModelGateway` SHALL own retries, rate-limiting, timeouts, and raw HTTP logs. The engine SHALL record logical requests, cumulative `TokenUsage`, `attempt_count`, `elapsed_seconds`, `provider_request_id`, `response_model`, and `http_status` from `ModelResponse`/`ModelGatewayError` into `RuntimeStatistics` without storing secrets or raw prompts (`tests/unit/test_runtime_gateway.py`, `tests/workflows/test_acceptance.py`, INV-012, INV-014, INV-015).

#### Scenario: Aggregating host-retried requests into RuntimeStatistics
- **Given** a host `ModelGateway.complete` that internally retries once and returns `ModelResponse(text='{"label":"A"}', usage=TokenUsage(input_tokens=20, output_tokens=5), attempt_count=2, provider_request_id="req-1", http_status=200)`
- **When** evaluation completes
- **Then** `RuntimeStatistics` records 1 logical request, 2 attempts (1 retry), and the reported cumulative token usage without storing raw prompts, credentials, or HTTP bodies.
