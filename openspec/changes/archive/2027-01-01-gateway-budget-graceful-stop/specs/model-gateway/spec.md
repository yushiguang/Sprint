# Spec Delta: model-gateway

## MODIFIED Requirements

### Requirement: Controlled response format contract and failure isolation
`ModelRequest` SHALL declare `response_format: Literal["text", "json"]` and optional strict `response_schema` (only when `role="task"` and `supports_response_schema=True`). `ModelResponse.text` MUST remain plain `str` so invalid JSON scores `FORMAT_ERROR`, while `ModelGatewayError` aborts, `ModelRequestCancelled` cancels, and `ModelBudgetExhaustedError(ModelGatewayError)` explicitly signals host budget exhaustion while recording `AttemptRecord(outcome="error")` (`tests/unit/test_model_gateway.py`, `tests/workflows/test_gepa_budget_interruption.py`, INV-005, INV-007, INV-015).

#### Scenario: Respecting supports_response_schema=False without failing classification
- **Given** a `ModelGateway.describe("m-no-schema")` returning `supports_response_schema=False`
- **When** evaluating a classification `Program` bound to `"m-no-schema"`
- **Then** `ModelRequest` carries `response_format="json"` and `response_schema=None`, valid JSON returned in `ModelResponse.text` scores as `VALID`, and non-JSON model output (such as a refusal or truncation) scores as `FORMAT_ERROR` without aborting the run.

#### Scenario: Reflection requests text and infrastructure errors abort cleanly
- **Given** an optimization run whose reflection call runs via `ModelGateway.complete`
- **When** the reflection request is dispatched, or a task call raises `ModelGatewayError` or `ModelRequestCancelled`
- **Then** the reflection `ModelRequest` carries `response_format="text"` and `response_schema=None`, non-budget `ModelGatewayError` aborts execution instead of becoming `FORMAT_ERROR`, and `ModelRequestCancelled` transitions the run to `CANCELLED`.

#### Scenario: Host gateway signals explicit budget exhaustion distinctly from transient faults
- **Given** a host `ModelGateway.complete` implementation that enforces token or cost quotas
- **When** the gateway raises `ModelBudgetExhaustedError("quota reached", error_code="QUOTA_EXCEEDED", http_status=429, usage=TokenUsage(input_tokens=10, output_tokens=0))`
- **Then** the bridge records an `AttemptRecord(outcome="error", error_code="QUOTA_EXCEEDED", http_status=429)` with the reported usage, routes the signal to the search-phase budget exhaustion latch during `phase="SEARCHING"`, fails closed during `phase="EVALUATING"`, and never treats arbitrary non-budget `ModelGatewayError(http_status=429)` as budget exhaustion.
