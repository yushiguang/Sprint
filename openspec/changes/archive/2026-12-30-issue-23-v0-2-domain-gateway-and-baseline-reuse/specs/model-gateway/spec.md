# Model Gateway Specification

## Purpose

Defines declarative model profile lifecycle management, built-in OpenAI and Azure OpenAI gateway execution without external LM injection, runtime credential isolation, native attempt metering, and optional sanitized exchange tracing.

## ADDED Requirements

### Requirement: Declarative ModelProfile registry without persisted secrets
The engine SHALL manage versioned, pure-JSON `ModelProfile` records via `engine.models` storing only declarative behavioral fields (`endpoint_id`, `model`, decoding/adapter options) and a deterministic `model_fingerprint`. Persistence MUST reject API keys, tokens, URLs, and live LM objects (`tests/unit/test_model_gateway.py::test_model_profile_registry_rejects_secrets_and_urls`, `INV-015`).

#### Scenario: Registering a valid ModelProfile
- **Given** a `SprintEngine` backed by `TaskStorage`
- **When** a caller registers a `ModelProfile` referencing logical `endpoint_id` and decoding parameters
- **Then** the profile is persisted as pure JSON with a stable `model_fingerprint` and retrievable via `engine.models.get` and `engine.models.list` without storing credentials or URLs.

#### Scenario: Rejecting credentials or URLs in ModelProfile
- **Given** a `ModelProfile` payload containing an `api_key`, `base_url`, or live LM instance
- **When** the caller attempts to construct or register the profile
- **Then** registration fails with a validation error before writing to storage.

### Requirement: Built-in ModelGateway with runtime endpoint resolution
The engine SHALL execute all task and reflection requests through its built-in `ModelGateway` configured via `GatewayConfig` (`endpoints` or dynamic `endpoint_resolver`), removing external `dspy.LM` injection. It MUST support OpenAI and internal Azure OpenAI endpoints without adding third-party SDK runtime dependencies (`tests/unit/test_model_gateway.py::test_openai_and_azure_internal_endpoint_routing`, `packaging-verify`).

#### Scenario: Resolving an internal Azure OpenAI endpoint dynamically
- **Given** a `SprintEngine` configured with an `endpoint_resolver` returning an internal Azure proxy URL and credential with `api_version=None`
- **When** a `Program` executes against a `ModelProfile` targeting that `endpoint_id`
- **Then** the built-in gateway resolves the endpoint in memory, issues the request with the configured path mode (`direct` or `azure-deployment`) and auth header (`bearer` or `api-key`), and never persists URLs or credentials.

#### Scenario: Rejecting missing endpoint binding before model calls
- **Given** a `ModelProfile` whose `endpoint_id` is absent from `GatewayConfig`
- **When** a caller plans or executes a run referencing that profile
- **Then** preflight validation reports the missing endpoint error and execution refuses to start.

### Requirement: Native attempt metering and optional sanitized exchange tracing
The built-in gateway SHALL record deduplicated `AttemptRecord` metadata and full token `Usage` in run ledgers without persisting raw prompt request bodies by default. When an optional `trace_sink` is configured, it MUST emit sanitized `ModelCallExchange` records with auth headers stripped while enforcing cancellation and thread isolation (`tests/unit/test_runtime_gateway.py::test_builtin_gateway_metering_sanitized_trace_and_cancel`, `INV-005`, `INV-012`, `INV-014`, `INV-015`).

#### Scenario: Metering without persisting raw prompts by default
- **Given** a `SprintEngine` without a `trace_sink`
- **When** an evaluation or optimization executes model calls
- **Then** `RuntimeStatistics` records deduplicated `AttemptRecord` entries with full token `Usage`, elapsed time, HTTP status, provider request ID, and error code while `TaskStorage` stores no raw request prompt bodies.

#### Scenario: Emitting sanitized full exchange to optional trace sink
- **Given** a `SprintEngine` configured with an observer `trace_sink`
- **When** a reflection or task call completes or yields a `FORMAT_ERROR`
- **Then** `trace_sink` receives the full exchange payload for inspection with `Authorization`, `api-key`, and cookie headers stripped.
