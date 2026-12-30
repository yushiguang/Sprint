# Model Gateway Specification

## Purpose

Defines declarative model profile lifecycle management, built-in OpenAI and Azure OpenAI gateway execution without external LM injection, runtime credential isolation, native attempt metering, and optional sanitized exchange tracing.

## Requirements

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
The gateway SHALL deduplicate attempts by run and attempt ID, reject conflicts, group retries by stable request ID and retain reported `Usage`. It MUST isolate worker scopes and honor cancellation. Only an explicit in-memory `trace_sink` MAY receive sanitized exchanges (`tests/unit/test_runtime_gateway.py`, `tests/unit/test_model_gateway.py`, `tests/workflows/test_acceptance.py`, INV-005, INV-012, INV-014, INV-015).

#### Scenario: Metering without persisting raw prompts by default
- **Given** no configured trace sink
- **When** evaluation or optimization invokes the gateway
- **Then** `RuntimeStatistics` retains deduplicated `AttemptRecord` metadata, usage, elapsed time, HTTP status, provider request ID and error code, but no raw prompt or exchange enters storage or ordinary events.

#### Scenario: Per-candidate reports reconcile to the ledger
- **Given** two candidates evaluating overlapping samples on a thread barrier, for fresh and reused seed paths
- **When** one request receives HTTP 429 with usage then succeeds under a different response model name
- **Then** that request counts once with two distinct attempts and both reported usages. Requested and returned models stay distinct. Trace and stored attempts agree on candidate, phase, role, sample and profile; per-report counts reconcile to the corresponding cumulative totals without thread leakage.

#### Scenario: Pre-send failure is not an HTTP attempt
- **Given** a scripted resolver or request preparation error before transport
- **When** executing or cancelling before the send
- **Then** zero HTTP attempts are reported, no synthetic response is invented and the error or cancellation propagates.

#### Scenario: Emitting sanitized full exchange to optional trace sink
- **Given** synthetic secrets in userinfo, URL query and fragment, unknown request and response headers, auth and cookies, plus distinct raw prompt, response and exception markers
- **When** exercising successful, malformed-output and failed calls with and without a trace sink
- **Then** both header directions and URL components are allowlisted, userinfo and fragments are removed, and only the configured sink sees sanitized debug bodies. Stored objects, run failure summaries and normal events contain neither raw exchange markers nor secrets; failures retain only controlled codes and identifiers.

### Requirement: Canonical model behavior and role bindings
`ModelProfile` and the gateway SHALL share canonical settings and protocol capabilities. Fingerprints MUST cover logical endpoint and effective behavior, excluding credentials, URLs and display IDs. Task, reflection and supplied replay profiles MUST retain resolvable immutable snapshots, IDs and digests (`tests/unit/test_model_gateway.py`, `tests/workflows/test_managed.py`, INV-007, INV-010, INV-012, INV-015).

#### Scenario: Reject unapproved configuration
- **Given** a URL-like ID, unknown strategy, arbitrary extra option or predictor override of controlled settings
- **When** validating each configuration
- **Then** the configuration is rejected before persistence or dispatch.

#### Scenario: Same endpoint does not imply the same capability check
- **Given** valid task and invalid reflection settings referring to the same endpoint
- **When** planning optimization with a parameter unsupported by that protocol on the reflection profile only
- **Then** preflight rejects the plan before any write or request; a conflicting definition under an existing profile ID is also rejected.

#### Scenario: Routing matches the validated protocol
- **Given** scripted transports using static endpoints and dynamic resolvers for Chat, Responses and Azure OpenAI
- **When** sending valid classifications over direct and supported deployment paths
- **Then** the actual method, URL, escaped deployment, optional API version, auth, decoding options and protocol-specific strict response schema agree with preflight, without parser defaults or predictor overrides.

#### Scenario: Effective settings survive reopening
- **Given** equivalent profiles with distinct IDs and different host credentials, and a third profile with a changed behavioral option
- **When** opening stored dual-role optimization and profiled replay metadata in a new engine
- **Then** the first two fingerprints agree, the third differs, every role resolves its own historical ID and digest, and replay does not require a gateway.
