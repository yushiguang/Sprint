# ADR-0002: v0.2 Domain Model, Built-in ModelGateway, OO Task Handle, and Baseline Evaluation Reuse

- **Status:** Accepted
- **Date:** 2026-12-30
- **Deciders:** Sprint maintainers
- **Supersedes:** None (amends v1 wire stability scope in ADR-0001 for planned v0.1 → v0.2 schema upgrade)
- **Related Issues:** Refs #23 (v0.2 tracking issue), Refs #22 (partial foundation: `ModelProfile` & `ClassificationSpec × ModelProfile -> Program`)

## Context

`sprint-engine` v0.1.0 validated the core classification evaluation, GEPA search, persistence, and offline diagnostic workflows, but real-world usage exposed four tightly coupled architectural limitations:

1. **Redundant baseline evaluation and wasted search budget**: Independent `evaluate_program(..., split="validation")` runs and subsequent `optimize()` runs share no artifact reuse path. Upstream `dspy.GEPA.compile` / `gepa.api.optimize` / `GEPAEngine.run` unconditionally re-evaluate `seed_candidate` on the full validation split before `initialize_gepa_state`, doubling baseline task-LM calls, introducing sampling drift, and charging `len(validation)` against `max_metric_calls`.
2. **Missing declarative model versioning & opaque external LM injection**: Because `v0.1` injects opaque `dspy.LM` objects (`task_lm`, `reflection_lm`) and stores only an optional loose `profile_id` string in `_RunMetadata`, the engine cannot verify whether model ID or decoding parameters (`temperature`, `max_tokens`, etc.) changed between runs, nor manage model lifecycles across multi-model workflows (Issue #22). It also forces complex lazy LM instrumentation to capture usage.
3. **Domain naming ambiguity**: Referring to rule-only assets (prompt instructions, few-shot demos, structural signature contract) as `Program` / `ProgramAsset` conflicts with user intuition that a "Program" is executable (rules + model).
4. **Fragmented flat SDK and preflight gap**: Callers alternate between flat `OptimizationEngine` verbs (`evaluate_program`, `optimize`, `replay_predictions`, `compare_results`) with inconsistent naming and `TaskView` read sub-views, pass `(task_id, expected_revision)` repeatedly, lack tenant-transparent task discovery (`list_tasks`), and lack a mandatory preflight plan step for Agents/users to inspect reuse decisions and cost estimates before execution.

Because `sprint-engine` is still in early development (`0.1.0 -> 0.2.0`) with no production legacy databases requiring migration, we choose a clean `v0.2` architectural and `SCHEMA_VERSION = 2` upgrade rather than accumulating compatibility aliases.

## Decision

Upgrade `sprint-engine` from `0.1.0` to **`0.2.0`** with five coherent architectural decisions:

### 1. Three-Layer Orthogonal Domain Model & Clean Schema v2

Separate rule definitions, declarative model behavior, and executable units into orthogonal pure-JSON immutable artifacts:

- **`ClassificationSpec`** (replaces `ProgramAsset` / `ProgramDefinition` rule concept): Immutable pure-JSON rule & structural contract containing input/output `Signature` schema, predictor topology, and learned inference parameters (`instructions` and `few-shot demos`). Derived optimization candidates automatically inherit parent `instructions` and `demos`, updating only modified components.
- **`ModelProfile`** (new, aligned with Issue #22): Immutable pure-JSON declarative model behavioral specification containing `profile_id`, logical `endpoint_id`, `model` (deployment/model ID), decoding/adapter parameters (`temperature`, `top_p`, `max_tokens`, `reasoning_effort`, `seed`, response-format/adapter strategy), and canonical `model_fingerprint`. **Never** contains URLs, API keys, OAuth tokens, or live HTTP clients (`INV-015`).
- **`Program`** (redefined): Immutable executable unit binding `(ClassificationSpec, ModelProfile)` with its own versioned ID and content digest. Evaluation reports, validation records, diagnostic evidence, and baseline reuse keys anchor on `(program_id, model_profile_digest, dataset_version)`.
- **`Dataset`**: Immutable sample pool (`train`, `validation`, `test`) plus task-level `ContrastLibrary`. New dataset versions are created **only** on sample add/edit/delete or human review application (`apply_reviews` / `add_samples`). Execution/diagnostic derivatives (`PredictionRecord[]`, `SampleSetResult`, confusion matrices) are never embedded inside `ClassificationSpec` or `Program`.
- **Schema v2 Cleanup**: Bump `SCHEMA_VERSION = 2`, remove `_WIRE_PACKAGE = "classification_engine"` and `TYPE_TAG = "__ce_type__"` legacy aliases in favor of clean `sprint.engine` wire identifiers, and regenerate the wire baseline via `tools/harness/cli.py generate --allow-breaking-wire-change`. Update `INV-003` to guard Schema v2 wire stability going forward.

### 2. Engine Built-in `ModelGateway` (Zero New Runtime Dependencies)

Remove external `dspy.LM` injection (`task_lm`, `reflection_lm`, manual `bind_lm`) and internalize model lifecycle management and request execution inside `sprint.engine.gateway` on top of `dspy==3.5.1`'s built-in `dspy.lm15` stack (`pyproject.toml` `[project].dependencies` stays strictly `["dspy==3.5.1", "gepa==0.1.4"]`):

- **Engine Model Registry (`engine.models`)**: Persists and versions non-sensitive `ModelProfile` assets in `TaskStorage` (`register`, `list`, `get`, `validate`).
- **Runtime `GatewayConfig` Injection**: At `SprintEngine(storage=..., gateway=GatewayConfig(...))` startup, host applications supply environment-specific routing and credentials via either:
  - static `endpoints: Mapping[str, EndpointConfig]`, or
  - dynamic `endpoint_resolver: Callable[[str], ResolvedEndpoint]` (allowing hosts to decrypt credentials on demand from KMS or encrypted databases; the engine never persists secrets or endpoint URLs).
- **Protocol Support (OpenAI & Internal Azure OpenAI)**: `EndpointConfig` supports `protocol` (`"openai-chat"`, `"openai-responses"`, `"azure-openai"`), custom `base_url` (e.g., `https://openai-gateway.example/api/v3` or `https://azure-proxy.example/api/v2`), `path_mode` (`"direct"` → `{base_url}/chat/completions` vs `"azure-deployment"` → `{base_url}/openai/deployments/{model}/chat/completions`), `auth_header` (`"bearer"` vs `"api-key"`), optional `api_version` query param, static headers, timeout/retry settings, and injectable `SyncTransport` (for deterministic tests and enterprise proxy overrides).
- **Observability & Storage Hygiene**:
  - The built-in gateway natively produces deduplicated `AttemptRecord` metadata (`run_id`, `phase`, `role`, `candidate_id`, `sample_id`, `model_profile_id`, `attempt_id`, full `Usage`, `elapsed_seconds`, `http_status`, `provider_request_id`, `outcome`, `error_code`) and enforces cancellation (`ModelRequestCancelled`) across threads (`INV-014`).
  - Full request/response bodies are **not** persisted in `TaskStorage` by default (normal inference inputs/rules are reproducible from `Dataset` + `Program` metadata).
  - An optional in-memory `trace_sink` callback on `observer` receives sanitized full `ModelCallExchange` records (with `Authorization`, `api-key`, `cookie`, and secret headers unconditionally stripped) for debugging reflection prompts and `FORMAT_ERROR` raw responses.

### 3. Tenant-Transparent Storage & Object-Oriented `Task` Handle

- **Optional `ListableTaskStorage` Extension**: Preserve `TaskStorage`'s 5 atomic single-task primitives and add an optional `ListableTaskStorage` protocol (`list_tasks(cursor, limit)`) implemented by built-in adapters (`MemoryTaskStorage`, SQLite example). In multi-tenant deployments, hosts wrap `TaskStorage` with tenant filtering and RBAC checks so `SprintEngine` operates tenant-agnostically.
- **Unified OO Entrypoint (`SprintEngine` → `Task`)**:
  - `engine = SprintEngine(storage=..., gateway=..., runtime=..., observer=...)`
  - `engine.models.{register, list, get, validate}`
  - `engine.tasks.{create, list, get}` → returns a revision-pinned lazy `Task` handle (zero object pre-reads).
  - `Task` unifies reads and actions: `task.datasets`, `task.specs`, `task.programs`, `task.runs`, `task.samples`, `task.diagnostics`, `task.evaluate(...)`, `task.optimize(...)`, `task.replay(...)`, `task.compare(...)`, `task.diagnose(...)`, `task.refresh()`.
- **No External Distributed Lock**: Maintain lock-free concurrent reads on immutable revision snapshots and single-writer mutual exclusion via storage-layer CAS `commit_root(expected_revision)` + persisted `root["active"]` lease (`INV-004`).

### 4. Mandatory Two-Stage Synchronous `Plan -> execute()`

- Execution methods (`task.evaluate(...)`, `task.optimize(...)`, `task.replay(...)`, `task.compare(...)`, `task.diagnose(...)`) perform read-only, zero-LM-call preflight validation and return a structured `Plan` object (`EvaluationPlan`, `OptimizationPlan`, etc.) containing `ok`, `errors`, `warnings`, pinned `revision`, resolved baseline reuse metadata, and call budget estimates.
- Execution happens **only** via `plan.execute(control=...)`, which runs **synchronously** (no explicit async `.submit()` in `v0.2`; hosts wrap `plan.execute` in threads/queues as needed).
- `plan.execute()` automatically carries `expected_revision = plan.revision` and the exact resolved execution bindings. If concurrent writes mutated the task between planning and execution, `Commit 1 (reserve)` fails fast with `RevisionConflictError` **before any model call**.

### 5. Baseline Validation Reuse (Scope I) & Budget Release

- `task.optimize(program_id, ..., baseline_evaluation="auto" | "<ref>" | None)` resolves reusable validation evidence for the seed `Program`:
  - **`"auto"` (default)**: Scans committed runs in the pinned revision snapshot (newest-first) for the latest `SUCCEEDED` validation evidence matching `(program_id, model_profile_digest, dataset_version, split="validation")` across **Scope I**:
    1. independent `evaluate` runs (`split="validation"`), and
    2. historical `optimize` runs with captured validation records (`search:<run_id>:<candidate_id>`).
  - **Explicit reference (`"<run_id>"` or `"search:<run_id>:<cid>"`)**: Strictly validates alignment and fails closed (`ValueError` / `ObjectNotFoundError`) on any mismatch.
  - **`None`**: Disables reuse and forces fresh seed validation.
- **Offline Integrity Verification (`INV-008`, `INV-013`)**: Before adopting reused `PredictionRecord`s, the engine verifies `records_digest`, exact validation `sample_id` and gold label alignment, and deterministically recomputes per-sample `score` and `objective_scores` via `SampleEvaluator` with 0 LM calls.
- **GEPA Integration & Budget Release**:
  - Wrap `DspyAdapter.evaluate` when invoking `gepa.api.optimize` so the initial seed full-validation call returns precomputed `(outputs, scores, objective_scores)` with **0 task LM calls** (no pickle `gepa_state.bin`, preserving `INV-015`).
  - Pre-seed `ValidationCapture` with the verified candidate `"0"` records and validate against GEPA's `on_valset_evaluated(candidate_idx=0)` event (`INV-013`).
  - **Budget Release**: Reused seed validation does **not** consume `max_metric_calls`. Internally offset GEPA's `MaxMetricCallsStopper` by `+len(validation)` and subtract the offset from `SearchStatistics.metric_calls`, `SearchSnapshot.metric_calls`, and `budget_updated` events; relax `max_metric_calls > len(validation)` validation when seed reuse is active.

## Consequences

### Positive
- Eliminates redundant seed validation LM calls and baseline score drift while freeing 100% of `max_metric_calls` for search exploration.
- Establishes declarative `ModelProfile` and `ClassificationSpec × ModelProfile -> Program` foundations directly aligned with Issue #22.
- Unifies SDK ergonomics for both human developers and Agents (OO `Task` handle, symmetric verbs, mandatory inspectable `Plan -> execute()`).
- Eliminates fragile external `dspy.LM` monkey-instrumentation and delivers uniform native attempt metering and cancellation for OpenAI and internal Azure OpenAI endpoints without adding third-party dependencies.
- Removes `classification_engine` legacy persistence baggage early before production data lock-in.

### Negative / Trade-offs
- **Breaking v0.1 → v0.2 upgrade**: Public API (`OptimizationEngine` → `SprintEngine`, `ProgramAsset` → `ClassificationSpec` / `Program`, two-stage `Plan.execute()`) and persisted Schema v1 → v2 wire types change incompatibly; requires `0.2.0` bump, harness wire baseline regeneration (`--allow-breaking-wire-change`), and updating tests/docs/examples.
- **Broad blast radius**: Touches all 7 engine domains (`storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization`, `engine`), requiring phased implementation and full invariant re-verification.

## Alternatives Considered

1. **Incremental v0.1 patch (explicit `baseline_evaluation_ref` only, keeping opaque `dspy.LM` and flat API)**: Lower short-term diff, but leaves model-config drift unguarded under auto-matching and forces a second rewrite soon after for Issue #22 and SDK unification.
2. **Keep v1 wire aliases (`_WIRE_PACKAGE = "classification_engine"`) alongside renamed classes**: Unnecessary maintenance burden during pre-production development with no legacy production DBs to migrate.
3. **Add `openai` or `litellm` to `[project].dependencies`**: Violates minimal dependency policy (`dspy==3.5.1` already ships `dspy.lm15` + `httpx` covering OpenAI and customizable Azure OpenAI transports).
4. **External distributed lock on `Task` handles / default async `Job` handle**: Distributed locks block concurrent readers and still require storage fencing; default async handles leak hidden thread pools into host runtimes. Synchronous `plan.execute()` + storage CAS/`active` is simpler and strictly safer.

## Migration & Compatibility

- Package version bumped to `0.2.0` in `packages/engine/pyproject.toml`.
- `SCHEMA_VERSION` bumped to `2` in `packages/engine/src/sprint/engine/_persistence.py`; v1 task payloads are explicitly unsupported in `0.2.0`.
- `architecture/registry/{modules,invariants,capabilities}.yaml`, `architecture/model/*.c4`, and `architecture/generated/*` updated via `tools/harness/cli.py generate --allow-breaking-wire-change` as part of v0.2 rollout.
