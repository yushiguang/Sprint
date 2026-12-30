# Design: Sprint Engine v0.2 — Domain Model, Built-in ModelGateway, OO Task Handle, and Baseline Evaluation Reuse

## Context

See [`proposal.md`](proposal.md) for motivation and [`architecture/adr/0002-v0-2-domain-model-gateway-and-task-handle.md`](../../../architecture/adr/0002-v0-2-domain-model-gateway-and-task-handle.md) for formal architectural decisions.

Current constraints from the codebase (`sprint-engine` `0.1.0`, `dspy==3.5.1`, `gepa==0.1.4`):
- `dspy.GEPA.compile` and `gepa.api.optimize` expose no `seed_valset_evaluation` parameter; `GEPAEngine.run()` unconditionally evaluates `seed_candidate` via `active_adapter.evaluate(valset, seed_candidate, capture_traces=False)` before `initialize_gepa_state`, which hardcodes `total_num_evals = len(valset)`.
- `dspy==3.5.1` already bundles `dspy.lm15` (`OpenAIChatLM`, `OpenAILM`, `AccessPolicy`, `SyncTransport`, `Request`, `Response`, `Usage`) and `httpx`, so OpenAI and custom internal Azure OpenAI proxy endpoints require zero new runtime dependencies.
- `TaskStorage` stores insertion-ordered `root["runs"]` (`sort_keys=False`) and `optimize` retries resolve `start_repo` at `existing_run.revision`, making revision-pinned auto-matching deterministic under `INV-012`.
- Several existing files already exceed 1,000 LOC (`_managed.py`, `assets.py`, `tasks.py`, `_persistence.py`, `metrics.py`, `_evaluation.py`, `program.py`, tracked in Issue #12), and `pyproject.toml` maintains strict `import-linter` contracts (Issue #11). New v0.2 components MUST be placed in clean, modular files rather than inflating existing >1,000 LOC files or introducing new circular imports.

## Goals / Non-Goals

**Goals:**
- Deliver a clean `0.2.0` / `SCHEMA_VERSION = 2` domain model (`ClassificationSpec`, `ModelProfile`, `Program`) and OO `SprintEngine` → `Task` handle with mandatory two-stage synchronous `Plan -> execute()`.
- Internalize OpenAI and internal Azure OpenAI execution, attempt metering, and cancellation inside `sprint.engine.gateway` on `dspy.lm15` without persisting secrets or raw prompt bodies.
- Eliminate redundant baseline validation during `task.optimize(...)` (Scope I: independent `evaluate` + captured `search:<run_id>:<cid>`) with 0 task-LM calls, full `max_metric_calls` budget release, offline `SampleEvaluator` parity verification, and `ValidationCapture` compatibility.

**Non-Goals:**
- Explicit async `plan.submit()` / internal background thread pools (callers wrap synchronous `plan.execute()` themselves).
- v1 → v2 storage data migration utilities or `classification_engine` compatibility aliases.
- Multi-unit cascades, confusion-matrix ensembling, or `BatchLabeler` (Issues #17, #22 later phase).
- Adding `openai`, `litellm`, or distributed lock dependencies to `packages/engine/pyproject.toml`.

## Decisions

### 1. Three-Layer Immutable Domain Model & Schema v2 Storage Layout

- **Objects** (`storage` / `core`):
  - `ClassificationSpec` (in `core/assets.py` or split `specs.py`): `spec_id`, `schema_version=2`, `search_run_id`, `candidate_id`, `definition_id`, `contract` (`ProgramContract` → `SpecContract`), `predictors` (`instructions` + validated `demos`). Child candidates copy parent `instructions` and `demos` and mutate only updated predictors.
  - `ModelProfile` (in `storage/_contracts.py` or `models.py`): `profile_id`, `endpoint_id`, `model`, `temperature`, `top_p`, `max_tokens`, `reasoning_effort`, `seed`, `adapter_strategy`, `extra_options` (strictly allowlisted non-secret behavioral params), plus deterministic `model_fingerprint` (SHA-256 of canonical JSON). Rejects forbidden keys (`api_key`, `base_url`, `headers`, `token`, live `BaseLM`).
  - `Program` (in `storage/_contracts.py` / `core`): immutable `(program_id, spec_id, model_profile_id, model_profile_digest, spec_digest)`.
- **Root Catalog (`SCHEMA_VERSION = 2`)**:
  - `OBJECT_REF_PREFIX = "obj:v2:"`, `TYPE_TAG = "__sprint_type__"`, `_WIRE_PACKAGE = "sprint.engine"`.
  - Root maps: `definition`, `datasets`, `specs`, `models` (or engine-level model catalog), `programs`, `runs`, `results`, `records`, `validation_records`, `run_metadata`, `comparisons`, `samples`, `diagnostics`, `active`.
  - `_RunMetadata` records `run_id`, `family_id`, `dataset_version`, `split`, `program_id`, `spec_id`, `model_profile_id`, `model_profile_digest`, `baseline_evaluation_ref`, `seen_sample_ids`.
- **Alternative considered**: Embedding `ModelProfile` inside `ClassificationSpec` or keeping v1 wire aliases. Rejected because rules must be reusable across models (Issue #22) and early development favors clean Schema v2 over alias debt.

### 2. Built-in `ModelGateway` on `dspy.lm15` (`runtime`)

- **Configuration & Credential Boundary**:
  - `EndpointConfig`: `protocol: Literal["openai-chat", "openai-responses", "azure-openai"]`, `base_url: str`, `api_key: str | Callable[[], str] | None`, `path_mode: Literal["direct", "azure-deployment"] = "direct"`, `api_version: str | None = None`, `auth_header: Literal["bearer", "api-key"] = "bearer"`, `default_headers: Mapping[str, str] = {}`, `timeout: float = 60.0`, `max_retries: int = 3`.
  - `GatewayConfig`: accepts static `endpoints: Mapping[str, EndpointConfig]` and/or `endpoint_resolver: Callable[[str], EndpointConfig]` (enabling KMS / encrypted DB decryption on demand), plus optional `transport: SyncTransport | None` (for deterministic tests and enterprise proxy overrides).
- **Adapter Execution**:
  - Internal `ModelGateway` resolves `ModelProfile` → `EndpointConfig` in memory, constructs a per-execution bound `dspy.LM` backed by an internal `dspy.lm15.OpenAIChatLM` / `OpenAILM` + thin `SyncTransport` wrapper.
  - For `path_mode="direct"`, requests post to `{base_url}/chat/completions` (or `/responses`); for `path_mode="azure-deployment"`, the transport rewrites to `{base_url}/openai/deployments/{model}/chat/completions` and appends `?api-version=...` only when `api_version` is set.
  - Auth header applies `Authorization: Bearer <key>` (`bearer`) or `api-key: <key>` (`api-key`) solely in the outbound transport layer.
- **Metering & Optional Sanitized Tracing**:
  - Every attempt is intercepted natively by the gateway wrapper, checking `ExecutionControl` cancellation (`ModelRequestCancelled`), recording deduplicated `AttemptRecord` (metadata + `Usage` + `elapsed_seconds` + `http_status` + `provider_request_id` + `outcome` + `error_code`) into `AttemptLedger` without persisting raw prompt payloads.
  - If `observer.trace_sink` is set, the gateway builds a sanitized `ModelCallExchange` (stripping `Authorization`, `api-key`, `x-api-key`, `cookie`, and secret headers case-insensitively) and invokes `trace_sink(exchange)` non-fatally.
- **Alternative considered**: Adding `openai` or `litellm` dependency, or keeping external `dspy.LM` injection. Rejected to preserve minimal dependencies (`dspy==3.5.1`, `gepa==0.1.4`) and full engine lifecycle control.

### 3. Tenant-Transparent Storage & OO `SprintEngine` → `Task` Handle (`storage`, `engine`)

- **Storage Protocol**:
  - Retain 5 core methods on `TaskStorage`. Add optional runtime-checkable `ListableTaskStorage` protocol (`list_tasks(cursor: str | None = None, limit: int = 100) -> tuple[tuple[str, ...], str | None]`) implemented by `MemoryTaskStorage` and `examples/sqlite_storage.py`.
  - Engine-level `ModelProfile` persistence uses a reserved catalog key (or dedicated `ModelStorage` / task-scoped registry cleanly separated from user task IDs, never colliding with user `task_id` namespace).
- **OO Surface**:
  - `SprintEngine(storage=..., gateway=None, runtime=None, observer=None)`
  - `engine.models.{register, list, get, validate}`
  - `engine.tasks.{create, list, get}` → returns immutable revision-pinned lazy `Task` handle (`task.revision`, `task.refresh()`, `task.resolve_commit(...)`, `task.mark_interrupted(...)`).
  - `Task` sub-namespaces: `task.datasets` (incl. `validate`, `apply_reviews`, `add_samples`), `task.specs`, `task.programs`, `task.runs`, `task.results`, `task.samples`, `task.diagnostics`.
  - Concurrency remains lock-free reads + storage CAS `commit_root(expected_revision)` + persisted `root["active"]` exclusivity (no external distributed lock).

### 4. Mandatory Two-Stage Synchronous `Plan -> execute()` (`engine`)

- Execution methods return frozen `Plan` objects (`EvaluationPlan`, `OptimizationPlan`, `ReplayPlan`, `DiagnosticPlan`, `ComparisonPlan`, `DatasetMutationPlan`):
  - Fields: `ok: bool`, `errors: tuple[str, ...]`, `warnings: tuple[str, ...]`, `task_id: str`, `revision: int`, `dataset_version: str`, action-specific resolved bindings (e.g., `baseline_reuse: BaselineReusePlan`, `budget: BudgetPlan`), and synchronous `.execute(*, control: ExecutionControl | None = None)`.
- Shared internal preflight helper computes the `Plan` during both planning and `Commit 1` re-validation so preflight and execution cannot drift.
- Calling `plan.execute()` when `not plan.ok` raises `ValueError` immediately; if the task revision moved since `plan.revision`, `Commit 1 (reserve)` fails atomically with `RevisionConflictError` before any model call.

### 5. Baseline Validation Reuse (Scope I), GEPA Interception & Budget Release (`optimization`, `engine`)

- **Resolution (`workflows/baseline_reuse.py` — new focused module)**:
  - Parameter on `task.optimize(..., baseline_evaluation: Literal["auto"] | str | None = "auto")`.
  - Candidate sources in pinned revision snapshot (`reversed(repo.root["runs"])`):
    1. `mode == "evaluate"` & `status == "SUCCEEDED"` & `meta.split == "validation"` & `meta.program_id == effective_program_id` & `meta.dataset_version == dataset_version` & `meta.model_profile_digest == effective_model_digest`.
    2. `mode in ("search", "run")` & sealed `SearchResult.validation_dataset_version == dataset_version`: any candidate whose exported `program_id == effective_program_id` (and matching `model_profile_digest`) with captured `validation_records`.
  - Offline verification (`INV-008`): verify `records_digest` (when present), exact validation `sample_id` set and gold labels, recompute per-sample `score` and `objective_scores` via `SampleEvaluator` (0 LM calls); reject on any drift.
  - Under `"auto"`: skip non-matching or unverifiable historical runs and record explicit `reason` in `OptimizationPlan.baseline_reuse`; under explicit ref: fail closed immediately.
  - `INV-012` idempotency: `request_key` includes `baseline_evaluation_mode` and resolved `baseline_evaluation_ref` (pinned deterministically at `start_repo` revision).
- **GEPA Adapter Interception & Budget Offset (`_integrations/gepa.py`, `_integrations/capture.py`, `_integrations/callbacks.py`)**:
  - Instead of calling `dspy.GEPA.compile` directly when `precomputed_seed_validation` is supplied, construct `DspyAdapter` and wrap `evaluate(batch, candidate, capture_traces=False)` in `_SeedReusingAdapter`:
    - On the **first** call matching `capture_traces is False`, exact `seed_candidate`, and exact `frozen_val` object identities, return the precomputed `EvaluationBatch(outputs=reconstructed_predictions, scores=scores, trajectories=None, objective_scores=objective_scores)` with **0 task-LM calls**, then disarm the one-shot interceptor.
  - **Budget Release**:
    - `seed_offset = len(frozen_val)` when seed reuse is active, else `0`.
    - Pass `max_metric_calls = config.max_metric_calls + seed_offset` to `gepa.api.optimize` (so `MaxMetricCallsStopper` stops after `config.max_metric_calls` *new* evaluations).
    - Subtract `seed_offset` in `GEPACallbackAdapter.on_budget_updated`, `GEPAStopAdapter` (`SearchSnapshot.metric_calls`), and `extract_gepa_result` (`SearchStatistics.metric_calls`, `num_full_val_evals` excluding reused seed or explicitly tracked, `discovery_metric_calls` clamped to `>= 0`).
    - In `validate_gepa_task`: require `config.max_metric_calls >= 1` when `precomputed_seed_validation is not None`, preserving `config.max_metric_calls > len(validation)` when seed is evaluated fresh.
  - **`ValidationCapture` (`INV-013`)**:
    - Accept optional `precomputed_seed_records: tuple[PredictionRecord, ...] | None`.
    - When `on_valset_evaluated(candidate_idx=0)` fires, verify `scores_by_val_id` and `average_score` match the precomputed records exactly (fail-closed on any mismatch) and bind them under candidate `"0"`.

## Blast-Radius Summary

All 7 registered domains from `architecture/registry/modules.yaml` are affected, staying strictly within `allowed_dependencies`:

| Module ID | Layer | `allowed_dependencies` | Affected Files (Existing + New) | `primary_tests` |
| --- | --- | --- | --- | --- |
| `storage` | `foundation` | `[]` | `_contracts.py`, `results.py`, `storage.py`, `_persistence.py`, `tasks.py` | `test_storage.py`, `test_storage_codec.py`, `test_storage_queries.py` |
| `runtime` | `runtime` | `storage` | `gateway.py`, `events.py`, `_runtime.py`, *(new)* `_lm15_gateway.py` | `test_runtime.py`, `test_runtime_gateway.py`, *(new)* `test_model_gateway.py` |
| `core` | `domain` | `storage` | `program.py`, `assets.py`, `data.py`, `quality.py` | `test_program.py`, `test_program_assets.py`, `test_program_data.py`, `test_quality.py` |
| `evaluation` | `domain` | `storage`, `core`, `runtime` | `scoring.py`, `metrics.py`, `_evaluation.py` | `test_evaluation_scoring.py`, `test_evaluation_metrics.py`, `test_evaluation_dataset.py`, `test_reference.py` |
| `diagnostics` | `domain` | `storage`, `core`, `evaluation` | `diagnostics.py`, `evidence.py`, `sample_sets.py` | `test_diagnostics.py`, `test_diagnostic_sample_sets.py`, `test_search_diagnostics.py` |
| `optimization` | `integration` | `storage`, `core`, `evaluation` | `_integrations/gepa.py`, `_integrations/capture.py`, `_integrations/callbacks.py`, `_integrations/reflection.py` | `test_gepa_search.py`, `test_gepa_reflection_feedback.py`, `test_search_capture.py` |
| `engine` | `workflow` | all 6 lower modules | `__init__.py`, `_engine.py`, `_managed.py`, `workflows/*.py`, *(new)* `workflows/baseline_reuse.py`, *(new)* `plans.py` | `test_acceptance.py`, `test_managed.py`, `test_persisted.py`, *(new)* `test_baseline_reuse.py` |

### Circular Import & File Size Hygiene (Issues #11, #12)
- **Zero new circular imports**: New modules (`_lm15_gateway.py` in `runtime`, `plans.py` and `workflows/baseline_reuse.py` in `engine`) obey existing `import-linter` contracts; `optimization` MUST NOT import `storage`/`_persistence`/`tasks` (passes only pure `PredictionRecord` tuples and `SampleEvaluator` outputs into `_integrations/gepa.py`).
- **Avoid bloating >1,000 LOC files**: Extract gateway transport logic into `_lm15_gateway.py`, `Plan` classes into `plans.py`, and baseline reuse matching/verification into `workflows/baseline_reuse.py`.

## Invariant Checklist (`INV-001`..`INV-015`)

| Invariant | Impact | Enforcement Strategy |
| --- | --- | --- |
| `INV-001` | Preserved: `test` split strictly excluded from search, reflection, and baseline reuse | `pytest` (`test_gepa_search.py`, `test_acceptance.py`, `test_baseline_reuse.py`) |
| `INV-002` | Preserved: gold labels excluded from gateway inputs & reuse checks | `pytest` (`test_program_data.py`, `test_evaluation_dataset.py`) |
| `INV-003` | **Intentional v1 → v2 update (ADR-0002)**: guard Schema v2 wire stability | `harness:wire-types` (`cli.py generate --allow-breaking-wire-change`), `test_storage_codec.py` |
| `INV-004` | Enhanced: `Plan.execute()` enforces CAS `expected_revision` + `active` lease | `pytest` (`test_storage.py`, `test_managed.py`) |
| `INV-005` | Preserved: cancellation across built-in gateway & seed-reused search | `pytest` (`test_runtime.py`, `test_search_capture.py`, `test_managed.py`) |
| `INV-006` | Preserved: reflection diagnostic filtering unchanged | `pytest` (`test_gepa_reflection_feedback.py`) |
| `INV-007` | Preserved: strict JSON schema & `FORMAT_ERROR` vs fatal error separation | `pytest` (`test_program.py`, `test_gepa_search.py`, `test_model_gateway.py`) |
| `INV-008` | Extended: reused seed `PredictionRecord`s verified offline by `SampleEvaluator` | `pytest` (`test_reference.py`, `test_baseline_reuse.py`) |
| `INV-009` | Preserved: digest & provenance alignment on `(program_id, model_profile_digest, dataset_version)` | `pytest` (`test_diagnostics.py`, `test_search_diagnostics.py`) |
| `INV-010` | Extended: cross-process restoration of `ClassificationSpec` + `ModelProfile` + `Program` | `pytest` (`test_program_assets.py`, `test_persisted.py`) |
| `INV-011` | **Intentional v0.1 → v0.2 breaking API**: update Griffe snapshot & `import-linter` | `import-linter`, `griffe:api-snapshot`, `packaging-verify` |
| `INV-012` | Extended: revision-pinned `request_key` + native gateway attempt dedup | `pytest` (`test_managed.py`, `test_runtime_gateway.py`, `test_baseline_reuse.py`) |
| `INV-013` | Extended: `ValidationCapture` pre-seeding for reused candidate `"0"` fails closed | `pytest` (`test_search_capture.py`, `test_baseline_reuse.py`) |
| `INV-014` | Simplified & strengthened: built-in gateway per-thread isolation replaces lazy LM patching | `pytest` (`test_runtime.py`, `test_model_gateway.py`, `test_acceptance.py`) |
| `INV-015` | Strengthened: reject secrets/URLs in `ModelProfile`; strip auth headers in `trace_sink` | `pytest` (`test_storage_codec.py`, `test_model_gateway.py`) |

## Risks / Trade-offs

- **Internal Azure proxy URL/header variations** → Support explicit `path_mode` (`"direct"` vs `"azure-deployment"`), `auth_header` (`"bearer"` vs `"api-key"`), optional `api_version`, `default_headers`, and injectable `SyncTransport` so edge proxy quirks require configuration rather than code patches.
- **GEPA upstream internals (`gepa==0.1.4`)** → Calling `gepa.api.optimize` with a wrapped `DspyAdapter` relies only on `GEPAAdapter.evaluate` and `dspy.teleprompt.gepa.gepa_utils.DspyAdapter` + `DspyGEPAResult` (pinned exact versions `dspy==3.5.1`, `gepa==0.1.4`); cover with contract tests against real GEPA runs.
- **Large cross-domain refactor blast radius** → Sequence implementation strictly bottom-up by architecture layer (`storage` → `runtime` → `core` → `evaluation`/`diagnostics` → `optimization` → `engine` → registry/LikeC4/docs) with tests passing at every boundary.
- **Existing tests relying on `DummyLM` injection** → Provide a first-class deterministic in-memory `MockTransport` / scripted gateway test helper in `tests/` (zero network calls, identical contract testing).

## Migration Plan

1. Bump `packages/engine/pyproject.toml` version `0.1.0` → `0.2.0` (keep `[project].dependencies = ["dspy==3.5.1", "gepa==0.1.4"]`).
2. Update `tools/harness/` wire baseline naming/guards as needed for Schema v2 (`ADR-0002`), update `architecture/registry/{modules,invariants,capabilities}.yaml` and `architecture/model/*.c4`.
3. Regenerate `architecture/generated/*` via `tools/harness/cli.py generate --allow-breaking-wire-change`.
4. Update `examples/` and `apps/docs/` Living Engine Docs to reflect `0.2.0` `SprintEngine` API.

## Required Verification Checks (Before Merge)

```sh
uv run --directory packages/engine ruff check src tests examples
uv run --directory packages/engine mypy src
uv run --directory packages/engine pytest
uv run --directory packages/engine lint-imports
uv run --directory packages/engine python tests/packaging/verify.py
uv run --directory packages/engine python ../../tools/harness/cli.py validate
uv run --directory packages/engine python ../../tools/harness/cli.py check
uv run --directory packages/engine pytest ../../tools/harness/tests -v
```
