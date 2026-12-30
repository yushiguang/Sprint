# Tasks

## 1. Storage & Schema v2 Foundation (`storage`)

- [x] 1.1 Bump `packages/engine/pyproject.toml` version from `0.1.0` to `0.2.0` (preserving `dependencies = ["dspy==3.5.1", "gepa==0.1.4"]`) and update `_persistence.py` to `SCHEMA_VERSION = 2`, `OBJECT_REF_PREFIX = "obj:v2:"`, `TYPE_TAG = "__sprint_type__"`, and `_WIRE_PACKAGE = "sprint.engine"`, removing legacy `classification_engine` v1 wire aliases; verify with `tests/unit/test_storage_codec.py::test_schema_v2_wire_roundtrip_and_rejects_v1` (`INV-003`, `INV-015`).
- [x] 1.2 Add immutable pure-JSON `ModelProfile` (with deterministic `model_fingerprint` and strict secret/URL rejection) and `Program` (`spec_id`, `model_profile_id`, digests) contracts in `_contracts.py` and expand root catalog keys (`specs`, `models`, `programs`) in `_persistence.py`; verify with unit tests in `tests/unit/test_storage_codec.py` covering allowlist roundtrip and forbidden secret keys (`INV-015`).
- [x] 1.3 Add optional `ListableTaskStorage` protocol (`list_tasks(cursor, limit)`) in `storage.py`, implement it in `MemoryTaskStorage` and `examples/sqlite_storage.py`, and preserve all 5 core `TaskStorage` CAS/immutability/isolation contracts; verify with `tests/unit/test_storage.py` and `tests/unit/test_storage_queries.py` (`INV-004`).

## 2. Built-in ModelGateway & Runtime (`runtime`)

- [x] 2.1 Implement `EndpointConfig`, `GatewayConfig` (static `endpoints` + dynamic `endpoint_resolver` + injectable `SyncTransport`), and `ModelCallExchange` in `gateway.py` and new module `_lm15_gateway.py` on top of `dspy.lm15` (`OpenAIChatLM` / `OpenAILM`), supporting OpenAI and internal Azure OpenAI proxy routing (`direct` and `azure-deployment` path modes, `bearer` and `api-key` auth headers, optional `api_version`); verify with `tests/unit/test_model_gateway.py::test_openai_and_azure_internal_endpoint_routing` and `tests/unit/test_model_gateway.py::test_model_profile_registry_rejects_secrets_and_urls` (`INV-015`).
- [x] 2.2 Wire native attempt metering (`AttemptRecord` with full `Usage`, HTTP status, provider request ID, elapsed time, no persisted raw prompts), cancellation interception (`ModelRequestCancelled`), per-thread isolation, and optional header-stripped `trace_sink` into `_runtime.py`, removing legacy external `dspy.LM` lazy-patching branches; verify with `tests/unit/test_runtime.py` and `tests/unit/test_runtime_gateway.py::test_builtin_gateway_metering_sanitized_trace_and_cancel` (`INV-005`, `INV-007`, `INV-012`, `INV-014`, `INV-015`).

## 3. Three-Layer Core Domain Assets (`core`)

- [x] 3.1 Rename and refactor `assets.py` and `program.py` around `ClassificationSpec` (pure-JSON rules, structural contract, learned `instructions` and `demos` inherited by child candidates) and `Program` (`ClassificationSpec × ModelProfile`), keeping `Dataset` versioning strictly scoped to sample/review mutations; verify with `tests/unit/test_program.py`, `tests/unit/test_program_assets.py::test_three_layer_spec_profile_program_roundtrip_and_inheritance`, and `tests/unit/test_program_data.py` (`INV-002`, `INV-007`, `INV-010`, `INV-015`).

## 4. Evaluation & Diagnostics Alignment (`evaluation`, `diagnostics`)

- [x] 4.1 Update `_evaluation.py` and `metrics.py` to execute via built-in `ModelGateway` and expose a reusable offline verification helper (`SampleEvaluator` score + objective + `records_digest` + gold/sample alignment check with 0 LM calls) for baseline validation reuse; verify with `tests/contracts/test_reference.py`, `tests/unit/test_evaluation_scoring.py`, `tests/unit/test_evaluation_metrics.py`, and `tests/unit/test_evaluation_dataset.py` (`INV-002`, `INV-007`, `INV-008`, `INV-014`).
- [x] 4.2 Update `diagnostics.py`, `evidence.py`, and `sample_sets.py` so evidence alignment anchors cleanly on `(program_id, model_profile_digest, dataset_version)` without embedding diagnostic labels inside `ClassificationSpec` or `Program`; verify with `tests/unit/test_diagnostics.py`, `tests/unit/test_diagnostic_sample_sets.py`, and `tests/unit/test_search_diagnostics.py` (`INV-002`, `INV-009`, `INV-013`).

## 5. GEPA Seed Injection, Budget Release & Capture (`optimization`)

- [x] 5.1 Implement `_SeedReusingAdapter` wrapping `DspyAdapter.evaluate` and invoke `gepa.api.optimize` in `_integrations/gepa.py` when precomputed seed validation records are supplied, executing 0 task-LM calls for candidate `"0"` and preserving parent `instructions`/`demos` inheritance on derived candidates; verify with `tests/contracts/test_gepa_search.py` and `tests/contracts/test_gepa_reflection_feedback.py` (`INV-001`, `INV-006`, `INV-007`).
- [x] 5.2 Implement `max_metric_calls` budget offset correction in `_integrations/gepa.py` and `_integrations/callbacks.py` (`MaxMetricCallsStopper` offset `+len(valset)`, reported `metric_calls` / `SearchSnapshot` / `budget_updated` adjusted back, relaxing `max_metric_calls > len(validation)` when seed reuse is active); verify with `tests/contracts/test_gepa_search.py::test_reused_seed_releases_full_max_metric_calls_budget` (`INV-005`).
- [x] 5.3 Extend `ValidationCapture` in `_integrations/capture.py` to accept pre-verified candidate `"0"` `PredictionRecord`s and fail-closed verify GEPA's `on_valset_evaluated(candidate_idx=0)` event before sealing; verify with `tests/contracts/test_search_capture.py` (`INV-005`, `INV-013`).

## 6. Unified OO Engine, Task Handle, Plans & Baseline Reuse (`engine`)

- [x] 6.1 Implement `workflows/baseline_reuse.py` resolving Scope I baseline validation sources (`evaluate` runs and captured `search:<run_id>:<cid>`) under `"auto"`, explicit ref (fail-closed), and `None` (disabled), pinned to `start_repo` revision and verified offline via `SampleEvaluator` + `records_digest`; verify with `tests/workflows/test_baseline_reuse.py::test_auto_explicit_and_disabled_baseline_reuse_scope_1` and `test_reused_records_offline_scoring_and_objective_parity` (`INV-001`, `INV-008`, `INV-012`, `INV-013`).
- [x] 6.2 Implement frozen `Plan` objects (`EvaluationPlan`, `OptimizationPlan`, `ReplayPlan`, `DiagnosticPlan`, `ComparisonPlan`, `DatasetMutationPlan`) in `plans.py` with read-only zero-LM preflight, reuse/budget breakdown, and synchronous `.execute(control=...)` (no async `.submit()`), enforcing CAS `expected_revision` before any model call; verify with `tests/workflows/test_managed.py::test_two_stage_plan_execute_sync_and_invalid_plan_rejection` (`INV-004`, `INV-005`, `INV-012`).
- [x] 6.3 Implement unified `SprintEngine` (`engine.models`, `engine.tasks`) and revision-pinned lazy `Task` handle (`task.datasets`, `task.specs`, `task.programs`, `task.runs`, `task.results`, `task.samples`, `task.diagnostics`, `task.evaluate`, `task.optimize`, `task.replay`, `task.compare`, `task.diagnose`, `task.refresh`) across `__init__.py`, `_engine.py`, `_managed.py`, `tasks.py`, and `workflows/*.py`, updating `examples/offline.py`; verify with `tests/workflows/test_acceptance.py`, `tests/workflows/test_managed.py`, `tests/workflows/test_persisted.py`, and `tests/unit/test_storage_queries.py::test_task_handle_lazy_reads_and_list_tasks` (`INV-001`..`INV-015`).

## 7. Architecture SSOT, Docs Sync & Full Verification

- [x] 7.1 Update `architecture/registry/{modules,invariants,capabilities}.yaml` (registering new files, updating `INV-003` for Schema v2 per ADR-0002, updating verification test nodeids), `architecture/model/*.c4`, and `tools/harness/` if wire baseline filename/schema version guard updates are needed; regenerate `architecture/generated/*` with `uv run --directory packages/engine python ../../tools/harness/cli.py generate --allow-breaking-wire-change` and verify `uv run --directory packages/engine pytest ../../tools/harness/tests -v`.
- [x] 7.2 Update `apps/docs/` Living Engine Docs to document the `v0.2` `SprintEngine` / `Task` handle / `ModelGateway` / `Plan -> execute()` / baseline reuse APIs and verify `npm --prefix apps/docs run build` passes cleanly.
- [x] 7.3 Run full engine and harness verification suite from repo root: `ruff check src tests examples`, `mypy src`, `pytest`, `lint-imports`, `python tests/packaging/verify.py`, `python ../../tools/harness/cli.py validate`, and `python ../../tools/harness/cli.py check`.

## Workflow follow-up

- Run independent clean-context adversarial audit via `sprint-auditor` against this change's delta specs, `INV-001`..`INV-015`, Griffe diff, and `import-linter` contracts.
- Archive the completed OpenSpec change and merge delta specs into `openspec/specs/` via `sprint-view-sync`.
