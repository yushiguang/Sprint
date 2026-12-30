# Proposal: Sprint Engine v0.2 — Domain Model, Built-in ModelGateway, OO Task Handle, and Baseline Evaluation Reuse

> **Refs #23** (Feature / RFC — v0.2 tracking issue), **Refs #22** (implements the foundational `ModelProfile` & `ClassificationSpec × ModelProfile -> Program` layers).
> **Architecture ADR:** [`architecture/adr/0002-v0-2-domain-model-gateway-and-task-handle.md`](../../../architecture/adr/0002-v0-2-domain-model-gateway-and-task-handle.md)

## Why

Independent baseline validation (`evaluate`) and subsequent GEPA optimization (`optimize`) currently share no evaluation artifact reuse path: GEPA unconditionally re-runs full validation on candidate 0, doubling baseline task-LM calls, introducing sampling drift, and consuming `len(validation)` from `max_metric_calls`. Simultaneously, opaque external `dspy.LM` injection prevents the engine from verifying model/decoding parameter parity or managing model lifecycles, flat SDK verbs fragment Agent and caller ergonomics, and rule-only `Program` naming obscures the distinction between rules and executable programs.

## What Changes

- **BREAKING (v0.1 → v0.2, Schema v2)**: Bump `sprint-engine` to `0.2.0` and `SCHEMA_VERSION` to `2`, removing legacy `classification_engine` v1 wire aliases (`INV-003` updated to guard Schema v2 stability per ADR-0002).
- **BREAKING (Three-Layer Domain Model)**: Split rule assets (`ClassificationSpec`, retaining `instructions`, `few-shot demos`, and structural contract inherited by child candidates), declarative model behavioral configs (`ModelProfile`, pure JSON without credentials), and executable combined units (`Program = ClassificationSpec × ModelProfile`).
- **BREAKING (Built-in `ModelGateway`)**: Remove external `dspy.LM` injection (`task_lm`/`reflection_lm`) and manual `bind_lm`. Internalize model lifecycle management (`engine.models`) and request execution on `dspy.lm15` supporting OpenAI and internal Azure OpenAI endpoints via runtime `GatewayConfig` / `endpoint_resolver`, with native attempt metering (metadata + `Usage`, no persisted request bodies) and optional sanitized `trace_sink`.
- **BREAKING (Unified OO SDK & Two-Stage Synchronous `Plan -> execute()`)**: Replace flat `OptimizationEngine` methods with `SprintEngine` (`engine.models`, `engine.tasks`) → revision-pinned lazy `Task` handle (plus optional tenant-transparent `ListableTaskStorage.list_tasks`). Execution methods (`task.evaluate`, `task.optimize`, `task.replay`, `task.compare`, `task.diagnose`) default to returning read-only `Plan` objects whose synchronous `.execute(control=...)` enforces CAS `expected_revision` before any LM call.
- **Baseline Validation Reuse & Budget Release**: `task.optimize` defaults to auto-matching the latest `SUCCEEDED` validation evaluation (Scope I: independent `evaluate` runs and captured `search:<run_id>:<cid>` records) matching `(program_id, model_profile_digest, dataset_version)` — with explicit ref override or disable — verifies records offline via `SampleEvaluator`, injects seed results into GEPA with 0 task-LM calls, pre-seeds `ValidationCapture`, and excludes reused seed calls from `max_metric_calls`.

### Non-Goals

- No explicit async `.submit()` / background job API (callers wrap synchronous `plan.execute()` themselves).
- No v1 → v2 storage data migration tool or backward-compatibility aliases.
- No multi-unit cascades, confusion-matrix ensembling, or `BatchLabeler` (deferred to Issues #17 / #22).
- No new runtime dependencies in `packages/engine/pyproject.toml` (remains `dspy==3.5.1`, `gepa==0.1.4`).

## Capabilities

### New Capabilities

- `model-gateway`: Declarative `ModelProfile` lifecycle management, built-in `dspy.lm15` gateway for OpenAI and Azure OpenAI internal endpoints, runtime credential resolution without secret persistence, native attempt metering, and optional sanitized exchange tracing.

### Modified Capabilities

- `task-management`: Schema v2 wire format, optional `ListableTaskStorage`, three-layer `ClassificationSpec` / `ModelProfile` / `Program` catalog, OO `SprintEngine` → `Task` handle, and mandatory two-stage synchronous `Plan -> execute()`.
- `optimization`: Automatic and explicit baseline validation reuse (Scope I: `evaluate` and `search:<run_id>:<cid>`), GEPA seed injection with 0 task-LM calls, budget release excluding reused seed from `max_metric_calls`, `OptimizationPlan` preflight, and `ValidationCapture` seed compatibility.
- `evaluation-scoring`: Unified `task.evaluate(...) -> EvaluationPlan.execute()` and `task.replay(...)` workflow anchored to `Program` (`ClassificationSpec × ModelProfile`), plus offline re-verification parity for reused validation records.
- `diagnostics`: Aligned `Task` handle diagnostic/review entrypoints (`task.diagnose`, `task.datasets.apply_reviews`, `task.datasets.add_samples`) with evidence anchored to `(program_id, model_profile_digest, dataset_version)`.

## Impact

- **Affected Modules**: `storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization`, `engine`.
- **Impacted Invariants**: `INV-001` (test isolation preserved), `INV-002` (gold exclusion preserved), `INV-003` (migrated to Schema v2 per ADR-0002), `INV-004` (CAS revision pinning inside `Plan.execute()`), `INV-005` (cancellation across built-in gateway and seed reuse), `INV-006` (reflection isolation preserved), `INV-007` (strict JSON parsing preserved), `INV-008` (offline re-verification of reused seed records), `INV-009` (diagnostic digest alignment), `INV-010` (cross-process `ClassificationSpec` + `ModelProfile` restoration), `INV-011` (breaking v0.2 public API surface + import-linter contracts), `INV-012` (deterministic `request_key` with revision-pinned auto-match), `INV-013` (`ValidationCapture` seed pre-seeding fail-closed), `INV-014` (built-in gateway thread isolation replacing lazy LM patching), `INV-015` (zero credentials/URLs in storage; header stripping in `trace_sink`).
- **Compatibility**: Intentional breaking public API (`0.1.0 -> 0.2.0`) and Schema v1 → v2 wire change governed by ADR-0002 (`--allow-breaking-wire-change`).
