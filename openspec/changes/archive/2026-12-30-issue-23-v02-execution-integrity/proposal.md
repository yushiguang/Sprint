## Why

Refs #23 ([Feature / RFC](https://github.com/yushiguang/Sprint/issues/23)). At [PR #24](https://github.com/yushiguang/Sprint/pull/24) revision `24971855`, offline writes can outlive cancellation, runtime credentials can enter the codec, planning and execution can disagree about evidence or cost, and GEPA can exceed the advertised scoring budget. The v0.2 type and API gates also fail. These issues block trusting a Plan before committing work.

## What Changes

- Bind cancellation to publication, reject invalid requests before writes and execute the exact immutable request inspected in preflight.
- Use one persistence admission table, sanitized trace boundary, model option contract, strict classification path and per-request accounting model.
- Preserve historical bindings and verify each source against sealed evidence and offline scoring before diagnosis or reuse.
- Enforce a hard cap on newly scored search samples, separate post-test estimates and retain only fully validated candidates.
- Restore mypy and Griffe checks without loosening unrelated compatibility gates.

## Capabilities

### Modified Capabilities

- `task-management`: cancellation, immutable versions, read-only preparation, idempotency, storage and migration gates.
- `model-gateway`: effective settings, independent role bindings, exchange privacy and metering.
- `evaluation-scoring`: strict normalization and offline parity.
- `diagnostics`: independent source verification and review integrity.
- `optimization`: pinned Scope I decisions, sealed capture and whole-batch limits.

## Impact

Modules: `storage`, `runtime`, `core`, `evaluation`, `diagnostics`, `optimization`, `engine`; also the harness and derived architecture views. Preserve INV-001, INV-002, INV-003, INV-004, INV-005, INV-006, INV-007, INV-008, INV-009, INV-010, INV-011, INV-012, INV-013, INV-014 and INV-015 (see design for tests).

**BREAKING** only for five accidental runtime v2 wire IDs per [ADR-0003](../../../../architecture/adr/0003-v02-execution-integrity.md). Keep rejecting v1; no new public removals beyond ADR-0002's exact 0.1.0 → 0.2.0 migration. Preserve `ClassificationSpec × ModelProfile`, synchronous execution and storage CAS.

## Non-goals

No new dependencies, optimizer fork, async jobs, v1 reader, or expansion of reuse to replay/test. Defer the imported-snapshot cross-generation holdout issue, existing post-seal cancellation/result discrepancy, stop-callback identity, recovery-documentation work and no-trace memory optimization. Existing isolation and recovery tests remain mandatory.
