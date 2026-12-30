"""SprintEngine v0.2 entrypoint: ModelRegistry, TaskRegistry, and Plan->execute()."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

import dspy

from ._contracts import (
    ClassificationTask,
    Dataset,
    GEPAConfig,
    ModelProfile,
    Program,
    RuntimeConfig,
)
from ._evaluation import DatasetEvaluator
from ._integrations.gepa import search
from ._managed import (
    ManagedTasks,
    _check_training_eligibility,
    _decode_evaluation_policy,
    _extract_report_from_run,
    _next_dataset_version,
    _require_nonblank,
    _validate_candidate_ref,
)
from ._persistence import Repository, empty_root, paginate_items
from ._runtime import ExecutionContext, ExecutionControl
from .assets import SpecDefinition, bind_program
from .data import validate_dataset, validate_evaluation_dataset
from .diagnostics import diagnose_dataset
from .gateway import GatewayConfig, ModelCallExchange, ModelGateway
from .metrics import compare_reports
from .plans import (
    BaselineReusePlan,
    BudgetPlan,
    ComparisonPlan,
    DatasetMutationPlan,
    DiagnosticPlan,
    EvaluationPlan,
    OptimizationPlan,
    ReplayPlan,
)
from .program import ClassificationJSONAdapter
from .quality import DataQualityReport
from .quality import validate_dataset as inspect_dataset
from .results import (
    EvaluationResult,
    OptimizationResult,
    PredictionInput,
    PredictionRecord,
    RuntimeStatistics,
)
from .sample_sets import (
    ReviewDecision,
    SampleSetPlan,
    SampleSetResult,
    prepare_next_snapshot,
)
from .storage import (
    CommitConflictError,
    ListableTaskStorage,
    ObjectNotFoundError,
    StorageCorruptionError,
    TaskNotFoundError,
    TaskStorage,
)
from .tasks import Page, Task
from .workflows import validation
from .workflows._publication import offline_execution
from .workflows.baseline_reuse import resolve_baseline_validation
from .workflows.evaluation import compare_results as _compare_results
from .workflows.evaluation import evaluate_program as _evaluate_program
from .workflows.evaluation import replay_predictions as _replay_predictions
from .workflows.optimization import optimize as _optimize
from .workflows.samples import add_samples as _add_samples
from .workflows.samples import apply_reviews as _apply_reviews
from .workflows.samples import diagnose as _diagnose

MODEL_CATALOG_TASK_ID = "__sprint_models__"

__all__ = [
    "MODEL_CATALOG_TASK_ID",
    "ModelRegistry",
    "ObserverConfig",
    "SprintEngine",
    "TaskRegistry",
]


def _reject_reserved_task_id(task_id: str) -> str:
    checked = _require_nonblank("task_id", task_id)
    if checked == MODEL_CATALOG_TASK_ID:
        raise ValueError(f"task_id {MODEL_CATALOG_TASK_ID!r} is reserved for the internal model catalog")
    return checked


@dataclass(frozen=True)
class ObserverConfig:
    """Optional observability hooks for engine events and sanitized gateway exchanges."""

    event_handler: Callable[[Any], None] | None = None
    trace_sink: Callable[[ModelCallExchange], None] | None = None


class ModelRegistry:
    """Versioned registry for declarative, secret-free ``ModelProfile`` assets."""

    def __init__(self, engine: SprintEngine) -> None:
        self._engine = engine

    def register(self, profile: ModelProfile) -> ModelProfile:
        """Persist a validated pure-JSON ``ModelProfile`` in the engine model catalog."""
        if not isinstance(profile, ModelProfile):
            raise TypeError(f"profile must be a ModelProfile, got {type(profile).__name__}")
        storage = self._engine._require_storage()
        repo = Repository(storage, MODEL_CATALOG_TASK_ID)
        locked_rev = repo.revision
        if locked_rev == 0:
            repo.root = empty_root()
        obj_ref = repo.put(profile)
        models_sec = repo.root.setdefault("models", {})
        existing_ref = models_sec.get(profile.profile_id)
        if existing_ref is not None:
            if existing_ref == obj_ref:
                return profile
            raise CommitConflictError(
                MODEL_CATALOG_TASK_ID,
                profile.profile_id,
                f"ModelProfile {profile.profile_id!r} already exists with different configuration",
            )
        models_sec[profile.profile_id] = obj_ref
        repo.commit(locked_rev, commit_id=f"register-model:{profile.profile_id}:{locked_rev}")
        return profile

    def get(self, profile_id: str) -> ModelProfile:
        """Fetch a registered ``ModelProfile`` by ``profile_id``."""
        _require_nonblank("profile_id", profile_id)
        storage = self._engine._require_storage()
        repo = Repository(storage, MODEL_CATALOG_TASK_ID)
        if repo.revision == 0:
            raise ObjectNotFoundError(MODEL_CATALOG_TASK_ID, f"models:{profile_id}")
        ref = repo.root.get("models", {}).get(profile_id)
        if ref is None:
            raise ObjectNotFoundError(MODEL_CATALOG_TASK_ID, f"models:{profile_id}")
        profile = repo.get(ref)
        if not isinstance(profile, ModelProfile):
            raise StorageCorruptionError(
                f"ModelProfile entry {profile_id!r} decoded to {type(profile).__name__}"
            )
        return profile

    def list(self, *, cursor: str | None = None, limit: int = 100) -> Page[ModelProfile]:
        """Paginate registered ``ModelProfile`` assets."""
        storage = self._engine._require_storage()
        repo = Repository(storage, MODEL_CATALOG_TASK_ID)
        if repo.revision == 0:
            return Page(items=(), next_cursor=None, total_count=0)
        entries = tuple(repo.root.get("models", {}).items())
        page_entries, next_cursor, total = paginate_items(
            entries,
            task_id=MODEL_CATALOG_TASK_ID,
            revision=repo.revision,
            scope="engine.models.list",
            params={},
            cursor=cursor,
            limit=limit,
        )
        items = tuple(repo.get(ref) for _, ref in page_entries)
        return Page(items=items, next_cursor=next_cursor, total_count=total)

    def validate(self, profile_id: str) -> None:
        """Verify that a registered ``ModelProfile`` resolves cleanly through the gateway."""
        profile = self.get(profile_id)
        gateway = self._engine.gateway
        if gateway is None:
            raise ValueError("ModelGateway is required to validate ModelProfile")
        errors = gateway.validate_profile(profile)
        if errors:
            raise ValueError("; ".join(errors))


class TaskRegistry:
    """Tenant-transparent registry returning lazy revision-pinned ``Task`` handles."""

    def __init__(self, engine: SprintEngine) -> None:
        self._engine = engine

    def create(
        self,
        task_id: str,
        task: ClassificationTask,
        *,
        model_profile: str | ModelProfile,
        definition: SpecDefinition | None = None,
        spec_id: str = "spec-seed",
        program_id: str = "prog-seed",
        commit_id: str | None = None,
    ) -> Task:
        """Create and persist a new Schema v2 task, returning a revision-pinned ``Task`` handle."""
        checked_id = _reject_reserved_task_id(task_id)
        if isinstance(model_profile, str):
            resolved_profile = self._engine.models.get(model_profile)
        elif isinstance(model_profile, ModelProfile):
            resolved_profile = model_profile
        else:
            raise TypeError(
                f"model_profile must be a profile_id str or ModelProfile, "
                f"got {type(model_profile).__name__}"
            )
        return self._engine._create_task_record(
            checked_id,
            task,
            model_profile=resolved_profile,
            definition=definition,
            spec_id=spec_id,
            program_id=program_id,
            commit_id=commit_id,
        )

    def get(self, task_id: str, *, revision: int | None = None) -> Task:
        """Open a lazy revision-pinned ``Task`` handle with zero object pre-reads."""
        checked_id = _reject_reserved_task_id(task_id)
        return self._engine._load_task_handle(checked_id, revision=revision)

    def list(self, *, cursor: str | None = None, limit: int = 100) -> Page[str]:
        """List tenant-visible task IDs when storage implements ``ListableTaskStorage``."""
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        storage = self._engine._require_storage()
        if not isinstance(storage, ListableTaskStorage):
            raise NotImplementedError(
                f"Storage adapter {type(storage).__name__} does not implement ListableTaskStorage"
            )
        collected: list[str] = []
        cur = cursor
        next_cursor: str | None = None
        while len(collected) < limit:
            remaining = limit - len(collected)
            batch, batch_next = storage.list_tasks(cursor=cur, limit=remaining)
            for tid in batch:
                if tid != MODEL_CATALOG_TASK_ID:
                    collected.append(tid)
            next_cursor = batch_next
            if batch_next is None:
                break
            cur = batch_next
            # Guard against infinite loops if a faulty adapter repeats the cursor.
            if not batch:
                break
        return Page(items=tuple(collected), next_cursor=next_cursor, total_count=None)


class SprintEngine(ManagedTasks):
    """Unified v0.2 entrypoint managing declarative models, tasks, and two-stage plans."""

    def __init__(
        self,
        *,
        storage: TaskStorage | None = None,
        gateway: GatewayConfig | ModelGateway | None = None,
        runtime: RuntimeConfig | None = None,
        observer: ObserverConfig | None = None,
        factories: Any = None,
    ) -> None:
        self.storage = storage
        self.runtime = runtime or RuntimeConfig()
        if observer is not None and not isinstance(observer, ObserverConfig):
            raise TypeError(f"observer must be ObserverConfig or None, got {type(observer).__name__}")
        self.observer = observer or ObserverConfig()
        if gateway is None:
            self.gateway: ModelGateway | None = None
        elif isinstance(gateway, ModelGateway):
            self.gateway = gateway
        elif isinstance(gateway, GatewayConfig):
            self.gateway = ModelGateway(gateway, trace_sink=self.observer.trace_sink)
        else:
            raise TypeError(
                f"gateway must be GatewayConfig, ModelGateway, or None, "
                f"got {type(gateway).__name__}"
            )
        self.factories = factories
        self._models = ModelRegistry(self)
        self._tasks = TaskRegistry(self)

    @property
    def models(self) -> ModelRegistry:
        return self._models

    @property
    def tasks(self) -> TaskRegistry:
        return self._tasks

    def _context(
        self,
        control: Any = None,
        *,
        replay: bool = False,
        mode: str = "evaluate",
        task_profile: ModelProfile | None = None,
        reflection_profile: ModelProfile | None = None,
    ) -> ExecutionContext:
        return ExecutionContext(
            control=control,
            mode=cast(Literal["search", "run", "evaluate"], mode),
            runtime=self.runtime,
            event_handler=self.observer.event_handler,
            gateway=None if replay else self.gateway,
            task_profile=None if replay else task_profile,
            reflection_profile=(
                reflection_profile if (not replay and mode != "evaluate") else None
            ),
            trace_sink=None if replay else self.observer.trace_sink,
        )

    def _evaluate(
        self,
        targets: Any,
        evaluation: Any,
        dataset: Any,
        context: Any,
        *,
        program: Any = None,
        predictions: Any = None,
        candidate_ref: Any = None,
    ) -> Any:
        evaluator = DatasetEvaluator(
            targets,
            evaluation,
            runtime=self.runtime,
            gateway=context.gateway,
            model_profile=context.task_profile,
            trace_sink=context.trace_sink,
        )
        before = context.statistics()
        report = evaluator._evaluate(
            dataset,
            program=program,
            predictions=predictions,
            candidate_ref=candidate_ref,
            context=context,
        )
        after = report.runtime_statistics
        return replace(
            report,
            runtime_statistics=RuntimeStatistics(
                after.task_requests - before.task_requests,
                after.reflection_requests - before.reflection_requests,
                after.attempts[len(before.attempts) :],
            ),
        )

    def _execute(
        self,
        task: ClassificationTask,
        context: Any,
        *,
        mode: str,
        stop_condition: Any = None,
        sample_sets: Any = None,
        seal_search: Any = None,
        seal_report: Any = None,
        precomputed_seed_validation: Sequence[PredictionRecord] | None = None,
    ) -> Any:
        task = replace(task, dataset=deepcopy(task.dataset))
        validate_dataset(
            task.dataset,
            task.targets,
            require_test=mode == "run",
            program=task.program,
            contrast_library=task.contrast_library,
            objectives=task.evaluation.objectives,
        )
        if context.task_adapter is None:
            context.task_adapter = ClassificationJSONAdapter.for_program(task.program, task.targets)
        context.enter_phase("SEARCHING")
        found = replace(
            search(
                task,
                context,
                stop_condition=stop_condition,
                precomputed_seed_validation=precomputed_seed_validation,
            ),
            sample_sets=sample_sets,
        )
        context.check()
        if seal_search is not None:
            found = seal_search(found)
        context.seal_search(found)
        if mode == "search":
            return found

        context.enter_phase("EVALUATING")
        dataset = task.dataset.partition("test")
        reports = {}
        comparisons = {}
        for candidate in found.candidates:
            cid = candidate.candidate_id
            context.set_active_evaluation(
                cid,
                expected_samples=len(dataset.examples),
                program_count=len(found.candidates),
                expected_rows=len(dataset.examples) * len(found.candidates),
            )
            report = self._evaluate(
                task.targets,
                task.evaluation,
                dataset,
                context,
                program=candidate.program,
                candidate_ref=(found.run_id, cid),
            )
            context.check()
            if seal_report is not None:
                seal_report(report)
            context.record_completed_report(report)
            reports[cid] = report
            if cid != found.baseline_id:
                comparisons[cid] = compare_reports(
                    reports[found.baseline_id], report, dataset, targets=task.targets
                )
        return OptimizationResult(
            found, EvaluationResult(reports, comparisons), context.statistics()
        )

    def _validate_task_dataset(
        self,
        task_id: str,
        *,
        dataset_version: str | None = None,
        require_test: bool = False,
        revision: int | None = None,
    ) -> DataQualityReport:
        storage = self._require_storage()
        _require_nonblank("task_id", task_id)
        if dataset_version is not None:
            _require_nonblank("dataset_version", dataset_version)
        repo = Repository(storage, task_id, revision=revision)
        if repo.revision == 0:
            raise TaskNotFoundError(task_id, revision=revision)
        definition, dataset = self._snapshot(repo, dataset_version)
        spec_def = definition.spec_definition
        return inspect_dataset(
            dataset,
            definition.targets,
            require_test=require_test,
            input_specs=spec_def.spec.inputs if spec_def and spec_def.spec else None,
            contrast_library=definition.contrast_library,
            objectives=definition.evaluation.objectives,
            feature_version=definition.feature_version,
        )

    def _resolve_profile_in_repo(
        self,
        repo: Repository,
        profile_or_id: str | ModelProfile,
    ) -> ModelProfile:
        if isinstance(profile_or_id, ModelProfile):
            return profile_or_id
        if type(profile_or_id) is str:
            _require_nonblank("model_profile_id", profile_or_id)
            model_ref = repo.root.get("models", {}).get(profile_or_id)
            if model_ref is not None:
                obj = repo.get(model_ref)
                if not isinstance(obj, ModelProfile):
                    raise StorageCorruptionError(
                        f"ModelProfile entry {profile_or_id!r} decoded to {type(obj).__name__}"
                    )
                return obj
            return self.models.get(profile_or_id)
        raise TypeError(
            f"model_profile must be a profile_id str or ModelProfile, "
            f"got {type(profile_or_id).__name__}"
        )

    def _create_program_binding(
        self,
        task: Task,
        *,
        spec_id: str,
        model_profile_id: str,
        program_id: str | None = None,
        expected_revision: int,
        commit_id: str | None = None,
    ) -> Program:
        _require_nonblank("spec_id", spec_id)
        _require_nonblank("model_profile_id", model_profile_id)
        if program_id is not None:
            _require_nonblank("program_id", program_id)
        repo, locked_rev = self._open_repo_at(
            task.task_id,
            expected_revision=expected_revision,
            require_idle=True,
            commit_id=commit_id,
        )
        spec_ref = repo.root.get("specs", {}).get(spec_id)
        if spec_ref is None:
            raise ObjectNotFoundError(task.task_id, f"specs:{spec_id}")
        spec = repo.get(spec_ref)
        profile = self._resolve_profile_in_repo(repo, model_profile_id)
        pid = program_id or f"prog:{spec_id}:{profile.profile_id}"
        prog = bind_program(pid, spec, profile)
        prog_ref = repo.put(prog)
        programs_sec = repo.root.setdefault("programs", {})
        if pid in programs_sec:
            if programs_sec[pid] == prog_ref:
                return prog
            raise CommitConflictError(
                task.task_id,
                pid,
                f"Program {pid!r} already exists with different spec or model binding",
            )
        if profile.profile_id not in repo.root.get("models", {}):
            repo.root.setdefault("models", {})[profile.profile_id] = repo.put(profile)
        programs_sec[pid] = prog_ref
        effective_commit_id = (
            _require_nonblank("commit_id", commit_id)
            if commit_id is not None
            else f"bind-program:{pid}:{locked_rev}"
        )
        repo.commit(locked_rev, commit_id=effective_commit_id)
        return prog

    # ------------------------------------------------------------------
    # Two-stage read-only preflight plan builders
    # ------------------------------------------------------------------

    def _plan_evaluate(
        self,
        task: Task,
        *,
        program_id: str,
        split: str,
        dataset_version: str | None = None,
        family_id: str | None = None,
    ) -> EvaluationPlan:
        storage = self._require_storage()
        errors: list[str] = []
        warnings: list[str] = []
        repo = Repository(storage, task.task_id, revision=task.revision)
        if repo.revision == 0:
            raise TaskNotFoundError(task.task_id, revision=task.revision)
        task_def = self._load_definition(repo)
        effective_ds_ver = dataset_version or task_def.current_dataset_version
        spec_id: str | None = None
        model_profile_id: str | None = None
        model_profile_digest: str | None = None
        sample_count = 0

        if not isinstance(program_id, str) or not program_id.strip():
            errors.append("program_id must be a nonblank string")
        if not isinstance(split, str) or not split.strip():
            errors.append("split must be a nonblank string")
        if self.gateway is None:
            errors.append("ModelGateway is required for evaluate()")

        dataset: Dataset | None = None
        eval_ds = None
        if not errors or effective_ds_ver in repo.root.get("datasets", {}):
            ds_ref = repo.root.get("datasets", {}).get(effective_ds_ver)
            if ds_ref is None:
                errors.append(f"Dataset version {effective_ds_ver!r} not found")
            else:
                dataset = repo.get(ds_ref)
                if split in ("train", "validation", "test"):
                    try:
                        eval_ds = dataset.partition(split)
                        sample_count = len(eval_ds.examples)
                    except (ValueError, KeyError) as exc:
                        errors.append(str(exc))
                else:
                    errors.append(f"Unsupported dataset split: {split!r}")

        program_obj: dspy.Module | None = None
        spec = None
        model_profile: ModelProfile | None = None
        if isinstance(program_id, str) and program_id.strip():
            try:
                prog, spec, model_profile = self._load_program_bundle(repo, program_id)
                spec_id = prog.spec_id
                model_profile_id = model_profile.profile_id
                model_profile_digest = model_profile.model_fingerprint
                if self.gateway is not None:
                    errors.extend(self.gateway.validate_profile(model_profile))
                program_obj = self._restore_and_verify(spec, task_def)
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

        if dataset is not None and eval_ds is not None and spec is not None:
            if split == "test":
                try:
                    self._check_holdout(repo, task_def, dataset, spec.search_run_id)
                except Exception as exc:  # noqa: BLE001
                    errors.append(str(exc))
            try:
                input_specs = (
                    task_def.spec_definition.spec.inputs
                    if task_def.spec_definition is not None
                    and task_def.spec_definition.spec is not None
                    else None
                )
                validate_evaluation_dataset(
                    eval_ds,
                    task_def.targets,
                    program=program_obj,
                    input_specs=input_specs,
                    feature_version=task_def.feature_version,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

        dedup_errors = tuple(dict.fromkeys(errors))
        ok = not dedup_errors
        pinned_rev = task.revision

        def _exec(control: ExecutionControl | None) -> Any:
            return _evaluate_program(
                self,
                task.task_id,
                program_id=program_id,
                split=split,
                dataset_version=dataset_version,
                expected_revision=pinned_rev,
                family_id=family_id,
                control=control,
            )

        return EvaluationPlan(
            ok=ok,
            errors=dedup_errors,
            warnings=tuple(warnings),
            task_id=task.task_id,
            revision=pinned_rev,
            dataset_version=effective_ds_ver,
            program_id=program_id,
            split=split,
            spec_id=spec_id,
            model_profile_id=model_profile_id,
            model_profile_digest=model_profile_digest,
            sample_count=sample_count,
            estimated_task_calls=sample_count if ok else 0,
            _executor=_exec if ok else None,
        )

    def _plan_optimize(
        self,
        task: Task,
        *,
        program_id: str | None = None,
        mode: str = "search",
        optimizer: GEPAConfig | None = None,
        reflection_profile: str | ModelProfile | None = None,
        baseline_evaluation: str | None = "auto",
        sample_plan: SampleSetPlan | None = None,
        stop_condition: Any = None,
    ) -> OptimizationPlan:
        storage = self._require_storage()
        errors: list[str] = []
        warnings: list[str] = []
        repo = Repository(storage, task.task_id, revision=task.revision)
        if repo.revision == 0:
            raise TaskNotFoundError(task.task_id, revision=task.revision)
        task_def = self._load_definition(repo)
        effective_ds_ver = task_def.current_dataset_version
        effective_program_id = program_id or task_def.seed_program_id
        effective_optimizer = optimizer if optimizer is not None else task_def.optimizer
        normalized_mode: Literal["search", "run"] = "run" if mode == "run" else "search"

        if mode not in ("search", "run"):
            errors.append(f"mode must be 'search' or 'run', got {mode!r}")
        if optimizer is not None and not isinstance(optimizer, GEPAConfig):
            errors.append(f"optimizer must be GEPAConfig or None, got {type(optimizer).__name__}")
        if sample_plan is not None:
            if not isinstance(sample_plan, SampleSetPlan):
                errors.append(
                    f"sample_plan must be SampleSetPlan or None, got {type(sample_plan).__name__}"
                )
            elif sample_plan.split == "validation":
                errors.append(
                    "Search validation evidence is only available via explicit diagnose()"
                )
        if self.gateway is None:
            errors.append("ModelGateway is required for optimize()")

        ds_ref = repo.root.get("datasets", {}).get(effective_ds_ver)
        dataset: Dataset | None = repo.get(ds_ref) if ds_ref is not None else None
        if dataset is None:
            errors.append(f"Dataset version {effective_ds_ver!r} not found")

        spec_id: str | None = None
        model_profile_id: str | None = None
        model_profile_digest = ""
        refl_profile: ModelProfile | None = None
        baseline_module: dspy.Module | None = None
        model_profile: ModelProfile | None = None
        try:
            prog, spec, model_profile = self._load_program_bundle(repo, effective_program_id)
            spec_id = prog.spec_id
            model_profile_id = model_profile.profile_id
            model_profile_digest = model_profile.model_fingerprint
            if self.gateway is not None:
                errors.extend(self.gateway.validate_profile(model_profile))
            if reflection_profile is None:
                refl_profile = model_profile
            else:
                refl_profile = self._resolve_profile_in_repo(repo, reflection_profile)
                if self.gateway is not None and refl_profile.endpoint_id != model_profile.endpoint_id:
                    errors.extend(self.gateway.validate_profile(refl_profile))
            baseline_module = self._restore_and_verify(spec, task_def)
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))

        evaluation_policy = _decode_evaluation_policy(task_def.evaluation)
        if dataset is not None and baseline_module is not None:
            try:
                input_specs = (
                    task_def.spec_definition.spec.inputs
                    if task_def.spec_definition is not None
                    and task_def.spec_definition.spec is not None
                    else None
                )
                validate_dataset(
                    dataset,
                    task_def.targets,
                    require_test=(mode == "run"),
                    program=baseline_module,
                    input_specs=input_specs,
                    contrast_library=task_def.contrast_library,
                    objectives=evaluation_policy.objectives,
                    feature_version=task_def.feature_version,
                )
                _check_training_eligibility(dataset, task_def.targets)
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

        reuse_mode: Literal["auto", "explicit", "disabled"] = (
            "disabled"
            if baseline_evaluation is None
            else ("auto" if baseline_evaluation == "auto" else "explicit")
        )
        reuse_plan = BaselineReusePlan(
            mode=reuse_mode,
            reused=False,
            dataset_version=effective_ds_ver,
            program_id=effective_program_id,
            model_profile_digest=model_profile_digest,
            reason="disabled" if baseline_evaluation is None else "preflight_failed",
        )
        if dataset is not None and model_profile is not None:
            try:
                reuse = resolve_baseline_validation(
                    repo,
                    dataset=dataset,
                    targets=task_def.targets,
                    evaluation_policy=evaluation_policy,
                    program_id=effective_program_id,
                    model_profile_digest=model_profile.model_fingerprint,
                    baseline_evaluation=baseline_evaluation,
                )
                warnings.extend(reuse.warnings)
                reuse_plan = BaselineReusePlan(
                    mode=reuse.mode,
                    reused=reuse.reused,
                    dataset_version=reuse.dataset_version,
                    program_id=reuse.program_id,
                    model_profile_digest=reuse.model_profile_digest,
                    source_ref=reuse.source_ref,
                    source_kind=reuse.source_kind,
                    baseline_score=reuse.baseline_score,
                    records_digest=reuse.records_digest,
                    reason=reuse.reason,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

        if (
            dataset is not None
            and sample_plan is not None
            and isinstance(sample_plan, SampleSetPlan)
            and sample_plan.split != "validation"
        ):
            try:
                diag_ds = dataset.partition(sample_plan.split)
                evidence_sources = self._build_evidence_sources(
                    repo, sample_plan, dataset_version=effective_ds_ver
                )
                diagnose_dataset(
                    dataset=diag_ds,
                    targets=task_def.targets,
                    policy=sample_plan.policy,
                    sources=evidence_sources,
                    contrast_library=task_def.contrast_library,
                    reference=sample_plan.reference,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

        validation_size = len(dataset.validation) if dataset is not None else 0
        seed_val_calls = 0 if reuse_plan.reused else validation_size
        max_calls = (
            effective_optimizer.max_metric_calls
            if isinstance(effective_optimizer, GEPAConfig)
            else 0
        )
        min_required = 1 if reuse_plan.reused else validation_size + 1
        if isinstance(effective_optimizer, GEPAConfig) and max_calls < min_required:
            if reuse_plan.reused:
                errors.append("max_metric_calls must be >= 1 when baseline validation is reused")
            else:
                errors.append(
                    f"max_metric_calls ({max_calls}) must exceed validation size ({validation_size}) "
                    "when baseline validation is not reused"
                )
        test_size = (
            len(dataset.test)
            if (mode == "run" and dataset is not None and dataset.test is not None)
            else 0
        )
        budget = BudgetPlan(
            validation_size=validation_size,
            seed_val_calls=seed_val_calls,
            search_budget_calls=max_calls,
            max_metric_calls=max_calls,
            estimated_min_task_calls=seed_val_calls + test_size,
            estimated_max_task_calls=seed_val_calls + max_calls + (test_size * 2 if test_size else 0),
        )

        dedup_errors = tuple(dict.fromkeys(errors))
        ok = not dedup_errors
        pinned_rev = task.revision
        resolved_refl = refl_profile

        def _exec(control: ExecutionControl | None) -> Any:
            return _optimize(
                self,
                task.task_id,
                mode=normalized_mode,
                program_id=effective_program_id,
                expected_revision=pinned_rev,
                stop_condition=stop_condition,
                sample_plan=sample_plan,
                control=control,
                optimizer=optimizer,
                reflection_profile=resolved_refl,
                baseline_evaluation=baseline_evaluation,
            )

        return OptimizationPlan(
            ok=ok,
            errors=dedup_errors,
            warnings=tuple(warnings),
            task_id=task.task_id,
            revision=pinned_rev,
            dataset_version=effective_ds_ver,
            program_id=effective_program_id,
            mode=normalized_mode,
            baseline_reuse=reuse_plan,
            budget=budget,
            spec_id=spec_id,
            model_profile_id=model_profile_id,
            model_profile_digest=model_profile_digest or None,
            reflection_profile_id=refl_profile.profile_id if refl_profile is not None else None,
            estimated_task_calls=(seed_val_calls + max_calls) if ok else 0,
            _executor=_exec if ok else None,
        )

    def _plan_replay(
        self,
        task: Task,
        *,
        predictions: Iterable[PredictionInput],
        split: str,
        dataset_version: str | None = None,
        candidate_ref: tuple[str, str] | None = None,
        family_id: str | None = None,
        model_profile: str | ModelProfile | None = None,
    ) -> ReplayPlan:
        storage = self._require_storage()
        errors: list[str] = []
        repo = Repository(storage, task.task_id, revision=task.revision)
        if repo.revision == 0:
            raise TaskNotFoundError(task.task_id, revision=task.revision)
        task_def = self._load_definition(repo)
        effective_ds_ver = dataset_version or task_def.current_dataset_version
        pred_tuple = tuple(predictions)
        validated_cref: tuple[str, str] | None = None
        try:
            validated_cref = _validate_candidate_ref(candidate_ref)
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))

        resolved_profile: ModelProfile | None = None
        if model_profile is not None:
            try:
                resolved_profile = self._resolve_profile_in_repo(repo, model_profile)
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

        ds_ref = repo.root.get("datasets", {}).get(effective_ds_ver)
        if ds_ref is None:
            errors.append(f"Dataset version {effective_ds_ver!r} not found")
        else:
            dataset: Dataset = repo.get(ds_ref)
            if split not in ("train", "validation", "test"):
                errors.append(f"Unsupported dataset split: {split!r}")
            else:
                try:
                    eval_ds = dataset.partition(split)
                    if split == "test":
                        self._check_holdout(
                            repo,
                            task_def,
                            dataset,
                            validated_cref[0] if validated_cref else None,
                        )
                    validate_evaluation_dataset(
                        eval_ds,
                        task_def.targets,
                        feature_version=task_def.feature_version,
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(str(exc))

        dedup_errors = tuple(dict.fromkeys(errors))
        ok = not dedup_errors
        pinned_rev = task.revision

        def _exec(control: ExecutionControl | None) -> Any:
            return _replay_predictions(
                self,
                task.task_id,
                predictions=pred_tuple,
                split=split,
                dataset_version=dataset_version,
                candidate_ref=validated_cref,
                expected_revision=pinned_rev,
                family_id=family_id,
                model_profile=resolved_profile,
                control=control,
            )

        return ReplayPlan(
            ok=ok,
            errors=dedup_errors,
            warnings=(),
            task_id=task.task_id,
            revision=pinned_rev,
            dataset_version=effective_ds_ver,
            split=split,
            prediction_count=len(pred_tuple),
            candidate_ref=validated_cref,
            estimated_task_calls=0,
            _executor=_exec if ok else None,
        )

    def _plan_compare(
        self,
        task: Task,
        *,
        report_refs: Sequence[str | tuple[str, str]],
        baseline_ref: str | tuple[str, str] | None = None,
        comparison_ref: str | None = None,
        commit_id: str | None = None,
    ) -> ComparisonPlan:
        storage = self._require_storage()
        errors: list[str] = []
        refs_tuple = tuple(report_refs)
        repo = Repository(storage, task.task_id, revision=task.revision)
        if repo.revision == 0:
            raise TaskNotFoundError(task.task_id, revision=task.revision)
        task_def = self._load_definition(repo)
        effective_ds_ver = task_def.current_dataset_version
        split: str | None = None

        if not refs_tuple:
            errors.append("report_refs must be a non-empty sequence")
        elif baseline_ref is None and len(refs_tuple) < 2:
            errors.append(
                "compare_results requires at least two report_refs (baseline and candidate)"
            )
        else:
            try:
                base_entry = _extract_report_from_run(
                    repo, baseline_ref if baseline_ref is not None else refs_tuple[0]
                )
                split = base_entry[0].split
                if base_entry[0].dataset_version is not None:
                    effective_ds_ver = base_entry[0].dataset_version
                base_key = (base_entry[0].run_id, base_entry[0].candidate_id)
                base_digest = (
                    base_entry[2].model_profile_digest if base_entry[2] is not None else None
                )
                others = refs_tuple if baseline_ref is not None else refs_tuple[1:]
                seen_keys = {base_key}
                distinct = 0
                for ref in others:
                    entry = _extract_report_from_run(repo, ref)
                    key = (entry[0].run_id, entry[0].candidate_id)
                    if baseline_ref is not None and key == base_key:
                        continue
                    if key in seen_keys:
                        errors.append(f"Duplicate report reference: {key!r}")
                        continue
                    seen_keys.add(key)
                    cand_digest = (
                        entry[2].model_profile_digest if entry[2] is not None else None
                    )
                    if (
                        base_digest is not None
                        and cand_digest is not None
                        and cand_digest != base_digest
                    ):
                        errors.append(
                            f"Incompatible model_profile_digest between baseline "
                            f"({base_digest!r}) and candidate {key!r} ({cand_digest!r})"
                        )
                    distinct += 1
                if distinct == 0:
                    errors.append(
                        "compare_results requires at least one candidate report distinct from baseline"
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

        dedup_errors = tuple(dict.fromkeys(errors))
        ok = not dedup_errors
        pinned_rev = task.revision

        def _exec(control: ExecutionControl | None) -> Any:
            with offline_execution(control) as context:
                return _compare_results(
                    self,
                    task.task_id,
                    report_refs=refs_tuple,
                    baseline_ref=baseline_ref,
                    expected_revision=pinned_rev,
                    comparison_ref=comparison_ref,
                    commit_id=commit_id,
                    context=context,
                )

        return ComparisonPlan(
            ok=ok,
            errors=dedup_errors,
            warnings=(),
            task_id=task.task_id,
            revision=pinned_rev,
            dataset_version=effective_ds_ver,
            split=split,
            baseline_ref=baseline_ref,
            report_refs=refs_tuple,
            comparison_ref=comparison_ref,
            estimated_task_calls=0,
            _executor=_exec if ok else None,
        )

    def _plan_diagnose(
        self,
        task: Task,
        *,
        plan: SampleSetPlan,
        dataset_version: str | None = None,
        ref: str | None = None,
        commit_id: str | None = None,
    ) -> DiagnosticPlan:
        storage = self._require_storage()
        errors: list[str] = []
        repo = Repository(storage, task.task_id, revision=task.revision)
        if repo.revision == 0:
            raise TaskNotFoundError(task.task_id, revision=task.revision)
        task_def, dataset = None, None
        effective_ds_ver = dataset_version or ""
        split = ""
        source_refs: tuple[str, ...] = ()

        if not isinstance(plan, SampleSetPlan):
            errors.append(f"plan must be a SampleSetPlan, got {type(plan).__name__}")
        else:
            split = plan.split
            source_refs = tuple(plan.source_refs)
            try:
                task_def, dataset = self._snapshot(repo, dataset_version)
                effective_ds_ver = dataset_version or task_def.current_dataset_version
                eval_ds = dataset.partition(plan.split)
                if plan.split == "validation":
                    sources: Any = validation.search_evidence(
                        repo, plan.source_refs, effective_ds_ver
                    )
                else:
                    sources = self._build_evidence_sources(
                        repo, plan, dataset_version=effective_ds_ver
                    )
                diagnose_dataset(
                    dataset=eval_ds,
                    targets=task_def.targets,
                    policy=plan.policy,
                    sources=sources,
                    contrast_library=task_def.contrast_library,
                    reference=plan.reference,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

        dedup_errors = tuple(dict.fromkeys(errors))
        ok = not dedup_errors
        pinned_rev = task.revision

        def _exec(control: ExecutionControl | None) -> Any:
            with offline_execution(control) as context:
                return _diagnose(
                    self,
                    task.task_id,
                    plan=plan,
                    dataset_version=dataset_version,
                    expected_revision=pinned_rev,
                    ref=ref,
                    commit_id=commit_id,
                    context=context,
                )

        return DiagnosticPlan(
            ok=ok,
            errors=dedup_errors,
            warnings=(),
            task_id=task.task_id,
            revision=pinned_rev,
            dataset_version=effective_ds_ver,
            split=split,
            source_refs=source_refs,
            ref=ref,
            estimated_task_calls=0,
            _executor=_exec if ok else None,
        )

    def _plan_apply_reviews(
        self,
        task: Task,
        *,
        decisions: Sequence[ReviewDecision],
        sample_set_ref: str | None = None,
        new_version: str | None = None,
        commit_id: str | None = None,
    ) -> DatasetMutationPlan:
        storage = self._require_storage()
        errors: list[str] = []
        decision_tuple = tuple(decisions)
        repo = Repository(storage, task.task_id, revision=task.revision)
        if repo.revision == 0:
            raise TaskNotFoundError(task.task_id, revision=task.revision)
        task_def = self._load_definition(repo)
        current_ver = task_def.current_dataset_version
        candidate_version = new_version or _next_dataset_version(
            current_ver, repo.root["datasets"].keys()
        )
        try:
            ds_ref = repo.root["datasets"].get(current_ver)
            if ds_ref is None:
                raise ObjectNotFoundError(task.task_id, f"datasets:{current_ver}")
            current_dataset: Dataset = repo.get(ds_ref)
            sample_set: SampleSetResult | None = None
            if sample_set_ref is not None:
                ss_ref = repo.root["samples"].get(sample_set_ref)
                if ss_ref is None:
                    raise ObjectNotFoundError(task.task_id, f"samples:{sample_set_ref}")
                sample_set = repo.get(ss_ref)
                if not isinstance(sample_set, SampleSetResult):
                    raise StorageCorruptionError(
                        f"Sample set {sample_set_ref!r} decoded to {type(sample_set).__name__}"
                    )
                if sample_set.split == "validation":
                    raise ValueError("Search validation samples cannot be used for train reviews")
                if sample_set.snapshot_ref != current_ver:
                    raise ValueError(
                        f"Sample set {sample_set_ref!r} belongs to snapshot "
                        f"{sample_set.snapshot_ref!r}, not current dataset version {current_ver!r}"
                    )
            if candidate_version in repo.root["datasets"] and candidate_version != current_ver:
                raise CommitConflictError(
                    task.task_id,
                    candidate_version,
                    f"Dataset version {candidate_version!r} already exists in task {task.task_id!r}",
                )
            prepare_next_snapshot(
                current_dataset,
                task_def.targets,
                sample_set,
                decision_tuple,
                version=candidate_version,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))

        dedup_errors = tuple(dict.fromkeys(errors))
        ok = not dedup_errors
        pinned_rev = task.revision

        def _exec(control: ExecutionControl | None) -> Task:
            with offline_execution(control) as context:
                return _apply_reviews(
                    self,
                    task.task_id,
                    sample_set_ref=sample_set_ref,
                    decisions=decision_tuple,
                    expected_revision=pinned_rev,
                    new_version=new_version,
                    commit_id=commit_id,
                    context=context,
                )

        return DatasetMutationPlan(
            ok=ok,
            errors=dedup_errors,
            warnings=(),
            task_id=task.task_id,
            revision=pinned_rev,
            dataset_version=current_ver,
            new_version=candidate_version,
            operation="apply_reviews",
            affected_count=len(decision_tuple),
            _executor=_exec if ok else None,
        )

    def _plan_add_samples(
        self,
        task: Task,
        *,
        examples: Sequence[dspy.Example],
        split: str = "train",
        new_version: str | None = None,
        label_versions: Mapping[str, str] | None = None,
        commit_id: str | None = None,
    ) -> DatasetMutationPlan:
        storage = self._require_storage()
        errors: list[str] = []
        examples_tuple = tuple(examples)
        repo = Repository(storage, task.task_id, revision=task.revision)
        if repo.revision == 0:
            raise TaskNotFoundError(task.task_id, revision=task.revision)
        task_def = self._load_definition(repo)
        current_ver = task_def.current_dataset_version
        candidate_version = new_version or _next_dataset_version(
            current_ver, repo.root["datasets"].keys()
        )
        if split not in ("train", "validation"):
            errors.append(
                f"add_samples only accepts development splits ('train', 'validation'), got {split!r}"
            )
        if not examples_tuple or not all(isinstance(ex, dspy.Example) for ex in examples_tuple):
            errors.append("examples must be a non-empty sequence of dspy.Example")
        if candidate_version in repo.root["datasets"]:
            errors.append(
                f"Dataset version {candidate_version!r} already exists in task {task.task_id!r}"
            )
        if (
            label_versions is not None
            and task_def.label_versions
            and dict(label_versions) != dict(task_def.label_versions)
        ):
            errors.append(
                f"label_versions {dict(label_versions)!r} does not match task definition "
                f"label_versions {dict(task_def.label_versions)!r}"
            )

        dedup_errors = tuple(dict.fromkeys(errors))
        ok = not dedup_errors
        pinned_rev = task.revision

        def _exec(control: ExecutionControl | None) -> Task:
            with offline_execution(control) as context:
                return _add_samples(
                    self,
                    task.task_id,
                    examples=examples_tuple,
                    split=split,
                    expected_revision=pinned_rev,
                    new_version=new_version,
                    label_versions=label_versions,
                    commit_id=commit_id,
                    context=context,
                )

        return DatasetMutationPlan(
            ok=ok,
            errors=dedup_errors,
            warnings=(),
            task_id=task.task_id,
            revision=pinned_rev,
            dataset_version=current_ver,
            new_version=candidate_version,
            operation="add_samples",
            affected_count=len(examples_tuple),
            _executor=_exec if ok else None,
        )
