"""Comprehensive tests for ManagedTasks persisted workflows, CAS/idempotency, and diagnostics."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import threading
import uuid
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import dspy
import pytest

from sprint.engine import (
    EndpointConfig,
    GatewayConfig,
    ModelProfile,
    SprintEngine,
)
from sprint.engine._contracts import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    EvaluationDataset,
    EvaluationPolicy,
    GEPAConfig,
    RuntimeConfig,
)
from sprint.engine._evaluation import DatasetEvaluator
from sprint.engine._integrations.callbacks import SearchStatistics
from sprint.engine._managed import (
    DEFAULT_EVIDENCE_FAMILY_ID,
    ComparisonSummary,
    ManagedTasks,
    PartialRunState,
    TaskDefinition,
)
from sprint.engine._persistence import Repository
from sprint.engine.assets import (
    AssetCompatibilityError,
    ProgramFactoryRegistry,
    SpecDefinition,
)
from sprint.engine.data import ContrastGroup, ContrastLibrary, DatasetValidationError
from sprint.engine.diagnostics import DiagnosticPolicy
from sprint.engine.feedback import (
    ClassificationFeedback,
    CompositeFeedback,
    ContrastFeedback,
    LabelPairRetriever,
)
from sprint.engine.metrics import (
    BusinessUtility,
    EvaluationReport,
    Precision,
    Recall,
    compare_reports,
)
from sprint.engine.program import (
    ClassificationProgramBuilder,
    ClassificationProgramSpec,
    InputSpec,
)
from sprint.engine.results import (
    EvaluationResult,
    OptimizationResult,
    PredictionInput,
    PredictionStatus,
    RuntimeStatistics,
    SearchCandidate,
    SearchIterationRecord,
    SearchResult,
)
from sprint.engine.sample_sets import ReviewDecision, ReviewOutcome, SampleSetPlan
from sprint.engine.scoring import MatrixScorer
from sprint.engine.storage import (
    AccessDeniedError,
    CommitConflictError,
    CommitUnconfirmed,
    MemoryTaskStorage,
    ObjectNotFoundError,
    RevisionConflictError,
    SerializationError,
    TaskNotFoundError,
    TaskStorage,
)


def _load_sqlite_storage_cls() -> type:
    example_path = Path(__file__).resolve().parents[2] / "examples" / "sqlite_storage.py"
    spec = importlib.util.spec_from_file_location("sqlite_storage_managed_test", example_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SQLiteStorage


SQLiteStorage = _load_sqlite_storage_cls()


class ExecutionCancelled(Exception):
    code = "CANCELLED"

    def __init__(self, run_id: str, phase: str = "RUNNING", partial: Any = None) -> None:
        self.run_id = run_id
        self.phase = phase
        self.partial = partial
        super().__init__(f"Run {run_id!r} cancelled in phase {phase}")


class ExecutionFailed(Exception):
    def __init__(
        self,
        run_id: str,
        cause: Exception,
        *,
        code: str = "EXECUTION",
        phase: str = "RUNNING",
        partial: Any = None,
    ) -> None:
        self.run_id = run_id
        self.code = code
        self.phase = phase
        self.partial = partial
        super().__init__(f"Run {run_id!r} failed ({code}): {cause}")


class FakeControl:
    def __init__(self, *, run_id: str | None = None, cancelled: bool = False) -> None:
        self.run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
        self.cancelled = cancelled

    def request_cancel(self) -> bool:
        if self.cancelled:
            return False
        self.cancelled = True
        return True


class FakeContext:
    """Test double matching the _context(control=None, *, replay=False, mode='evaluate') protocol."""

    def __init__(
        self,
        *,
        control: FakeControl | None = None,
        replay: bool = False,
        predict_fn: Callable[[dspy.Module, dspy.Example], dspy.Prediction] | None = None,
    ) -> None:
        self.control = control or FakeControl()
        self.run_id = self.control.run_id
        self.replay = replay
        self._predict_fn = predict_fn
        self.task_requests = 0
        self.reflection_requests = 0
        self.finished = False
        self.failed_with: list[Exception] = []
        self.prepare_success_calls: list[bool] = []
        self._success_prepared = False

    def check(self) -> None:
        if not self._success_prepared and self.control.cancelled:
            raise ExecutionCancelled(self.run_id)

    def prepare_success(self, *, committed: bool = False) -> None:
        self.prepare_success_calls.append(committed)
        if not committed and self.control.cancelled:
            raise ExecutionCancelled(self.run_id)
        self._success_prepared = True

    def predict(self, program: dspy.Module, example: dspy.Example) -> dspy.Prediction:
        self.check()
        self.task_requests += 1
        if self._predict_fn is not None:
            return self._predict_fn(program, example)
        return dspy.Prediction(label="A")

    def statistics(self) -> RuntimeStatistics:
        return RuntimeStatistics(
            task_requests=self.task_requests,
            reflection_requests=self.reflection_requests,
        )

    def finish(self) -> None:
        assert not self.finished, "finish() must only be called once"
        assert not self.failed_with, "finish() must not be called after fail()"
        if not self._success_prepared and self.control.cancelled:
            raise ExecutionCancelled(self.run_id)
        self.finished = True

    def fail(self, exc: Exception) -> Exception:
        self.failed_with.append(exc)
        if isinstance(exc, (ExecutionCancelled, ExecutionFailed)):
            return exc
        return ExecutionFailed(self.run_id, exc)


class _StubGateway:
    """Minimal gateway test double for ManagedTasks workflow harness tests."""

    def validate_profile(self, profile: ModelProfile) -> tuple[str, ...]:
        return ()


class HarnessEngine(ManagedTasks):
    """Minimal ManagedTasks test harness exercising persisted workflows and CAS invariants."""

    def __init__(
        self,
        *,
        storage: TaskStorage | None = None,
        factories: ProgramFactoryRegistry | Mapping[str, Callable[..., dspy.Module]] | None = None,
        task_lm: Any = None,
        reflection_lm: Any = None,
        gateway: Any = None,
        runtime: RuntimeConfig | None = None,
        execute_hook: Callable[..., Any] | None = None,
        predict_fn: Callable[[dspy.Module, dspy.Example], dspy.Prediction] | None = None,
    ) -> None:
        self.storage = storage
        self.factories = factories
        self.gateway = (
            gateway
            if gateway is not None
            else (_StubGateway() if (task_lm is not None or reflection_lm is not None) else None)
        )
        self.runtime = runtime or RuntimeConfig(num_threads=1)
        self._execute_hook = execute_hook
        self._predict_fn = predict_fn
        self.contexts: list[FakeContext] = []
        self.execute_calls = 0
        self.evaluate_calls = 0

    def _context(
        self,
        control: Any = None,
        *,
        replay: bool = False,
        mode: str = "evaluate",
        task_profile: ModelProfile | None = None,
        reflection_profile: ModelProfile | None = None,
    ) -> FakeContext:
        ctx = FakeContext(control=control, replay=replay, predict_fn=self._predict_fn)
        self.contexts.append(ctx)
        return ctx

    def create_task(
        self,
        task_id: str,
        task: ClassificationTask,
        *,
        definition: SpecDefinition | None = None,
        profile: str | ModelProfile | None = None,
        commit_id: str | None = None,
    ) -> Any:
        if isinstance(profile, ModelProfile):
            mp = profile
        else:
            pid = profile or "default-profile"
            mp = ModelProfile(profile_id=pid, endpoint_id="ep-stub", model="stub-model")
        return self._create_task_record(
            task_id, task, model_profile=mp, definition=definition, commit_id=commit_id
        )

    def load_task(self, task_id: str, *, revision: int | None = None) -> Any:
        return self._load_task_handle(task_id, revision=revision)

    def optimize(
        self,
        task_id: str,
        *,
        mode: str = "search",
        baseline_program_id: str | None = None,
        expected_revision: int | None = None,
        stop_condition: Any = None,
        sample_plan: SampleSetPlan | None = None,
        control: Any = None,
        optimizer: GEPAConfig | None = None,
        baseline_evaluation: str | None = "auto",
    ) -> Any:
        from sprint.engine.workflows.optimization import optimize as _wf_opt

        return _wf_opt(
            self,
            task_id,
            mode=mode,  # type: ignore[arg-type]
            program_id=baseline_program_id,
            expected_revision=expected_revision,
            stop_condition=stop_condition,
            sample_plan=sample_plan,
            control=control,
            optimizer=optimizer,
            baseline_evaluation=baseline_evaluation,
        )

    def evaluate_program(
        self,
        task_id: str,
        *,
        program_id: str,
        split: str,
        dataset_version: str | None = None,
        expected_revision: int | None = None,
        family_id: str | None = None,
        control: Any = None,
    ) -> EvaluationReport:
        from sprint.engine.workflows.evaluation import evaluate_program as _wf_eval

        return _wf_eval(
            self,
            task_id,
            program_id=program_id,
            split=split,
            dataset_version=dataset_version,
            expected_revision=expected_revision,
            family_id=family_id,
            control=control,
        )

    def replay_predictions(
        self,
        task_id: str,
        *,
        predictions: Iterable[PredictionInput],
        split: str,
        dataset_version: str | None = None,
        candidate_ref: tuple[str, str] | None = None,
        expected_revision: int | None = None,
        family_id: str | None = None,
        control: Any = None,
    ) -> EvaluationReport:
        from sprint.engine.workflows.evaluation import replay_predictions as _wf_replay

        return _wf_replay(
            self,
            task_id,
            predictions=predictions,
            split=split,
            dataset_version=dataset_version,
            candidate_ref=candidate_ref,
            expected_revision=expected_revision,
            family_id=family_id,
            control=control,
        )

    def compare_results(
        self,
        task_id: str,
        *,
        report_refs: list[Any] | tuple[Any, ...],
        baseline_ref: Any = None,
        expected_revision: int | None = None,
        comparison_ref: str | None = None,
        commit_id: str | None = None,
    ) -> ComparisonSummary:
        from sprint.engine.workflows.evaluation import compare_results as _wf_cmp

        return _wf_cmp(
            self,
            task_id,
            report_refs=report_refs,
            baseline_ref=baseline_ref,
            expected_revision=expected_revision,
            comparison_ref=comparison_ref,
            commit_id=commit_id,
        )

    def diagnose(
        self,
        task_id: str,
        *,
        plan: SampleSetPlan,
        dataset_version: str | None = None,
        expected_revision: int | None = None,
        ref: str | None = None,
        commit_id: str | None = None,
    ) -> Any:
        from sprint.engine.workflows.samples import diagnose as _wf_diag

        return _wf_diag(
            self,
            task_id,
            plan=plan,
            dataset_version=dataset_version,
            expected_revision=expected_revision,
            ref=ref,
            commit_id=commit_id,
        )

    def apply_reviews(
        self,
        task_id: str,
        *,
        sample_set_ref: str | None = None,
        decisions: list[ReviewDecision] | tuple[ReviewDecision, ...],
        expected_revision: int | None = None,
        new_version: str | None = None,
        commit_id: str | None = None,
    ) -> Any:
        from sprint.engine.workflows.samples import apply_reviews as _wf_apply

        return _wf_apply(
            self,
            task_id,
            sample_set_ref=sample_set_ref,
            decisions=decisions,
            expected_revision=expected_revision,
            new_version=new_version,
            commit_id=commit_id,
        )

    def add_samples(
        self,
        task_id: str,
        *,
        examples: list[dspy.Example] | tuple[dspy.Example, ...],
        split: str = "train",
        expected_revision: int | None = None,
        new_version: str | None = None,
        label_versions: Mapping[str, str] | None = None,
        commit_id: str | None = None,
    ) -> Any:
        from sprint.engine.workflows.samples import add_samples as _wf_add

        return _wf_add(
            self,
            task_id,
            examples=examples,
            split=split,
            expected_revision=expected_revision,
            new_version=new_version,
            label_versions=label_versions,
            commit_id=commit_id,
        )

    def _evaluate(
        self,
        targets: tuple[ClassificationTarget, ...],
        evaluation: EvaluationPolicy,
        dataset: EvaluationDataset,
        context: FakeContext,
        *,
        program: dspy.Module | None = None,
        predictions: Iterable[PredictionInput] | None = None,
        candidate_ref: tuple[str, str] | None = None,
    ) -> EvaluationReport:
        self.evaluate_calls += 1
        evaluator = DatasetEvaluator(
            targets=targets,
            evaluation=evaluation,
            runtime=self.runtime,
        )
        return evaluator._evaluate(
            dataset,
            program=program,
            predictions=predictions,
            candidate_ref=candidate_ref,
            context=context,
        )

    def _execute(
        self,
        task: ClassificationTask,
        context: FakeContext,
        *,
        mode: str,
        stop_condition: Any = None,
        sample_sets: Any = None,
        seal_search: Callable[[SearchResult], SearchResult] | None = None,
        seal_report: Callable[[EvaluationReport], None] | None = None,
        precomputed_seed_validation: Any = None,
    ) -> SearchResult | OptimizationResult:
        self.execute_calls += 1
        if self._execute_hook is not None:
            return self._execute_hook(
                self,
                task,
                context,
                mode=mode,
                stop_condition=stop_condition,
                sample_sets=sample_sets,
                seal_search=seal_search,
                seal_report=seal_report,
            )

        context.check()
        context.task_requests += 2
        context.reflection_requests += 1

        prog_0 = task.program.deepcopy()
        prog_1 = task.program.deepcopy()
        for _, pred in prog_1.named_predictors():
            pred.signature = pred.signature.with_instructions(
                "Improved instruction: inspect review text before synopsis."
            )

        val_ids = [ex["sample_id"] for ex in task.dataset.validation]
        cand_0 = SearchCandidate(
            candidate_id="0",
            program=prog_0,
            parent_ids=(),
            validation_score=0.5,
            objective_scores={},
            validation_sample_scores={sid: 0.5 for sid in val_ids},
            discovery_metric_calls=1,
        )
        cand_1 = SearchCandidate(
            candidate_id="1",
            program=prog_1,
            parent_ids=("0",),
            validation_score=1.0,
            objective_scores={},
            validation_sample_scores={sid: 1.0 for sid in val_ids},
            discovery_metric_calls=2,
        )
        stats = SearchStatistics(
            budget_limit=task.optimizer.max_metric_calls,
            metric_calls=2,
            num_full_val_evals=2,
            stop_reason="BUDGET",
            iterations=1,
            candidates=2,
            skipped_iterations=0,
            accepted_proposals=1,
            rejected_proposals=0,
            merge_attempts=0,
            merge_accepted=0,
            merge_rejected=0,
            failed_iterations=0,
            unknown_iterations=0,
        )
        search_res = SearchResult(
            run_id=context.run_id,
            candidates=(cand_0, cand_1),
            baseline_id="0",
            optimizer_best_id="1",
            seed=task.optimizer.seed,
            iterations=(
                SearchIterationRecord(
                    iteration=1,
                    branch="REFLECTION",
                    parent_ids=("0",),
                    minibatches=((task.dataset.train[0]["sample_id"],),),
                    outcome="ACCEPTED",
                    candidate_id="1",
                ),
            ),
            statistics=stats,
            runtime_statistics=context.statistics(),
            sample_sets=sample_sets,
        )
        if seal_search is not None:
            search_res = seal_search(search_res)
            assert all(c.program is not None and c.program_id is not None for c in search_res.candidates)

        if mode == "search":
            return search_res

        context.check()
        test_ds = task.dataset.partition("test")
        reports: dict[str, EvaluationReport] = {}
        for cand in search_res.candidates:
            context.check()
            rep = self._evaluate(
                task.targets,
                task.evaluation,
                test_ds,
                context,
                program=cand.program,
                candidate_ref=(context.run_id, cand.candidate_id),
            )
            if seal_report is not None:
                seal_report(rep)
            reports[cand.candidate_id] = rep

        comparisons = {
            cand.candidate_id: compare_reports(
                reports["0"], reports[cand.candidate_id], test_ds, targets=task.targets
            )
            for cand in search_res.candidates
            if cand.candidate_id != "0"
        }
        return OptimizationResult(
            search=search_res,
            evaluation=EvaluationResult(reports=reports, comparisons=comparisons),
            runtime_statistics=context.statistics(),
        )


class _FaultyStorage:
    """Storage proxy injecting lost commit confirmations, transient timeouts, or hooks."""

    def __init__(
        self,
        inner: TaskStorage,
        *,
        drop_commit_ids: set[str] | None = None,
        drop_commit_prefixes: set[str] | None = None,
        fail_before_commit_ids: set[str] | None = None,
        fail_find_commit: bool = False,
        on_commit_root: Callable[[str, int, str, bytes], None] | None = None,
        on_put_object: Callable[[str, str, bytes], None] | None = None,
    ) -> None:
        self.inner = inner
        self.drop_commit_ids = set(drop_commit_ids or ())
        self.drop_commit_prefixes = set(drop_commit_prefixes or ())
        self.fail_before_commit_ids = set(fail_before_commit_ids or ())
        self.fail_find_commit = fail_find_commit
        self.on_commit_root = on_commit_root
        self.on_put_object = on_put_object
        self.commit_attempts: list[str] = []

    def read_root(self, task_id: str, *, revision: int | None = None) -> tuple[int, bytes] | None:
        return self.inner.read_root(task_id, revision=revision)

    def put_object(self, task_id: str, key: str, data: bytes) -> None:
        if self.on_put_object is not None:
            self.on_put_object(task_id, key, data)
        self.inner.put_object(task_id, key, data)

    def read_object(self, task_id: str, key: str) -> bytes:
        return self.inner.read_object(task_id, key)

    def commit_root(
        self,
        task_id: str,
        *,
        expected_revision: int,
        commit_id: str,
        data: bytes,
    ) -> int:
        self.commit_attempts.append(commit_id)
        if self.on_commit_root is not None:
            self.on_commit_root(task_id, expected_revision, commit_id, data)
        if commit_id in self.fail_before_commit_ids:
            self.fail_before_commit_ids.remove(commit_id)
            raise TimeoutError(f"timeout before commit {commit_id!r}")
        rev = self.inner.commit_root(
            task_id,
            expected_revision=expected_revision,
            commit_id=commit_id,
            data=data,
        )
        matched_prefix = next(
            (p for p in self.drop_commit_prefixes if commit_id.startswith(p)), None
        )
        if matched_prefix is not None:
            self.drop_commit_prefixes.remove(matched_prefix)
            raise ConnectionError(f"ack lost after commit {commit_id!r}")
        if commit_id in self.drop_commit_ids:
            self.drop_commit_ids.remove(commit_id)
            raise ConnectionError(f"ack lost after commit {commit_id!r}")
        return rev

    def find_commit(self, task_id: str, commit_id: str) -> int | None:
        if self.fail_find_commit:
            raise ConnectionError("storage unreachable during find_commit")
        return self.inner.find_commit(task_id, commit_id)


def _row(
    sample_id: str,
    review: str,
    label: str,
    *,
    synopsis: str = "",
    book_id: str | None = None,
    trust: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dspy.Example:
    meta = dict(metadata or {})
    if trust is not None:
        meta["trust_by_target"] = {"completeness": trust}
    fields: dict[str, Any] = {
        "sample_id": sample_id,
        "review": review,
        "synopsis": synopsis,
        "label": label,
        "entity_ids": {"book_id": book_id or f"b-{sample_id}"},
    }
    if meta:
        fields["metadata"] = meta
    return dspy.Example(**fields).with_inputs("review", "synopsis")


def _make_standard_task(
    *,
    include_test: bool = True,
    trust: str | None = "TRUSTED",
    with_rich_policy: bool = True,
) -> tuple[ClassificationTask, SpecDefinition]:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    spec = ClassificationProgramSpec(
        instructions="Classify review completeness.",
        inputs=(InputSpec("review", str), InputSpec("synopsis", str)),
        target=target,
        enable_rationale_output=True,
        rationale_instructions="Cite the decisive cue.",
    )
    definition = SpecDefinition(
        definition_id="review-single-v1",
        feature_version="feat-v1",
        label_versions={target.name: "meaning-v1"},
        targets=(target,),
        spec=spec,
    )
    program = ClassificationProgramBuilder.build(spec)
    train = [
        _row("tr-1", "Self-contained review one.", "A", trust=trust),
        _row("tr-2", "This book works with synopsis.", "B", synopsis="Book X", trust=trust),
        _row("tr-3", "Better than the earlier one.", "C", trust=trust),
    ]
    validation = [
        _row("va-1", "Standalone validation review.", "A", trust=trust),
        _row("va-2", "Ambiguous validation review.", "C", trust=trust),
    ]
    test = (
        [
            _row("te-1", "Test review A.", "A", trust=trust),
            _row("te-2", "Test review B.", "B", synopsis="Only Book Y", trust=trust),
            _row("te-3", "Test review C.", "C", trust=trust),
        ]
        if include_test
        else None
    )
    dataset = Dataset(
        train=train,
        validation=validation,
        test=test,
        version="v1",
        group_by=("book_id",),
    )
    library = ContrastLibrary(
        groups=(
            ContrastGroup(
                group_id="cg-1",
                target="completeness",
                examples=(train[0], train[1]),
                source="train",
                explanation="Book title present vs missing.",
                tags=("boundary",),
            ),
        ),
        version="v1",
    )
    if with_rich_policy:
        matrix = {
            "A": {"A": 1.0, "B": 0.4, "C": 0.0},
            "B": {"A": 0.2, "B": 1.0, "C": 0.3},
            "C": {"A": 0.0, "B": 0.2, "C": 1.0},
        }
        policy = EvaluationPolicy(
            scorers={target.name: MatrixScorer(matrix)},
            objectives=(Precision(target, "A"), Recall(target, "A"), BusinessUtility()),
            feedback=CompositeFeedback(
                [
                    ClassificationFeedback(),
                    ContrastFeedback(retriever=LabelPairRetriever(max_groups=2)),
                ]
            ),
        )
    else:
        policy = EvaluationPolicy()
    task = ClassificationTask(
        program=program,
        targets=(target,),
        dataset=dataset,
        evaluation=policy,
        optimizer=GEPAConfig(
            max_metric_calls=10,
            reflection_minibatch_size=1,
            candidate_selection_strategy="pareto",
            frontier_type="objective" if with_rich_policy else "instance",
            seed=42,
        ),
        contrast_library=library if with_rich_policy else None,
    )
    return task, definition


class _TwoStepModule(dspy.Module):
    def __init__(self, prefix: str = "step") -> None:
        super().__init__()
        self.prefix = prefix
        self.first = dspy.Predict("review -> is_complete: bool")
        self.second = dspy.Predict("review, synopsis -> label")

    def forward(self, review: str, synopsis: str = "") -> dspy.Prediction:
        if self.first(review=review).is_complete:
            return dspy.Prediction(label="A")
        return self.second(review=review, synopsis=synopsis)


def _predict_by_instruction(program: dspy.Module, example: dspy.Example) -> dspy.Prediction:
    instr = next(iter(program.named_predictors()))[1].signature.instructions
    if "Improved instruction" in instr:
        return dspy.Prediction(label=example["label"])
    # Baseline misclassifies te-2 as A
    if example["sample_id"] == "te-2":
        return dspy.Prediction(label="A")
    return dspy.Prediction(label=example["label"])


# ---------------------------------------------------------------------------
# 1. Task creation, loading, custom factory, and validation
# ---------------------------------------------------------------------------


def test_create_load_task_and_feedback_roundtrip() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task()
    writer = HarnessEngine(storage=storage)

    created = writer.create_task(
        task_id="book-task",
        task=task,
        definition=definition,
        profile="prod-v1",
        commit_id="init-book",
    )
    assert created.revision == 1
    assert created.active_run_id is None

    # Idempotent retry with identical commit_id succeeds without duplicating or advancing revision.
    retried = writer.create_task(
        task_id="book-task",
        task=task,
        definition=definition,
        profile="prod-v1",
        commit_id="init-book",
    )
    assert retried.revision == 1

    # Duplicate create without same commit_id fails with RevisionConflictError.
    with pytest.raises(RevisionConflictError):
        writer.create_task(task_id="book-task", task=task, definition=definition, profile="prod-v1")

    # Conflicting create with same commit_id fails with CommitConflictError.
    with pytest.raises(CommitConflictError):
        writer.create_task(
            task_id="book-task",
            task=task,
            definition=definition,
            profile="prod-v2",
            commit_id="init-book",
        )

    # Read-only engine with NO LMs can load_task and inspect persisted TaskDefinition and assets.
    reader = HarnessEngine(storage=storage)
    view = reader.load_task("book-task")
    assert view.revision == 1
    assert isinstance(view.definition, TaskDefinition)
    assert view.definition.task_id == "book-task"
    assert view.definition.current_dataset_version == "v1"
    assert view.definition.seed_program_id == "prog-seed"
    assert view.definition.feature_version == "feat-v1"
    assert view.definition.label_versions == {"completeness": "meaning-v1"}
    assert view.models.get("prod-v1").profile_id == "prod-v1"
    assert view.definition.seed == 42
    assert view.programs.get("prog-seed").program_id == "prog-seed"
    assert view.specs.get("spec-seed").spec_id == "spec-seed"
    assert view.datasets.get("v1").version == "v1"

    # Unserializable closures/lambdas are rejected at create_task time.
    bad_task = dataclasses.replace(
        task,
        evaluation=EvaluationPolicy(feedback=lambda ctx: "closure"),
    )
    with pytest.raises(SerializationError):
        writer.create_task(task_id="bad-task", task=bad_task, definition=definition)
    with pytest.raises(TaskNotFoundError):
        reader.load_task("bad-task")


def test_custom_factory_create_and_restore_enforcement() -> None:
    storage = MemoryTaskStorage()
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    base_task, _ = _make_standard_task(with_rich_policy=False)
    custom_mod = _TwoStepModule(prefix="v1")
    custom_task = dataclasses.replace(base_task, program=custom_mod)
    factory_def = SpecDefinition(
        definition_id="two-step-v1",
        feature_version="feat-v1",
        label_versions={"completeness": "meaning-v1"},
        targets=(target,),
        factory_id="two_step_factory",
        factory_kwargs={"prefix": "v1"},
    )

    # Custom dspy.Module without definition is rejected.
    writer = HarnessEngine(storage=storage)
    with pytest.raises(AssetCompatibilityError):
        writer.create_task("custom-bad", custom_task, definition=None)

    created = writer.create_task("custom-ok", custom_task, definition=factory_def)
    assert created.revision == 1

    # Executing without the registered factory fails BEFORE any model call or reservation.
    engine_no_factory = HarnessEngine(
        storage=storage, task_lm=object(), reflection_lm=object(), factories={}
    )
    with pytest.raises(AssetCompatibilityError):
        engine_no_factory.optimize("custom-ok", mode="search")
    assert engine_no_factory.execute_calls == 0
    assert engine_no_factory.load_task("custom-ok").revision == 1

    # Registering the trusted factory restores and runs cleanly.
    registry = ProgramFactoryRegistry({"two_step_factory": _TwoStepModule})
    engine_ok = HarnessEngine(
        storage=storage, task_lm=object(), reflection_lm=object(), factories=registry
    )
    res = engine_ok.optimize("custom-ok", mode="search")
    assert isinstance(res, SearchResult)
    assert len(res.candidates) == 2
    assert all(isinstance(c.program, _TwoStepModule) for c in res.candidates)


# ---------------------------------------------------------------------------
# 2. optimize(search/run), sealing, stripped persistence, and baseline selection
# ---------------------------------------------------------------------------


def test_holdout_rejects_rows_used_in_earlier_search() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task()
    engine = HarnessEngine(storage=storage, task_lm=object(), reflection_lm=object())
    engine.create_task("holdout", task, definition=definition)
    search = engine.optimize("holdout")
    # Simulate an imported version where a formerly trained row is now in test.
    repo = Repository(storage, "holdout")
    moved = dataclasses.replace(
        task.dataset, train=task.dataset.train[1:], test=task.dataset.train[:1], version="v2"
    )
    repo.root["datasets"]["v2"] = repo.put(moved)
    repo.commit(repo.revision)
    with pytest.raises(DatasetValidationError):
        engine.evaluate_program(
            "holdout", program_id=search.baseline.program_id, split="test", dataset_version="v2"
        )
    with pytest.raises(DatasetValidationError):
        engine.replay_predictions(
            "holdout", split="test", dataset_version="v2", candidate_ref=(search.run_id, "0"),
            predictions=[PredictionInput("tr-1", dspy.Prediction(label="A"), PredictionStatus.VALID)],
        )
    assert engine.load_task("holdout").revision == repo.revision


def test_optimize_search_and_run_sealing_and_baseline_chaining() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task()
    engine = HarnessEngine(
        storage=storage,
        task_lm=object(),
        reflection_lm=object(),
        predict_fn=_predict_by_instruction,
    )
    created = engine.create_task("opt-task", task, definition=definition, profile="p1")

    # mode="search"
    search_res = engine.optimize("opt-task", mode="search", expected_revision=created.revision)
    assert isinstance(search_res, SearchResult)
    assert engine.contexts[-1].finished is True
    assert all(c.program is not None and c.program_id is not None for c in search_res.candidates)

    view = engine.load_task("opt-task")
    assert view.active_run_id is None
    run_rec = view.runs.get(search_res.run_id)
    assert run_rec.status == "SUCCEEDED"
    assert run_rec.mode == "search"
    assert run_rec.program_id == "prog-seed"

    # Stored SearchResult has stripped programs (program=None) and matching program_ids.
    stored_search = view.results.get(search_res.run_id).search
    assert stored_search is not None
    assert all(c.program is None and c.program_id is not None for c in stored_search.candidates)
    cand1_pid = search_res.candidates[1].program_id
    assert cand1_pid is not None
    prog1 = view.programs.get(cand1_pid)
    spec1 = view.specs.get(prog1.spec_id)
    assert spec1.search_run_id == search_res.run_id
    assert spec1.candidate_id == "1"

    # mode="run" starting from candidate 1 as baseline_program_id
    opt_res = engine.optimize(
        "opt-task",
        mode="run",
        baseline_program_id=cand1_pid,
        expected_revision=view.revision,
    )
    assert isinstance(opt_res, OptimizationResult)
    assert set(opt_res.evaluation.reports.keys()) == {"0", "1"}
    assert "1" in opt_res.evaluation.comparisons

    view2 = engine.load_task("opt-task")
    assert view2.active_run_id is None
    assert view2.runs.get(opt_res.search.run_id).program_id == cand1_pid
    res_view = view2.results.get(opt_res.search.run_id)
    assert res_view.mode == "run"
    # Stored reports stripped records to external storage; paginated records() reads them cleanly.
    recs_page = res_view.records(candidate_id="1", limit=2)
    assert len(recs_page.items) == 2
    assert recs_page.total_count == 3


def test_optimize_run_rejects_missing_test_split_before_reservation() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task(include_test=False)
    engine = HarnessEngine(storage=storage, task_lm=object(), reflection_lm=object())
    created = engine.create_task("no-test", task, definition=definition)

    with pytest.raises(DatasetValidationError):
        engine.optimize("no-test", mode="run", expected_revision=created.revision)
    assert engine.execute_calls == 0
    assert engine.load_task("no-test").revision == 1


# ---------------------------------------------------------------------------
# 3. Partial failure, cancellation, follow-up evaluate_program, and compare_results
# ---------------------------------------------------------------------------


def test_partial_run_failure_recovery_and_cross_run_compare_results() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task()

    def _fail_on_second_candidate(
        eng: HarnessEngine,
        rt_task: ClassificationTask,
        context: FakeContext,
        *,
        mode: str,
        stop_condition: Any,
        sample_sets: Any,
        seal_search: Any,
        seal_report: Any,
    ) -> OptimizationResult:
        prog_0 = rt_task.program.deepcopy()
        prog_1 = rt_task.program.deepcopy()
        for _, pred in prog_1.named_predictors():
            pred.signature = pred.signature.with_instructions(
                "Improved instruction: inspect review text before synopsis."
            )
        search_res = SearchResult(
            run_id=context.run_id,
            candidates=(
                SearchCandidate("0", prog_0, (), 0.5, {}, {"va-1": 1.0, "va-2": 0.0}, 1),
                SearchCandidate("1", prog_1, ("0",), 1.0, {}, {"va-1": 1.0, "va-2": 1.0}, 2),
            ),
            baseline_id="0",
            optimizer_best_id="1",
            seed=42,
            iterations=(),
            statistics=None,
            runtime_statistics=context.statistics(),
            sample_sets=sample_sets,
        )
        search_res = seal_search(search_res)
        test_ds = rt_task.dataset.partition("test")
        rep_0 = eng._evaluate(
            rt_task.targets,
            rt_task.evaluation,
            test_ds,
            context,
            program=search_res.candidates[0].program,
            candidate_ref=(context.run_id, "0"),
        )
        seal_report(rep_0)
        raise RuntimeError("gateway outage during candidate 1 evaluation")

    engine = HarnessEngine(
        storage=storage,
        task_lm=object(),
        reflection_lm=object(),
        execute_hook=_fail_on_second_candidate,
        predict_fn=_predict_by_instruction,
    )
    engine.create_task("recover-task", task, definition=definition, profile="p1")

    ctrl = FakeControl(run_id="run-partial")
    with pytest.raises(ExecutionFailed):
        engine.optimize("recover-task", mode="run", control=ctrl)

    assert engine.contexts[-1].finished is False
    assert len(engine.contexts[-1].failed_with) == 1

    view = engine.load_task("recover-task")
    assert view.active_run_id is None
    failed_rec = view.runs.get("run-partial")
    assert failed_rec.status == "FAILED"
    assert isinstance(failed_rec.partial, PartialRunState)
    assert failed_rec.partial.search is not None
    assert all(c.program is None for c in failed_rec.partial.search.candidates)
    assert len(failed_rec.partial.completed_reports) == 1
    assert failed_rec.partial.completed_reports[0].candidate_id == "0"
    # Failed run must never appear under results.get!
    with pytest.raises(ObjectNotFoundError):
        view.results.get("run-partial")

    # Follow-up: evaluate ONLY candidate 1 using its persisted program_id.
    cand1_pid = failed_rec.partial.search.candidates[1].program_id
    assert cand1_pid is not None
    eval_rep = engine.evaluate_program(
        "recover-task",
        program_id=cand1_pid,
        split="test",
        expected_revision=view.revision,
    )
    assert eval_rep.candidate_id == "1"
    assert eval_rep.search_run_id == "run-partial"
    assert eval_rep.exact_match_accuracy == 1.0

    # Cross-run compare_results aligns confirmed baseline report from failed run with new eval report!
    summary = engine.compare_results(
        "recover-task",
        report_refs=[("run-partial", "0"), (eval_rep.run_id, "1")],
    )
    assert isinstance(summary, ComparisonSummary)
    assert summary.baseline == ("run-partial", "0")
    comp = summary.comparisons[(eval_rep.run_id, "1")]
    assert comp.both_correct == 2
    assert comp.fixed == 1
    assert comp.regressed == 0
    assert comp.both_wrong == 0

    view2 = engine.load_task("recover-task")
    loaded_summary = view2.results.get_comparison(summary.ref)
    assert loaded_summary == summary
    # Failed run status remains FAILED (not rewritten into a fake SUCCEEDED run).
    assert view2.runs.get("run-partial").status == "FAILED"


def test_cancellation_after_seal_search_preserves_partial_and_skips_evaluation() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task()

    def _cancel_after_search(
        eng: HarnessEngine,
        rt_task: ClassificationTask,
        context: FakeContext,
        *,
        mode: str,
        stop_condition: Any,
        sample_sets: Any,
        seal_search: Any,
        seal_report: Any,
    ) -> OptimizationResult:
        search_res = SearchResult(
            run_id=context.run_id,
            candidates=(
                SearchCandidate("0", rt_task.program.deepcopy(), (), 0.5, {}, {"va-1": 1.0, "va-2": 0.0}, 1),
            ),
            baseline_id="0",
            optimizer_best_id="0",
            seed=42,
            iterations=(),
            statistics=None,
            runtime_statistics=context.statistics(),
            sample_sets=sample_sets,
        )
        seal_search(search_res)
        context.control.request_cancel()
        context.check()
        raise AssertionError("unreachable")

    engine = HarnessEngine(
        storage=storage,
        task_lm=object(),
        reflection_lm=object(),
        execute_hook=_cancel_after_search,
    )
    engine.create_task("cancel-task", task, definition=definition)

    ctrl = FakeControl(run_id="run-cancel")
    with pytest.raises(ExecutionCancelled):
        engine.optimize("cancel-task", mode="run", control=ctrl)

    view = engine.load_task("cancel-task")
    assert view.active_run_id is None
    rec = view.runs.get("run-cancel")
    assert rec.status == "CANCELLED"
    assert rec.error is None
    assert rec.partial.search is not None
    assert rec.partial.completed_reports == ()
    with pytest.raises(ObjectNotFoundError):
        view.results.get("run-cancel")


# ---------------------------------------------------------------------------
# 4. Run idempotency, CAS, and lost commit confirmation (NO second model calls)
# ---------------------------------------------------------------------------


def test_idempotent_retry_and_lost_confirmation_never_trigger_second_model_call() -> None:
    inner = MemoryTaskStorage()
    faulty = _FaultyStorage(
        inner,
        drop_commit_ids={"seal-search:run-idem", "finish:run-idem"},
        drop_commit_prefixes={"reserve:run-idem:"},
    )
    task, definition = _make_standard_task()
    engine = HarnessEngine(storage=faulty, task_lm=object(), reflection_lm=object())
    created = engine.create_task("idem-task", task, definition=definition)

    # All 3 commit acks are dropped, yet Repository recovers via find_commit with 1 execution!
    first = engine.optimize(
        "idem-task",
        mode="search",
        expected_revision=created.revision,
        control=FakeControl(run_id="run-idem"),
    )
    assert isinstance(first, SearchResult)
    assert engine.execute_calls == 1

    # Queue redelivery with the SAME run_id & params returns hydrated result with ZERO extra calls.
    second = engine.optimize(
        "idem-task",
        mode="search",
        expected_revision=created.revision,
        control=FakeControl(run_id="run-idem"),
    )
    assert isinstance(second, SearchResult)
    assert second.run_id == first.run_id
    assert all(c.program is not None for c in second.candidates)
    assert engine.execute_calls == 1

    # Retry with same run_id but DIFFERENT mode -> CommitConflictError, ZERO extra calls.
    with pytest.raises(CommitConflictError):
        engine.optimize(
            "idem-task",
            mode="run",
            expected_revision=created.revision,
            control=FakeControl(run_id="run-idem"),
        )
    assert engine.execute_calls == 1


def test_commit_unconfirmed_on_finish_propagates_and_recovers_without_rerun() -> None:
    inner = MemoryTaskStorage()
    faulty = _FaultyStorage(
        inner,
        drop_commit_ids={"finish:run-lost"},
        fail_find_commit=True,
    )
    task, definition = _make_standard_task()
    engine = HarnessEngine(storage=faulty, task_lm=object(), reflection_lm=object())
    engine.create_task("lost-task", task, definition=definition)

    # Backend actually committed finish:run-lost, ack was dropped, and find_commit failed!
    with pytest.raises(CommitUnconfirmed) as exc_info:
        engine.optimize("lost-task", mode="search", control=FakeControl(run_id="run-lost"))
    assert exc_info.value.commit_id == "finish:run-lost"
    assert exc_info.value.run_id == "run-lost"
    assert engine.execute_calls == 1

    # Storage recovers: resolve_commit confirms it landed, and retry returns SUCCEEDED with 0 new calls!
    faulty.fail_find_commit = False
    rev = engine.resolve_commit("lost-task", exc_info.value.commit_id)
    assert rev is not None and rev >= 2
    assert engine.load_task("lost-task").runs.get("run-lost").status == "SUCCEEDED"

    replayed = engine.optimize("lost-task", mode="search", control=FakeControl(run_id="run-lost"))
    assert isinstance(replayed, SearchResult)
    assert replayed.run_id == "run-lost"
    assert engine.execute_calls == 1


# ---------------------------------------------------------------------------
# 5. evaluate_program, replay_predictions, family_id conservative default, diagnose & sample_plan
# ---------------------------------------------------------------------------


def test_eval_replay_family_id_default_diagnose_and_sample_plan() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task(trust="TRUSTED")

    # Program predicts C on tr-1 (gold A) to create disagreement evidence.
    def _disagree_on_tr1(program: dspy.Module, example: dspy.Example) -> dspy.Prediction:
        if example["sample_id"] == "tr-1":
            return dspy.Prediction(label="C")
        return dspy.Prediction(label=example["label"])

    engine = HarnessEngine(
        storage=storage,
        task_lm=object(),
        reflection_lm=object(),
        predict_fn=_disagree_on_tr1,
    )
    engine.create_task("diag-task", task, definition=definition)

    # 1. evaluate_program with default family_id (conservative same family).
    eval_rep = engine.evaluate_program("diag-task", program_id="prog-seed", split="train")
    assert eval_rep.records is not None
    assert len(eval_rep.records) == 3

    # 2. replay_predictions works with NO LMs and defaults to the same conservative family_id.
    replay_engine = HarnessEngine(storage=storage, task_lm=None, reflection_lm=None)
    replay_preds = (
        PredictionInput("tr-1", dspy.Prediction(label="C"), PredictionStatus.VALID),
        PredictionInput("tr-2", dspy.Prediction(label="B"), PredictionStatus.VALID),
        PredictionInput("tr-3", dspy.Prediction(label="C"), PredictionStatus.VALID),
    )
    replay_same_fam = replay_engine.replay_predictions(
        "diag-task", predictions=replay_preds, split="train"
    )
    assert replay_engine.contexts[-1].replay is True
    assert replay_same_fam.prediction_source == "replay"

    # Diagnose with the two default-family runs: must NOT trigger CONSISTENT_DISAGREEMENT!
    diag_policy = DiagnosticPolicy(version="diag-v1", min_sources=2)
    plan_same = SampleSetPlan(
        split="train",
        policy=diag_policy,
        source_refs=(eval_rep.run_id, replay_same_fam.run_id),
        reference=(eval_rep.run_id, eval_rep.candidate_id),
    )
    diag_same = replay_engine.diagnose("diag-task", plan=plan_same)
    assert diag_same.sample_sets.ref is not None
    assert diag_same.review_items[0].supporting_family_count == 1
    assert diag_same.review_items[0].reasons == ("DISAGREEMENT",)
    assert diag_same.sample_sets.counts.get(("completeness", "SUSPECTED_LABEL"), 0) == 0

    # 3. Replay with a DISTINCT explicit family_id -> 2 independent families -> SUSPECTED_LABEL!
    replay_other_fam = replay_engine.replay_predictions(
        "diag-task",
        predictions=replay_preds,
        split="train",
        family_id="independent-family-b",
    )
    plan_two_fam = SampleSetPlan(
        split="train",
        policy=diag_policy,
        source_refs=(eval_rep.run_id, replay_other_fam.run_id),
        reference=(eval_rep.run_id, eval_rep.candidate_id),
    )
    diag_two = replay_engine.diagnose("diag-task", plan=plan_two_fam)
    assert diag_two.review_items[0].supporting_family_count == 2
    assert diag_two.review_items[0].reasons == ("CONSISTENT_DISAGREEMENT",)
    assert diag_two.sample_sets.counts[("completeness", "SUSPECTED_LABEL")] == 1

    # Query via TaskView.samples and TaskView.diagnostics using the published ref.
    view = replay_engine.load_task("diag-task")
    ss_ref = diag_two.sample_sets.ref
    assert ss_ref is not None
    suspected = view.samples.query(
        ref=ss_ref, target="completeness", any_tags=("SUSPECTED_LABEL",)
    )
    assert [m.sample_id for m in suspected.items] == ["tr-1"]
    assert view.diagnostics.get(ss_ref).policy_version == "diag-v1"

    # 4. optimize with sample_plan publishes sample sets during VALIDATING,
    # returns summary (members=None) on result, while TaskSamples.query returns full members!
    opt_search = engine.optimize("diag-task", mode="search", sample_plan=plan_two_fam)
    assert opt_search.sample_sets is not None
    assert opt_search.sample_sets.members is None
    assert opt_search.sample_sets.ref is not None
    view_after = replay_engine.load_task("diag-task")
    assert view_after.runs.get(opt_search.run_id).has_sample_sets is True
    queried = view_after.samples.query(
        ref=opt_search.sample_sets.ref,
        target="completeness",
        any_tags=("SUSPECTED_LABEL",),
    )
    assert [m.sample_id for m in queried.items] == ["tr-1"]
    assert view_after.diagnostics.get(opt_search.sample_sets.ref).policy_version == "diag-v1"


# ---------------------------------------------------------------------------
# 6. apply_reviews and add_samples snapshot derivation
# ---------------------------------------------------------------------------


def test_apply_reviews_and_add_samples_workflow() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task(trust="TRUSTED")
    engine = HarnessEngine(storage=storage, task_lm=object(), reflection_lm=object())
    engine.create_task("snap-task", task, definition=definition)

    # Create two-family disagreement on tr-1 so tr-1 gets SUSPECTED_LABEL.
    preds = (
        PredictionInput("tr-1", dspy.Prediction(label="C"), PredictionStatus.VALID),
        PredictionInput("tr-2", dspy.Prediction(label="B"), PredictionStatus.VALID),
        PredictionInput("tr-3", dspy.Prediction(label="C"), PredictionStatus.VALID),
    )
    r1 = engine.replay_predictions("snap-task", predictions=preds, split="train", family_id="fam-1")
    r2 = engine.replay_predictions("snap-task", predictions=preds, split="train", family_id="fam-2")
    plan = SampleSetPlan(
        split="train",
        policy=DiagnosticPolicy(version="d1", min_sources=2),
        source_refs=(r1.run_id, r2.run_id),
        reference=(r1.run_id, r1.candidate_id),
    )
    diag = engine.diagnose("snap-task", plan=plan)
    ss_ref = diag.sample_sets.ref
    assert ss_ref is not None

    view1 = engine.load_task("snap-task")
    # Relabel tr-1 from A -> C via apply_reviews -> derives snapshot v2, keeps v1 intact.
    updated = engine.apply_reviews(
        "snap-task",
        sample_set_ref=ss_ref,
        decisions=[
            ReviewDecision(
                sample_id="tr-1",
                target="completeness",
                outcome=ReviewOutcome.RELABEL,
                new_label="C",
                reason="Confirmed missing title.",
            )
        ],
        expected_revision=view1.revision,
    )
    assert updated.revision == view1.revision + 1
    assert updated.definition.current_dataset_version == "v2"
    ds_v1 = updated.datasets.get("v1")
    ds_v2 = updated.datasets.get("v2")
    assert ds_v1.train[0]["label"] == "A"
    assert ds_v2.train[0]["label"] == "C"

    # Old sample_set_ref from v1 cannot overwrite v2 labels!
    with pytest.raises(ValueError, match="does not match current dataset version"):
        engine.apply_reviews(
            "snap-task",
            sample_set_ref=ss_ref,
            decisions=[],
            expected_revision=updated.revision,
        )

    # add_samples appends new development rows, derives v3, rejects test split and label mismatch.
    with pytest.raises(ValueError, match="development splits"):
        engine.add_samples(
            "snap-task",
            examples=[_row("tr-4", "New sample.", "A", trust="TRUSTED")],
            split="test",
            expected_revision=updated.revision,
        )
    with pytest.raises(ValueError, match="label_versions"):
        engine.add_samples(
            "snap-task",
            examples=[_row("tr-4", "New sample.", "A", trust="TRUSTED")],
            label_versions={"completeness": "meaning-v99"},
            expected_revision=updated.revision,
        )

    updated2 = engine.add_samples(
        "snap-task",
        examples=[_row("tr-4", "Fresh brand-new review.", "A", trust="TRUSTED")],
        split="train",
        expected_revision=updated.revision,
    )
    assert updated2.definition.current_dataset_version == "v3"
    assert len(updated2.datasets.get("v3").train) == 4
    assert len(updated2.datasets.get("v2").train) == 3

    # Cross-split group_by leakage rejected by add_samples.
    with pytest.raises(DatasetValidationError):
        engine.add_samples(
            "snap-task",
            examples=[_row("tr-leak", "Leaked book review.", "A", book_id="b-va-1", trust="TRUSTED")],
            split="train",
            expected_revision=updated2.revision,
        )

    # Next optimize runs on v3.
    next_search = engine.optimize(
        "snap-task", mode="search", expected_revision=updated2.revision
    )
    assert engine.load_task("snap-task").runs.get(next_search.run_id).dataset_version == "v3"


# ---------------------------------------------------------------------------
# 7. mark_interrupted explicit application authorization & stale worker fencing
# ---------------------------------------------------------------------------


def test_mark_interrupted_authorization_and_stale_worker_fencing() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task()
    task_id = "interrupt-task"

    def _simulate_lost_worker_then_late_commit(
        eng: HarnessEngine,
        rt_task: ClassificationTask,
        context: FakeContext,
        *,
        mode: str,
        stop_condition: Any,
        sample_sets: Any,
        seal_search: Any,
        seal_report: Any,
    ) -> SearchResult:
        # While this worker is "hung", verify active lock blocks new operations.
        mid_view = eng.load_task(task_id)
        assert mid_view.active_run_id == context.run_id
        with pytest.raises(RevisionConflictError):
            eng.add_samples(
                task_id,
                examples=[_row("tr-blocked", "Blocked.", "A", trust="TRUSTED")],
                expected_revision=mid_view.revision,
            )

        # Unauthorized mark_interrupted calls must be rejected!
        with pytest.raises(AccessDeniedError):
            eng.mark_interrupted(
                task_id,
                context.run_id,
                expected_revision=mid_view.revision,
            )
        with pytest.raises(AccessDeniedError):
            eng.mark_interrupted(
                task_id,
                context.run_id,
                expected_revision=mid_view.revision,
                authorized_by="scheduler",
                lease_revoked=False,
            )
        with pytest.raises(AccessDeniedError):
            eng.mark_interrupted(
                task_id,
                context.run_id,
                expected_revision=mid_view.revision,
                authorized_by="   ",
                lease_revoked=True,
            )

        # Authorized scheduler revokes lease and marks run INTERRUPTED.
        interrupted_view = eng.mark_interrupted(
            task_id,
            context.run_id,
            expected_revision=mid_view.revision,
            authorized_by="scheduler:lease-reaper",
            lease_revoked=True,
            reason="worker heartbeat timeout",
            commit_id="irq-1",
        )
        assert interrupted_view.active_run_id is None
        assert interrupted_view.runs.get(context.run_id).status == "INTERRUPTED"

        # Idempotent retry of mark_interrupted with same commit_id succeeds.
        retry_irq = eng.mark_interrupted(
            task_id,
            context.run_id,
            expected_revision=mid_view.revision,
            authorized_by="scheduler:lease-reaper",
            lease_revoked=True,
            reason="worker heartbeat timeout",
            commit_id="irq-1",
        )
        assert retry_irq.revision == interrupted_view.revision

        # Now the stale worker wakes up and tries to seal_search -> fenced out by CAS!
        search_res = SearchResult(
            run_id=context.run_id,
            candidates=(
                SearchCandidate("0", rt_task.program.deepcopy(), (), 0.5, {}, {"va-1": 1.0, "va-2": 0.0}, 1),
            ),
            baseline_id="0",
            optimizer_best_id="0",
            seed=42,
            iterations=(),
            statistics=None,
            runtime_statistics=context.statistics(),
            sample_sets=sample_sets,
        )
        return seal_search(search_res)

    engine = HarnessEngine(
        storage=storage,
        task_lm=object(),
        reflection_lm=object(),
        execute_hook=_simulate_lost_worker_then_late_commit,
    )
    engine.create_task(task_id, task, definition=definition)

    with pytest.raises(RevisionConflictError):
        engine.optimize(task_id, mode="search", control=FakeControl(run_id="run-hung"))

    # Task remains cleanly unlocked with run-hung INTERRUPTED; a new run can proceed.
    final_view = engine.load_task(task_id)
    assert final_view.active_run_id is None
    assert final_view.runs.get("run-hung").status == "INTERRUPTED"
    assert final_view.runs.get("run-hung").error["authorized_by"] == "scheduler:lease-reaper"
    with pytest.raises(ObjectNotFoundError):
        final_view.results.get("run-hung")

    fresh_engine = HarnessEngine(storage=storage, task_lm=object(), reflection_lm=object())
    fresh_res = fresh_engine.optimize(task_id, mode="search", expected_revision=final_view.revision)
    assert isinstance(fresh_res, SearchResult)


# ---------------------------------------------------------------------------
# 8. Cross-process / SQLite reopen by task_id only
# ---------------------------------------------------------------------------


def test_sqlite_reopen_full_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "managed_lifecycle.db"
    task, definition = _make_standard_task()

    with SQLiteStorage(db_path) as writer_storage:
        writer = HarnessEngine(
            storage=writer_storage,
            task_lm=object(),
            reflection_lm=object(),
            predict_fn=_predict_by_instruction,
        )
        created = writer.create_task("sqlite-book", task, definition=definition, profile="sql-v1")
        opt = writer.optimize("sqlite-book", mode="run", expected_revision=created.revision)
        run_id = opt.search.run_id
        cand1_pid = opt.search.candidates[1].program_id
        assert cand1_pid is not None

    # Brand new SQLite connection & fresh engine with zero in-memory objects from the first run.
    with SQLiteStorage(db_path) as reader_storage:
        reader = HarnessEngine(
            storage=reader_storage,
            task_lm=object(),
            reflection_lm=None,
            predict_fn=_predict_by_instruction,
        )
        view = reader.load_task("sqlite-book")
        assert view.models.get("sql-v1").profile_id == "sql-v1"
        assert view.runs.get(run_id).status == "SUCCEEDED"
        assert view.results.get(run_id).records(candidate_id="1").total_count == 3

        # Evaluate restored candidate 1 on test split using only task_lm (no reflection_lm).
        re_eval = reader.evaluate_program(
            "sqlite-book", program_id=cand1_pid, split="test", expected_revision=view.revision
        )
        assert re_eval.exact_match_accuracy == 1.0
        assert DEFAULT_EVIDENCE_FAMILY_ID == "default"


# ---------------------------------------------------------------------------
# 9. Additional edge cases: eval/replay idempotency, isolation, validation, pre-flight
# ---------------------------------------------------------------------------


def test_evaluate_and_replay_idempotency_conflict_and_unconfirmed_commit() -> None:
    inner = MemoryTaskStorage()
    faulty = _FaultyStorage(
        inner,
        drop_commit_ids={"finish:eval-lost"},
        fail_find_commit=True,
    )
    task, definition = _make_standard_task()
    engine = HarnessEngine(
        storage=faulty,
        task_lm=object(),
        reflection_lm=None,
        predict_fn=_predict_by_instruction,
    )
    engine.create_task("eval-idem", task, definition=definition)

    # evaluate_program lost confirmation propagates CommitUnconfirmed directly (never writes FAILED).
    with pytest.raises(CommitUnconfirmed) as exc_info:
        engine.evaluate_program(
            "eval-idem",
            program_id="prog-seed",
            split="test",
            control=FakeControl(run_id="eval-lost"),
        )
    assert exc_info.value.commit_id == "finish:eval-lost"
    assert engine.evaluate_calls == 1

    # Storage recovers: resolve_commit confirms it landed; same run_id returns hydrated report with 0 calls.
    faulty.fail_find_commit = False
    assert engine.resolve_commit("eval-idem", "finish:eval-lost") is not None
    hydrated = engine.evaluate_program(
        "eval-idem",
        program_id="prog-seed",
        split="test",
        control=FakeControl(run_id="eval-lost"),
    )
    assert hydrated.records is not None and len(hydrated.records) == 3
    assert engine.evaluate_calls == 1

    # Conflicting split on same run_id raises CommitConflictError without evaluating.
    with pytest.raises(CommitConflictError):
        engine.evaluate_program(
            "eval-idem",
            program_id="prog-seed",
            split="validation",
            control=FakeControl(run_id="eval-lost"),
        )
    assert engine.evaluate_calls == 1

    # Replay idempotency & conflict detection.
    preds = (
        PredictionInput("te-1", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("te-2", dspy.Prediction(label="B"), PredictionStatus.VALID),
        PredictionInput("te-3", dspy.Prediction(label="C"), PredictionStatus.VALID),
    )
    r1 = engine.replay_predictions(
        "eval-idem", predictions=preds, split="test", control=FakeControl(run_id="rep-1")
    )
    calls_after_r1 = engine.evaluate_calls
    r2 = engine.replay_predictions(
        "eval-idem", predictions=preds, split="test", control=FakeControl(run_id="rep-1")
    )
    assert r2.exact_match_accuracy == r1.exact_match_accuracy
    assert r2.records is not None and len(r2.records) == 3
    assert engine.evaluate_calls == calls_after_r1

    with pytest.raises(CommitConflictError):
        engine.replay_predictions(
            "eval-idem",
            predictions=preds,
            split="test",
            family_id="other-fam",
            control=FakeControl(run_id="rep-1"),
        )
    assert engine.evaluate_calls == calls_after_r1


def test_apply_reviews_noop_isolation_contrast_groups_and_idempotent_commit_id() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task(trust="TRUSTED")
    engine = HarnessEngine(storage=storage, task_lm=object(), reflection_lm=object())
    created = engine.create_task("iso-task", task, definition=definition)

    # No-op apply_reviews (no decisions, no sample_set_ref) reuses snapshot without bumping revision.
    noop = engine.apply_reviews(
        "iso-task", decisions=[], expected_revision=created.revision
    )
    assert noop.revision == created.revision
    assert noop.definition.current_dataset_version == "v1"

    # Two distinct families disagree on tr-1 -> tr-1 gets SUSPECTED_LABEL.
    # Contrast group cg-1 references (tr-1, tr-2); isolating tr-1 must drop incomplete cg-1!
    preds = (
        PredictionInput("tr-1", dspy.Prediction(label="C"), PredictionStatus.VALID),
        PredictionInput("tr-2", dspy.Prediction(label="B"), PredictionStatus.VALID),
        PredictionInput("tr-3", dspy.Prediction(label="C"), PredictionStatus.VALID),
    )
    r1 = engine.replay_predictions("iso-task", predictions=preds, split="train", family_id="f1")
    r2 = engine.replay_predictions("iso-task", predictions=preds, split="train", family_id="f2")
    plan = SampleSetPlan(
        split="train",
        policy=DiagnosticPolicy(version="d1", min_sources=2),
        source_refs=(r1.run_id, r2.run_id),
        reference=(r1.run_id, r1.candidate_id),
    )
    diag = engine.diagnose("iso-task", plan=plan, commit_id="diag-iso")
    assert diag.sample_sets.ref is not None
    # Idempotent diagnose retry with same commit_id (without expected_revision!) succeeds cleanly.
    diag_retry = engine.diagnose("iso-task", plan=plan, ref=diag.sample_sets.ref, commit_id="diag-iso")
    assert diag_retry.sample_sets.ref == diag.sample_sets.ref

    # Apply reviews with NO decision on tr-1 -> isolates tr-1 from v2 train and drops incomplete cg-1.
    v_before = engine.load_task("iso-task")
    v_after = engine.apply_reviews(
        "iso-task",
        sample_set_ref=diag.sample_sets.ref,
        decisions=[],
        commit_id="apply-iso-1",
    )
    assert v_after.revision == v_before.revision + 1
    assert v_after.definition.current_dataset_version == "v2"
    train_ids = [ex["sample_id"] for ex in v_after.datasets.get("v2").train]
    assert train_ids == ["tr-2", "tr-3"]
    assert v_after.definition.contrast_library is not None
    assert v_after.definition.contrast_library.groups == ()
    assert v_after.definition.contrast_library.version == "v2"

    # Idempotent retry of apply_reviews with same commit_id and expected_revision=None!
    v_retry = engine.apply_reviews(
        "iso-task",
        sample_set_ref=diag.sample_sets.ref,
        decisions=[],
        commit_id="apply-iso-1",
    )
    assert v_retry.revision == v_after.revision

    # Conflicting payload on same commit_id -> CommitConflictError!
    with pytest.raises(CommitConflictError):
        engine.apply_reviews(
            "iso-task",
            sample_set_ref=diag.sample_sets.ref,
            decisions=[
                ReviewDecision("tr-1", "completeness", ReviewOutcome.CONFIRM),
            ],
            commit_id="apply-iso-1",
        )


def test_compare_results_validation_and_diagnose_mismatch_rejection() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task()
    engine = HarnessEngine(
        storage=storage,
        task_lm=object(),
        reflection_lm=object(),
        predict_fn=_predict_by_instruction,
    )
    engine.create_task("cmp-task", task, definition=definition, profile="p1")

    rep_test_1 = engine.evaluate_program("cmp-task", program_id="prog-seed", split="test")
    rep_test_2 = engine.evaluate_program("cmp-task", program_id="prog-seed", split="test")
    rep_val = engine.evaluate_program("cmp-task", program_id="prog-seed", split="validation")

    # Mismatched splits rejected by compare_results.
    with pytest.raises(ValueError, match="split"):
        engine.compare_results(
            "cmp-task",
            report_refs=[rep_test_1.run_id, rep_val.run_id],
        )

    rep_train = engine.evaluate_program("cmp-task", program_id="prog-seed", split="train")
    # Mismatched splits rejected by diagnose (train plan given validation source).
    bad_plan = SampleSetPlan(
        split="train",
        policy=DiagnosticPolicy(version="d1"),
        source_refs=(rep_train.run_id, rep_val.run_id),
        reference=(rep_train.run_id, rep_train.candidate_id),
    )
    with pytest.raises(ValueError, match="split"):
        engine.diagnose("cmp-task", plan=bad_plan)

    # Valid compare_results + idempotent retry with commit_id.
    c1 = engine.compare_results(
        "cmp-task",
        report_refs=[rep_test_1.run_id, rep_test_2.run_id],
        comparison_ref="cmp-fixed",
        commit_id="cmp-commit-1",
    )
    c2 = engine.compare_results(
        "cmp-task",
        report_refs=[rep_test_1.run_id, rep_test_2.run_id],
        comparison_ref="cmp-fixed",
        commit_id="cmp-commit-1",
    )
    assert c1 == c2


def test_plain_predict_historical_revision_storage_none_and_lm_preflight() -> None:
    # storage=None raises ValueError on persisted APIs.
    no_storage = HarnessEngine(storage=None)
    task, _definition = _make_standard_task(with_rich_policy=False)
    with pytest.raises(ValueError, match="TaskStorage"):
        no_storage.create_task("x", task)
    with pytest.raises(ValueError, match="TaskStorage"):
        no_storage.load_task("x")
    with pytest.raises(ValueError, match="TaskStorage"):
        no_storage.resolve_commit("x", "c1")

    # Plain dspy.Predict without ProgramDefinition works end-to-end.
    storage = MemoryTaskStorage()
    plain_prog = dspy.Predict("review, synopsis -> label")
    plain_task = dataclasses.replace(task, program=plain_prog)
    writer = HarnessEngine(storage=storage, task_lm=None, reflection_lm=None)
    v1 = writer.create_task("plain-task", plain_task)
    assert v1.revision == 1
    assert v1.definition.spec_definition is None
    assert v1.specs.get("spec-seed").contract.program_kind == "plain_predict"

    # Pre-flight gateway checks reject optimize/evaluate BEFORE reserving a run.
    with pytest.raises(ValueError, match="ModelGateway"):
        writer.optimize("plain-task", mode="search")
    with pytest.raises(ValueError, match="ModelGateway"):
        writer.evaluate_program("plain-task", program_id="prog-seed", split="test")
    assert writer.load_task("plain-task").revision == 1

    # Run optimization then verify historical revision=1 read still reflects initial state.
    runner = HarnessEngine(storage=storage, task_lm=object(), reflection_lm=object())
    search_res = runner.optimize("plain-task", mode="search")
    assert isinstance(search_res, SearchResult)
    latest = runner.load_task("plain-task")
    assert latest.revision > 1
    hist = runner.load_task("plain-task", revision=1)
    assert hist.revision == 1
    assert hist.runs.list().total_count == 0


def test_optimize_invalid_sample_plan_prevents_search() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task()
    engine = HarnessEngine(storage=storage, task_lm=object(), reflection_lm=object())
    engine.create_task("bad-plan-task", task, definition=definition)

    # Sample plan referencing a non-existent source run fails before search starts and leaves task idle.
    bad_plan = SampleSetPlan(
        split="train",
        policy=DiagnosticPolicy(version="d1"),
        source_refs=("nonexistent-run",),
    )
    with pytest.raises(ObjectNotFoundError):
        engine.optimize("bad-plan-task", mode="search", sample_plan=bad_plan)
    assert engine.execute_calls == 0
    view = engine.load_task("bad-plan-task")
    assert view.active_run_id is None
    assert view.revision == 1


# ---------------------------------------------------------------------------
# 10. High-risk concurrency, prepare_success, root reset, and delimiter tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op", ["search", "run", "evaluate", "replay"])
def test_concurrent_same_run_id_barrier_race_bills_once(op: str) -> None:
    inner = MemoryTaskStorage()
    barrier = threading.Barrier(2, timeout=5.0)
    run_id = f"race-{op}-run"

    def _sync_on_reserve(task_id: str, expected_rev: int, commit_id: str, data: bytes) -> None:
        if commit_id.startswith(f"reserve:{run_id}:"):
            barrier.wait()

    faulty = _FaultyStorage(inner, on_commit_root=_sync_on_reserve)
    task, definition = _make_standard_task()
    setup_engine = HarnessEngine(storage=inner)
    created = setup_engine.create_task(f"race-{op}", task, definition=definition)

    engines = [
        HarnessEngine(
            storage=faulty,
            task_lm=object(),
            reflection_lm=object(),
            predict_fn=_predict_by_instruction,
        )
        for _ in range(2)
    ]
    preds = (
        PredictionInput("te-1", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("te-2", dspy.Prediction(label="B"), PredictionStatus.VALID),
        PredictionInput("te-3", dspy.Prediction(label="C"), PredictionStatus.VALID),
    )

    outcomes: list[tuple[str, Any]] = []
    lock = threading.Lock()

    def _worker(eng: HarnessEngine) -> None:
        ctrl = FakeControl(run_id=run_id)
        try:
            if op in ("search", "run"):
                res = eng.optimize(
                    f"race-{op}",
                    mode=op,
                    expected_revision=created.revision,
                    control=ctrl,
                )
            elif op == "evaluate":
                res = eng.evaluate_program(
                    f"race-{op}",
                    program_id="prog-seed",
                    split="test",
                    expected_revision=created.revision,
                    control=ctrl,
                )
            else:
                res = eng.replay_predictions(
                    f"race-{op}",
                    predictions=preds,
                    split="test",
                    expected_revision=created.revision,
                    control=ctrl,
                )
            with lock:
                outcomes.append(("ok", res))
        except Exception as exc:  # noqa: BLE001 - inspect exact thread failure type
            with lock:
                outcomes.append(("err", exc))

    threads = [threading.Thread(target=_worker, args=(eng,)) for eng in engines]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    ok_outcomes = [val for kind, val in outcomes if kind == "ok"]
    err_outcomes = [val for kind, val in outcomes if kind == "err"]
    assert len(ok_outcomes) == 1
    assert len(err_outcomes) == 1
    assert isinstance(err_outcomes[0], RevisionConflictError)

    if op in ("search", "run"):
        assert sum(e.execute_calls for e in engines) == 1
    else:
        assert sum(e.evaluate_calls for e in engines) == 1

    # Distinct random reservation commit IDs must have been attempted by the two racers.
    reserve_ids = [cid for cid in faulty.commit_attempts if cid.startswith(f"reserve:{run_id}:")]
    assert len(set(reserve_ids)) == 2


def test_prepare_success_bars_cancel_during_commit_and_idempotent_committed() -> None:
    inner = MemoryTaskStorage()
    task, definition = _make_standard_task()
    setup_engine = HarnessEngine(storage=inner)
    setup_engine.create_task("prep-task", task, definition=definition)

    # (a) Cancel arrives INSIDE final finish commit_root (AFTER prepare_success() already ran).
    ctrl_at_commit = FakeControl(run_id="run-cancel-at-commit")

    def _cancel_during_finish(task_id: str, expected_rev: int, commit_id: str, data: bytes) -> None:
        if commit_id == "finish:run-cancel-at-commit":
            ctrl_at_commit.request_cancel()

    faulty = _FaultyStorage(inner, on_commit_root=_cancel_during_finish)
    engine = HarnessEngine(
        storage=faulty,
        task_lm=object(),
        reflection_lm=object(),
        predict_fn=_predict_by_instruction,
    )
    res = engine.optimize("prep-task", mode="search", control=ctrl_at_commit)
    assert isinstance(res, SearchResult)
    assert engine.contexts[-1].prepare_success_calls == [False]
    assert engine.contexts[-1].finished is True
    assert engine.load_task("prep-task").runs.get("run-cancel-at-commit").status == "SUCCEEDED"

    # (b) Idempotent retry on already-committed SUCCEEDED run calls prepare_success(committed=True).
    idem_ctrl = FakeControl(run_id="run-cancel-at-commit")
    res_idem = engine.optimize("prep-task", mode="search", control=idem_ctrl)
    assert res_idem.run_id == "run-cancel-at-commit"
    assert engine.contexts[-1].prepare_success_calls == [True]
    assert engine.contexts[-1].finished is True

    # (c) Cancel arriving RIGHT BEFORE prepare_success() (during staging put_object of final RunRecord)
    # prevents finish commit and cleanly commits CANCELLED without leaking results/records.
    ctrl_pre_prep = FakeControl(run_id="run-cancel-pre-prep")

    def _cancel_when_staging_success(task_id: str, key: str, data: bytes) -> None:
        if b'"SUCCEEDED"' in data and b'"run-cancel-pre-prep"' in data:
            ctrl_pre_prep.request_cancel()

    faulty_pre = _FaultyStorage(inner, on_put_object=_cancel_when_staging_success)
    engine_pre = HarnessEngine(
        storage=faulty_pre,
        task_lm=object(),
        reflection_lm=object(),
        predict_fn=_predict_by_instruction,
    )
    with pytest.raises(ExecutionCancelled):
        engine_pre.evaluate_program(
            "prep-task",
            program_id="prog-seed",
            split="test",
            control=ctrl_pre_prep,
        )
    assert engine_pre.contexts[-1].prepare_success_calls == [False]
    assert engine_pre.contexts[-1].finished is False
    assert "finish:run-cancel-pre-prep" not in faulty_pre.commit_attempts
    view_pre = engine_pre.load_task("prep-task")
    assert view_pre.active_run_id is None
    assert view_pre.runs.get("run-cancel-pre-prep").status == "CANCELLED"
    with pytest.raises(ObjectNotFoundError):
        view_pre.results.get("run-cancel-pre-prep")


def test_replay_failure_writing_success_run_record_resets_mutated_root() -> None:
    inner = MemoryTaskStorage()
    task, definition = _make_standard_task()
    HarnessEngine(storage=inner).create_task("reset-task", task, definition=definition)

    run_id = "replay-fail-runrec"
    injected = {"raised": False}

    def _fail_on_success_run_record(task_id: str, key: str, data: bytes) -> None:
        if (
            not injected["raised"]
            and b'"RunRecord"' in data
            and b'"SUCCEEDED"' in data
            and run_id.encode() in data
        ):
            injected["raised"] = True
            raise RuntimeError("simulated disk error writing SUCCEEDED RunRecord")

    faulty = _FaultyStorage(inner, on_put_object=_fail_on_success_run_record)
    engine = HarnessEngine(storage=faulty)
    preds = (
        PredictionInput("te-1", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("te-2", dspy.Prediction(label="B"), PredictionStatus.VALID),
        PredictionInput("te-3", dspy.Prediction(label="C"), PredictionStatus.VALID),
    )

    with pytest.raises(ExecutionFailed):
        engine.replay_predictions(
            "reset-task",
            predictions=preds,
            split="test",
            control=FakeControl(run_id=run_id),
        )
    assert injected["raised"] is True

    # Verify root was reset to last committed revision before staging terminal FAILED:
    # neither unconfirmed result nor unconfirmed prediction records were published!
    view = engine.load_task("reset-task")
    assert view.active_run_id is None
    assert view.runs.get(run_id).status == "FAILED"
    with pytest.raises(ObjectNotFoundError):
        view.results.get(run_id)

    raw_row = inner.read_root("reset-task")
    assert raw_row is not None
    raw_root = json.loads(raw_row[1].decode("utf-8"))["root"]
    assert run_id not in raw_root["results"]
    assert f"{run_id}:0" not in raw_root.get("records", {})


def test_replay_candidate_ref_colon_collision_rejected_before_registration() -> None:
    storage = MemoryTaskStorage()
    task, definition = _make_standard_task()
    engine = HarnessEngine(storage=storage)
    engine.create_task("delim-task", task, definition=definition)

    preds_a = (
        PredictionInput("te-1", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("te-2", dspy.Prediction(label="B"), PredictionStatus.VALID),
        PredictionInput("te-3", dspy.Prediction(label="C"), PredictionStatus.VALID),
    )
    # run_id MAY contain ':'; simple non-colon candidate_id '0' succeeds.
    rep_a = engine.replay_predictions(
        "delim-task",
        predictions=preds_a,
        split="test",
        candidate_ref=("search:with:colons", "0"),
        control=FakeControl(run_id="run:a"),
    )
    assert rep_a.run_id == "run:a"
    assert rep_a.candidate_id == "0"
    assert rep_a.exact_match_accuracy == 1.0
    rev_after_a = engine.load_task("delim-task").revision

    # Attempt record key collision: run_id="run" + candidate_id="a:0" would collide on "run:a:0"!
    preds_bad = (
        PredictionInput("te-1", dspy.Prediction(label="C"), PredictionStatus.VALID),
        PredictionInput("te-2", dspy.Prediction(label="C"), PredictionStatus.VALID),
        PredictionInput("te-3", dspy.Prediction(label="A"), PredictionStatus.VALID),
    )
    with pytest.raises(ValueError, match="':'"):
        engine.replay_predictions(
            "delim-task",
            predictions=preds_bad,
            split="test",
            candidate_ref=("search:with:colons", "a:0"),
            control=FakeControl(run_id="run"),
        )

    # Rejected BEFORE replay registration: revision unchanged, 'run' not registered, 'run:a' intact!
    view = engine.load_task("delim-task")
    assert view.revision == rev_after_a
    with pytest.raises(ObjectNotFoundError):
        view.runs.get("run")
    recs = view.results.get("run:a").records().items
    assert len(recs) == 3
    assert all(r.score == 1.0 for r in recs)

    # Metadata for "0" must not shadow candidate "0" of run "meta".
    for run_id, preds in (("meta", preds_a), ("0", preds_bad)):
        engine.replay_predictions(
            "delim-task", predictions=preds, split="test", control=FakeControl(run_id=run_id)
        )
    first = engine.load_task("delim-task").results.get("meta")
    assert first.records().items == recs


# ---------------------------------------------------------------------------
# 11. v0.2 SprintEngine two-stage Plan -> execute() & baseline continuation
# ---------------------------------------------------------------------------


def _v02_mock_gateway(
    task_labels: list[str],
    reflection_instructions: list[str],
) -> tuple[GatewayConfig, list[str]]:
    from dspy._vendor.lm15.transports import TransportResponse

    calls: list[str] = []
    t_iter = iter(task_labels)
    r_iter = iter(reflection_instructions)

    class _Transport:
        def stream(self, request: Any) -> TransportResponse:
            if "/reflection/" in request.url:
                calls.append("reflection")
                content = {"new_instruction": next(r_iter)}
                model = "refl-model"
            else:
                calls.append("task")
                content = {"label": next(t_iter)}
                model = "task-model"
            payload = {
                "id": "chatcmpl-v02",
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(content, ensure_ascii=False),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
            }
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            return TransportResponse(
                status=200,
                reason="OK",
                headers=[("content-type", "application/json"), ("x-request-id", "req-v02")],
                http_version="HTTP/1.1",
                chunks=iter((raw,)),
                release=lambda _done: None,
            )

    cfg = GatewayConfig(
        endpoints={
            "task-ep": EndpointConfig(
                protocol="openai-chat",
                base_url="https://task-gateway.example/v1",
                api_key="ephemeral-not-stored",
            ),
            "refl-ep": EndpointConfig(
                protocol="openai-chat",
                base_url="https://reflection-gateway.example/reflection/v1",
                api_key="ephemeral-not-stored",
            ),
        },
        transport=_Transport(),
    )
    return cfg, calls


def test_two_stage_plan_execute_sync_and_invalid_plan_rejection() -> None:
    storage = MemoryTaskStorage()
    gw_cfg, calls = _v02_mock_gateway(task_labels=["A", "C", "A"], reflection_instructions=[])
    engine = SprintEngine(storage=storage, gateway=gw_cfg, runtime=RuntimeConfig(num_threads=1))
    profile = ModelProfile(profile_id="v02-task", endpoint_id="task-ep", model="task-model")
    missing_ep_profile = ModelProfile(
        profile_id="v02-missing", endpoint_id="unknown-ep", model="task-model"
    )
    engine.models.register(profile)
    engine.models.register(missing_ep_profile)

    target = ClassificationTarget("completeness", ("A", "B", "C"))
    base_ds = Dataset(
        train=[_row("tr-1", "Review one.", "C")],
        validation=[_row("va-1", "Val one.", "A"), _row("va-2", "Val two.", "C")],
        test=[_row("te-1", "Test one.", "A")],
        version="v1",
    )
    classification = ClassificationTask(
        program=dspy.Predict("review, synopsis -> label"),
        targets=(target,),
        dataset=base_ds,
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
    )
    task_a = engine.tasks.create("plan-task", classification, model_profile="v02-task")
    task_b = engine.tasks.get("plan-task")

    # No async .submit() API exists on any v0.2 Plan.
    eval_plan = task_a.evaluate("prog-seed", split="validation")
    assert eval_plan.ok is True
    assert eval_plan.revision == 1
    assert eval_plan.estimated_task_calls == 2
    assert not hasattr(eval_plan, "submit")
    assert calls == []
    assert engine.tasks.get("plan-task").revision == 1

    # Invalid plan (missing endpoint binding) rejects before touching storage or models.
    task_a.programs.create("spec-seed", "v02-missing", program_id="prog-missing-ep")
    task_rev2 = task_a.refresh()
    bad_plan = task_rev2.evaluate("prog-missing-ep", split="validation")
    assert bad_plan.ok is False
    assert any("unknown-ep" in err for err in bad_plan.errors)
    with pytest.raises(ValueError, match="unknown-ep"):
        bad_plan.execute()
    assert calls == []
    assert engine.tasks.get("plan-task").revision == 2

    # Stale plan built from revision 1 fails fast with RevisionConflictError before any LM call (INV-004).
    stale_plan = task_b.evaluate("prog-seed", split="validation")
    assert stale_plan.ok is True and stale_plan.revision == 1
    with pytest.raises(RevisionConflictError):
        stale_plan.execute()
    assert calls == []

    # Fresh plan from revision 2 executes synchronously and commits revision advanced.
    fresh_plan = task_rev2.evaluate("prog-seed", split="validation")
    report = fresh_plan.execute()
    assert report.mean_score == 1.0
    assert calls == ["task", "task"]
    assert engine.tasks.get("plan-task").revision > 2


def test_baseline_continuation_inherits_spec_and_reuses_validation() -> None:
    storage = MemoryTaskStorage()
    gw_cfg, calls = _v02_mock_gateway(
        task_labels=["A", "C", "A", "C", "A"] + ["A", "C", "A"],
        reflection_instructions=["Inherited rule v1.", "Continued rule v2."],
    )
    engine = SprintEngine(
        storage=storage,
        gateway=gw_cfg,
        runtime=RuntimeConfig(num_threads=1, capture_search_predictions=True),
    )
    task_profile = ModelProfile(profile_id="cont-task", endpoint_id="task-ep", model="task-model")
    refl_profile = ModelProfile(profile_id="cont-refl", endpoint_id="refl-ep", model="refl-model")
    engine.models.register(task_profile)
    engine.models.register(refl_profile)

    seed_pred = dspy.Predict("review, synopsis -> label")
    seed_pred.signature = seed_pred.signature.with_instructions("Seed instruction.")
    seed_pred.demos = [
        dspy.Example(review="Demo review.", synopsis="", label="A").with_inputs("review", "synopsis")
    ]
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    classification = ClassificationTask(
        program=seed_pred,
        targets=(target,),
        dataset=Dataset(
            train=[_row("tr-1", "Train review.", "C")],
            validation=[_row("va-1", "Val review.", "A")],
            version="v1",
        ),
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(
            # Seed A, perfect parent C (skip), parent A, child C, full validation A.
            max_metric_calls=5,
            reflection_minibatch_size=1,
            candidate_selection_strategy="pareto",
            frontier_type="instance",
            use_merge=False,
            seed=0,
        ),
    )
    task = engine.tasks.create("cont-task", classification, model_profile="cont-task")

    # Initial optimization exports candidate 1 inheriting parent demos and mutating instructions.
    first_plan = task.optimize(mode="search", reflection_profile="cont-refl")
    first_res = first_plan.execute()
    assert first_res.statistics.metric_calls == calls.count("task") == 5
    cand1 = first_res.candidates[1]
    assert cand1.program_id is not None

    task = task.refresh()
    prog1 = task.programs.get(cand1.program_id)
    spec1 = task.specs.get(prog1.spec_id)
    assert "Inherited rule v1." in spec1.predictors[0].instructions
    assert len(spec1.predictors[0].demos) == 1
    assert spec1.predictors[0].demos[0]["review"] == "Demo review."
    prior_run_before = task.runs.get(first_res.run_id)

    # Continuation auto-reuses search:<first_run_id>:1 with 0 seed validation LM calls (INV-010, INV-012).
    calls.clear()
    cont_plan = task.optimize(
        program_id=cand1.program_id,
        mode="search",
        optimizer=GEPAConfig(
            max_metric_calls=3,
            reflection_minibatch_size=1,
            candidate_selection_strategy="pareto",
            frontier_type="instance",
            use_merge=False,
            seed=0,
        ),
        reflection_profile="cont-refl",
    )
    assert cont_plan.ok is True
    assert cont_plan.baseline_reuse.reused is True
    assert cont_plan.baseline_reuse.source_kind == "search"
    assert cont_plan.baseline_reuse.source_ref == f"search:{first_res.run_id}:{cand1.candidate_id}"
    assert cont_plan.budget.seed_val_calls == 0

    cont_res = cont_plan.execute()
    assert cont_res.run_id != first_res.run_id
    assert cont_res.runtime_statistics.task_requests == 3
    assert calls.count("task") == 3
    assert task.refresh().runs.get(first_res.run_id) == prior_run_before

