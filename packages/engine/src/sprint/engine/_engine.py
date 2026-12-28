"""Compose search and independent evaluation under a single execution ID."""

from bisect import bisect_left
from copy import deepcopy
from dataclasses import replace

from ._contracts import ClassificationTask, RuntimeConfig
from ._evaluation import DatasetEvaluator
from ._integrations.gepa import search
from ._managed import ManagedTasks, _require_nonblank
from ._persistence import Repository
from ._runtime import ExecutionContext
from .data import validate_dataset
from .metrics import PredictionBatch, compare_reports
from .program import ClassificationJSONAdapter
from .quality import DataQualityReport
from .quality import validate_dataset as inspect_dataset
from .results import EvaluationResult, OptimizationResult, RuntimeStatistics, SearchResult
from .storage import ObjectNotFoundError


class OptimizationEngine(ManagedTasks):
    """Bind business dependencies once; each call gets isolated execution state."""

    def __init__(
        self,
        *,
        storage=None,
        task_lm=None,
        reflection_lm=None,
        task_adapter=None,
        runtime=None,
        event_handler=None,
        prediction_sink=None,
        factories=None,
    ):
        self.storage = storage
        self.task_lm = task_lm
        self.reflection_lm = reflection_lm
        self.task_adapter = task_adapter
        self.runtime = runtime or RuntimeConfig()
        self.event_handler = event_handler
        self.prediction_sink = prediction_sink
        self.factories = factories

    def validate_dataset(
        self,
        task_id: str,
        *,
        dataset_version: str | None = None,
        require_test: bool = False,
    ) -> DataQualityReport:
        """Read a stored snapshot and check its data without loading or running a model."""
        _require_nonblank("task_id", task_id)
        if dataset_version is not None:
            _require_nonblank("dataset_version", dataset_version)
        repo, _ = self._open_repo_at(task_id)
        definition = self._load_definition(repo)
        version = dataset_version or definition.current_dataset_version
        ref = repo.root["datasets"].get(version)
        if ref is None:
            raise ObjectNotFoundError(task_id, f"datasets:{version}")
        if version != definition.current_dataset_version:
            # Reviews may refresh or remove train contrasts. Use the definition from
            # the first revision containing this version in the append-only catalog.
            storage = self._require_storage()
            revisions = range(1, repo.revision + 1)
            index = bisect_left(
                revisions, True,
                key=lambda rev: version in Repository(storage, task_id, revision=rev).root["datasets"],
            )
            definition = self._load_definition(Repository(storage, task_id, revision=revisions[index]))
        program = definition.program_definition
        return inspect_dataset(
            repo.get(ref),
            definition.targets,
            require_test=require_test,
            input_specs=program.spec.inputs if program and program.spec else None,
            contrast_library=definition.contrast_library,
            objectives=definition.evaluation.objectives,
            feature_version=definition.feature_version,
        )

    def _context(self, control=None, *, replay=False, mode="evaluate"):
        return ExecutionContext(
            control=control,
            mode=mode,
            runtime=self.runtime,
            event_handler=self.event_handler,
            task_lm=None if replay else self.task_lm,
            reflection_lm=self.reflection_lm if mode != "evaluate" else None,
            task_adapter=None if replay else self.task_adapter,
        )

    def _evaluate(
        self,
        targets,
        evaluation,
        dataset,
        context,
        *,
        program=None,
        predictions=None,
        candidate_ref=None,
    ):
        if program is not None and context.task_adapter is None:
            context.task_adapter = ClassificationJSONAdapter.for_program(program, targets)
        evaluator = DatasetEvaluator(targets, evaluation, runtime=self.runtime)
        before = context.statistics()
        report = evaluator._evaluate(
            dataset,
            program=program,
            predictions=predictions,
            candidate_ref=candidate_ref,
            context=context,
        )
        after = report.runtime_statistics
        # Each candidate owns only its evaluation calls; the run owns the full ledger.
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
        task,
        context,
        *,
        mode,
        stop_condition=None,
        sample_sets=None,
        seal_search=None,
        seal_report=None,
    ):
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
            search(task, context, stop_condition=stop_condition), sample_sets=sample_sets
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
            elif self.prediction_sink is not None:
                for index, start in enumerate(range(0, report.total_count, 100)):
                    context.check()
                    self.prediction_sink.write(
                        PredictionBatch(
                            context.run_id,
                            found.run_id,
                            cid,
                            dataset.version,
                            dataset.split,
                            index,
                            report.records[start : start + 100],
                        )
                    )
            context.record_completed_report(report)
            reports[cid] = report
            if cid != found.baseline_id:
                comparisons[cid] = compare_reports(
                    reports[found.baseline_id], report, dataset, targets=task.targets
                )
        if seal_report is None and self.prediction_sink is not None:
            reports = {cid: replace(rep, records=None) for cid, rep in reports.items()}
        return OptimizationResult(
            found, EvaluationResult(reports, comparisons), context.statistics()
        )

    def _temporary(self, task, mode, control, stop_condition):
        context = self._context(control, mode=mode)
        try:
            result = self._execute(task, context, mode=mode, stop_condition=stop_condition)
        except Exception as exc:
            wrapped = context.fail(exc)
            if wrapped is exc:
                raise
            raise wrapped from exc
        context.finish()
        return result

    def search(
        self, task: ClassificationTask, *, stop_condition=None, control=None
    ) -> SearchResult:
        return self._temporary(task, "search", control, stop_condition)

    def run(
        self, task: ClassificationTask, *, stop_condition=None, control=None
    ) -> OptimizationResult:
        return self._temporary(task, "run", control, stop_condition)
