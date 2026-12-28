"""Classification prompt optimization and dataset review."""

from ._contracts import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    EvaluationDataset,
    EvaluationPolicy,
    GEPAConfig,
    RuntimeConfig,
)
from ._engine import OptimizationEngine
from ._evaluation import DatasetEvaluator
from ._runtime import ExecutionCancelled, ExecutionControl, ExecutionFailed
from .diagnostics import DiagnosticPolicy, EvidenceSource, diagnose_dataset
from .metrics import EvaluationReport, compare_reports
from .quality import DataQualityReport, validate_dataset
from .results import PredictionInput, PredictionStatus, TargetSignal
from .sample_sets import ReviewDecision, SampleSetPlan
from .storage import CommitUnconfirmed, TaskStorage
from .tasks import TaskView

__all__ = [
    "ClassificationTarget",
    "ClassificationTask",
    "CommitUnconfirmed",
    "DataQualityReport",
    "Dataset",
    "DatasetEvaluator",
    "DiagnosticPolicy",
    "EvaluationDataset",
    "EvaluationPolicy",
    "EvaluationReport",
    "EvidenceSource",
    "ExecutionCancelled",
    "ExecutionControl",
    "ExecutionFailed",
    "GEPAConfig",
    "OptimizationEngine",
    "PredictionInput",
    "PredictionStatus",
    "ReviewDecision",
    "RuntimeConfig",
    "SampleSetPlan",
    "TargetSignal",
    "TaskStorage",
    "TaskView",
    "compare_reports",
    "diagnose_dataset",
    "validate_dataset",
]
