"""Classification prompt optimization, evaluation, and dataset diagnostics (v0.2)."""

from ._contracts import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    EvaluationDataset,
    EvaluationPolicy,
    GEPAConfig,
    ModelProfile,
    Program,
    RuntimeConfig,
)
from ._engine import ObserverConfig, SprintEngine
from ._evaluation import DatasetEvaluator
from ._runtime import ExecutionCancelled, ExecutionControl, ExecutionFailed
from .assets import ClassificationSpec, SpecContract, SpecDefinition
from .diagnostics import DiagnosticPolicy, EvidenceSource, diagnose_dataset
from .gateway import EndpointConfig, GatewayConfig, ModelCallExchange, ModelGateway
from .metrics import EvaluationReport, compare_reports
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
from .quality import DataQualityReport, validate_dataset
from .results import PredictionInput, PredictionStatus, TargetSignal
from .sample_sets import ReviewDecision, SampleSetPlan
from .storage import CommitUnconfirmed, ListableTaskStorage, TaskStorage
from .tasks import Task

__all__ = [
    "BaselineReusePlan",
    "BudgetPlan",
    "ClassificationSpec",
    "ClassificationTarget",
    "ClassificationTask",
    "CommitUnconfirmed",
    "ComparisonPlan",
    "DataQualityReport",
    "Dataset",
    "DatasetEvaluator",
    "DatasetMutationPlan",
    "DiagnosticPlan",
    "DiagnosticPolicy",
    "EndpointConfig",
    "EvaluationDataset",
    "EvaluationPlan",
    "EvaluationPolicy",
    "EvaluationReport",
    "EvidenceSource",
    "ExecutionCancelled",
    "ExecutionControl",
    "ExecutionFailed",
    "GEPAConfig",
    "GatewayConfig",
    "ListableTaskStorage",
    "ModelCallExchange",
    "ModelGateway",
    "ModelProfile",
    "ObserverConfig",
    "OptimizationPlan",
    "PredictionInput",
    "PredictionStatus",
    "Program",
    "ReplayPlan",
    "ReviewDecision",
    "RuntimeConfig",
    "SampleSetPlan",
    "SpecContract",
    "SpecDefinition",
    "SprintEngine",
    "TargetSignal",
    "Task",
    "TaskStorage",
    "compare_reports",
    "diagnose_dataset",
    "validate_dataset",
]
