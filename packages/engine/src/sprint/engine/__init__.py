"""Classification prompt optimization, evaluation, and dataset diagnostics (v0.2)."""

from ._contracts import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    EvaluationDataset,
    EvaluationPolicy,
    GEPAConfig,
    InferenceSpec,
    Program,
    RuntimeConfig,
)
from ._engine import ObserverConfig, SprintEngine
from ._evaluation import DatasetEvaluator
from ._runtime import ExecutionCancelled, ExecutionControl, ExecutionFailed
from .assets import ClassificationSpec, SpecContract, SpecDefinition
from .diagnostics import DiagnosticPolicy, EvidenceSource, diagnose_dataset
from .gateway import (
    ChatMessage,
    ImageContent,
    ModelBudgetExhaustedError,
    ModelCapabilities,
    ModelGateway,
    ModelGatewayError,
    ModelRequest,
    ModelRequestCancelled,
    ModelResponse,
    NumericRange,
    TextContent,
    TokenUsage,
)
from .metrics import EvaluationReport, compare_reports
from .plans import (
    BaselineReusePlan,
    BudgetPlan,
    ComparisonPlan,
    DatasetMutationPlan,
    DiagnosticPlan,
    EvaluationPlan,
    OptimizationPlan,
)
from .quality import DataQualityReport, validate_dataset
from .results import PredictionInput, PredictionStatus, TargetSignal
from .sample_sets import ReviewDecision, SampleSetPlan
from .storage import CommitUnconfirmed, ListableTaskStorage, TaskStorage
from .tasks import Task

__all__ = [
    "BaselineReusePlan",
    "BudgetPlan",
    "ChatMessage",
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
    "EvaluationDataset",
    "EvaluationPlan",
    "EvaluationPolicy",
    "EvaluationReport",
    "EvidenceSource",
    "ExecutionCancelled",
    "ExecutionControl",
    "ExecutionFailed",
    "GEPAConfig",
    "ImageContent",
    "InferenceSpec",
    "ListableTaskStorage",
    "ModelBudgetExhaustedError",
    "ModelCapabilities",
    "ModelGateway",
    "ModelGatewayError",
    "ModelRequest",
    "ModelRequestCancelled",
    "ModelResponse",
    "NumericRange",
    "ObserverConfig",
    "OptimizationPlan",
    "PredictionInput",
    "PredictionStatus",
    "Program",
    "ReviewDecision",
    "RuntimeConfig",
    "SampleSetPlan",
    "SpecContract",
    "SpecDefinition",
    "SprintEngine",
    "TargetSignal",
    "Task",
    "TaskStorage",
    "TextContent",
    "TokenUsage",
    "compare_reports",
    "diagnose_dataset",
    "validate_dataset",
]
