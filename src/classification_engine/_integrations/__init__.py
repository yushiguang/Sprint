"""Internal DSPy / GEPA integration layer."""

from .callbacks import (
    ExecutionErrorTracker,
    GEPACallbackAdapter,
    GEPAStopAdapter,
    ModuleExecutionMonitor,
    SearchSnapshot,
    SearchStatistics,
    SearchStopCondition,
)
from .gepa import (
    GEPAMetricAdapter,
    GEPARunner,
    extract_gepa_result,
    guard_metric,
    search,
    validate_gepa_task,
)
from .reflection import (
    CLASSIFICATION_GUIDANCE,
    ClassificationInstructionProposer,
    ComponentSpec,
    ReflectionConfig,
    build_component_contract,
    build_component_specs,
    filter_reflective_records,
)

__all__ = [
    "CLASSIFICATION_GUIDANCE",
    "ClassificationInstructionProposer",
    "ComponentSpec",
    "ExecutionErrorTracker",
    "GEPACallbackAdapter",
    "GEPAMetricAdapter",
    "GEPARunner",
    "GEPAStopAdapter",
    "ModuleExecutionMonitor",
    "ReflectionConfig",
    "SearchSnapshot",
    "SearchStatistics",
    "SearchStopCondition",
    "build_component_contract",
    "build_component_specs",
    "extract_gepa_result",
    "filter_reflective_records",
    "guard_metric",
    "search",
    "validate_gepa_task",
]
