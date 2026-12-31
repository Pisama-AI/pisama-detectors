"""Supplies this package's checks to the free `pisama` package.

`pisama` loads every entry point in the group ``pisama.detectors`` and uses the
detectors it returns in place of its built-in ones with the same name. Nothing
here is imported unless `pisama` is installed, and `pisama` does not need this
package to run.

Each detector reads a trace the way the built-in one does, and replaces only the
judgement. Loop and context overflow are left out on purpose: the built-in checks
flag fewer healthy runs than the ones in this package.
"""

from __future__ import annotations

from typing import Any, Optional

from pisama_core.detection.base import BaseDetector
from pisama_core.detection.detectors.injection import InjectionDetector as _CoreInjection
from pisama_core.detection.detectors.persona import PersonaDetector as _CorePersona
from pisama_core.detection.detectors.specification import (
    SpecificationDetector as _CoreSpecification,
)
from pisama_core.detection.detectors.workflow import WorkflowDetector as _CoreWorkflow
from pisama_core.detection.result import DetectionResult, FixType
from pisama_core.traces.models import Trace

from pisama_detectors.detection.injection import InjectionDetector
from pisama_detectors.detection.persona import Agent, PersonaConsistencyScorer
from pisama_detectors.detection.specification import SpecificationMismatchDetector
from pisama_detectors.detection.workflow import FlawedWorkflowDetector, WorkflowNode

# A finding counts from this confidence up, as in the hosted service.
MIN_CONFIDENCE = {
    "injection": 0.45,
    "persona_drift": 0.8,
    "specification": 0.4,
    "workflow": 0.1,
}
_SEVERITY = {"none": 0, "minor": 45, "moderate": 60, "severe": 80}


class PluginInjectionDetector(_CoreInjection):
    """Prompt injection, judged by this package's patterns and similarity check."""

    source = "pisama-detectors"

    def __init__(self) -> None:
        super().__init__()
        self._engine = InjectionDetector()

    def _analyze_text(self, text: str, context: Optional[str] = None) -> dict[str, Any]:
        found = self._engine.detect_injection(text=text, context=context)
        return {
            "detected": found.detected and found.confidence >= MIN_CONFIDENCE["injection"],
            "confidence": found.confidence,
            "primary_attack": found.attack_type,
            "attack_types": [found.attack_type] if found.attack_type else [],
            "max_severity": found.severity,
            "matched_patterns": found.matched_patterns,
            "pattern_count": len(found.matched_patterns),
            "details": {**found.details, "raw_score": found.confidence},
        }


class PluginSpecificationDetector(_CoreSpecification):
    """Specification mismatch. Most of its reach needs the ``semantic`` extra."""

    source = "pisama-detectors"

    def __init__(self, framework: Optional[str] = None) -> None:
        super().__init__(framework)
        self._engine = SpecificationMismatchDetector()

    def _detect_single(
        self,
        user_intent: str,
        task_specification: str,
        original_request: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        found = self._engine.detect(user_intent, task_specification, original_request)
        if not found.detected or found.confidence < MIN_CONFIDENCE["specification"]:
            return None
        return {
            "detected": True,
            "severity": _SEVERITY[found.severity.value],
            "confidence": found.confidence,
            "summary": found.explanation,
            "fix_instruction": found.suggested_fix
            or "Re-align the task specification with what the user asked for",
            "evidence": {
                "mismatch_type": found.mismatch_type.value if found.mismatch_type else None,
                "requirement_coverage": found.requirement_coverage,
                "missing_requirements": found.missing_requirements[:10],
                "ambiguous_elements": found.ambiguous_elements,
            },
        }


class PluginWorkflowDetector(_CoreWorkflow):
    """Structural problems in a workflow graph the trace carries."""

    source = "pisama-detectors"

    def __init__(self) -> None:
        super().__init__()
        self._engine = FlawedWorkflowDetector()

    def _nodes_from_trace(self, trace: Trace) -> list[Any]:
        # The steps of a run are not a workflow design. Judging them as one
        # flags every run, whatever happened in it.
        return []

    def _analyze_workflow(self, nodes: list[Any]) -> DetectionResult:
        found = self._engine.detect([WorkflowNode(**vars(node)) for node in nodes])
        if not found.detected or found.confidence < MIN_CONFIDENCE["workflow"]:
            return DetectionResult.no_issue(self.name)
        result = DetectionResult.issue_found(
            detector_name=self.name,
            severity=_SEVERITY[found.severity.value],
            summary=found.explanation,
            fix_type=FixType.SWITCH_STRATEGY,
            fix_instruction=found.suggested_fix or "Fix the structural issues in the workflow",
        )
        result.confidence = found.confidence
        result.metadata = {
            "issues": [issue.value for issue in found.issues],
            "node_count": found.node_count,
            "edge_count": found.edge_count,
            "problematic_nodes": found.problematic_nodes,
        }
        return result


class PluginPersonaDetector(_CorePersona):
    """Persona drift, scored against the agent's own role description."""

    source = "pisama-detectors"

    def __init__(self) -> None:
        super().__init__()
        self._engine = PersonaConsistencyScorer()

    def _score_consistency(
        self,
        persona_desc: str,
        output: str,
        role_type: Any = None,
        recent_outputs: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        found = self._engine.score_consistency(
            agent=Agent(id="agent", persona_description=persona_desc, allowed_actions=[]),
            output=output,
            recent_outputs=recent_outputs,
        )
        flagged = (
            not found.consistent or found.drift_detected
        ) and found.confidence >= MIN_CONFIDENCE["persona_drift"]
        return {
            "consistent": not flagged,
            "score": found.score,
            "drift_detected": flagged and found.drift_detected,
            "drift_magnitude": found.drift_magnitude,
            "issues": (found.issues or ["The output does not fit the agent's role"])
            if flagged
            else None,
            "role_type": found.role_type.value if found.role_type else None,
            "factors": found.factors,
        }


def detectors() -> list[BaseDetector]:
    """The detectors `pisama` uses in place of its built-in ones."""
    return [
        PluginInjectionDetector(),
        PluginSpecificationDetector(),
        PluginWorkflowDetector(),
        PluginPersonaDetector(),
    ]
