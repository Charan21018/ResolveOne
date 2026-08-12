# =============================================================================
# agents/no_incident_agent.py – No-Incident Short-Circuit Node
#
# WHY THIS NODE EXISTS:
#   The Incident Intake Agent may determine that the uploaded log/description
#   shows no evidence of an actual incident (a clean, healthy log with no
#   errors). Running the remaining five agents in that case forces them to
#   manufacture a root cause and remediation plan for a problem that doesn't
#   exist — this node exists to stop that.
#
#   The workflow graph routes here via a conditional edge from the Incident
#   Intake Agent when incident_summary.incident_detected is False, instead of
#   continuing to Timeline Extraction. No Gemini call is needed here — the
#   Incident Intake Agent already explained why nothing was found, so this
#   node just formats that into the final report and the graph goes to END.
# =============================================================================

import logging
from typing import Any

from core.state import SentinelState

logger = logging.getLogger(__name__)

AGENT_NAME = "No Incident Detected"


def run_no_incident_agent(state: SentinelState) -> dict[str, Any]:
    """
    LangGraph node function for the no-incident short-circuit path.

    Args:
        state: Current SentinelState. Only 'incident_summary' (from Agent 1)
               is expected to be populated at this point.

    Returns:
        dict: Partial state update containing 'final_report',
              'processing_status', 'completed_agents', and 'error'.
    """
    incident_summary = state.get("incident_summary") or {}
    reason = incident_summary.get("no_incident_reason") or (
        "The provided log/description shows normal, healthy operation with no "
        "errors, failures, or anomalies."
    )
    file_name = state.get("file_name") or "the uploaded log"

    final_report = (
        f"# ✅ No Incident Detected\n\n"
        f"**Source**: {file_name}\n\n"
        f"## Summary\n{reason}\n\n"
        f"No root cause analysis or remediation steps were generated because "
        f"the analyzed data does not show evidence of a service-impacting incident."
    )

    logger.info(f"✅ {AGENT_NAME}: {reason}")

    completed_agents = list(state.get("completed_agents", []))
    completed_agents.append(AGENT_NAME)

    return {
        "final_report": final_report,
        "processing_status": "✅ Analysis Complete – No incident detected",
        "completed_agents": completed_agents,
        "error": None,
    }
