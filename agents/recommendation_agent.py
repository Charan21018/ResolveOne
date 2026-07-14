# =============================================================================
# agents/recommendation_agent.py – Agent 5: Recommendation Agent
#
# WHY THIS AGENT EXISTS:
#   Root cause analysis answers "why" – but incident response requires "what
#   to do about it". The Recommendation Agent bridges this gap by transforming
#   the diagnostic findings from Agent 4 into an actionable remediation plan.
#
# WHY SEPARATE RCA FROM RECOMMENDATIONS:
#   1. DIFFERENT REASONING MODES: RCA requires inductive reasoning (evidence →
#      cause). Recommendations require deductive reasoning (cause → actions).
#      These are different cognitive tasks that benefit from separate prompts
#      with different instructions and different context.
#
#   2. INDEPENDENT IMPROVEMENT: If the recommendation quality is poor, we
#      can improve the recommendation prompt without touching the RCA agent.
#      If the RCA is poor, we can improve the RCA agent without affecting
#      the recommendation format.
#
#   3. FUTURE EXTENSIBILITY: A future version could have multiple Recommendation
#      agents (one for each category: database, deployment, network, etc.)
#      and route to the appropriate one based on the incident category.
#      This is only possible if recommendations are a separate agent.
#
# WHAT THIS AGENT DOES:
#   - Reads root cause findings (Agent 4) and incident summary (Agent 1)
#   - Builds a remediation-focused prompt with the diagnosed cause
#   - Calls Gemini to generate tiered, actionable recommendations
#   - Parses response into the Recommendations TypedDict
#   - Updates shared state with the 'recommendations' field
# =============================================================================

import json
import logging
from typing import Any

from core.gemini_client import get_gemini_client
from core.state import SentinelState, Recommendations
from prompts.recommendation_prompt import build_recommendation_prompt
from utils.json_parser import extract_json, safe_get

logger = logging.getLogger(__name__)

AGENT_NAME = "Recommendation Agent"


def run_recommendation_agent(state: SentinelState) -> dict[str, Any]:
    """
    LangGraph node function for the Recommendation Agent.

    Generates a tiered, actionable remediation plan based on the root cause
    identified by Agent 4. Produces recommendations across five categories:
    immediate, rollback, preventive, monitoring, and best practices.

    Args:
        state: Current SentinelState containing:
               - 'incident_summary' (Agent 1 output)
               - 'timeline' (Agent 2 output, for context)
               - 'root_cause_analysis' (Agent 4 output)

    Returns:
        dict: Partial state update containing:
            - 'recommendations': Recommendations TypedDict
            - 'processing_status': Updated status message
            - 'completed_agents': Extended list
            - 'agent_outputs': Raw LLM response for debugging

    Internal workflow:
        1. Extract incident classification from Agent 1
        2. Extract root cause findings from Agent 4
        3. Build a timeline summary from Agent 2's output
        4. Construct the recommendation prompt
        5. Call Gemini API
        6. Parse and normalize the response
        7. Return partial state update
    """
    logger.info(f"🚀 Starting {AGENT_NAME}")

    # ── Step 1: Read prior agent outputs ──────────────────────────────────────
    incident_summary = state.get("incident_summary") or {}
    timeline = state.get("timeline") or []
    root_cause_analysis = state.get("root_cause_analysis") or {}

    # Agent 1 fields
    incident_type = incident_summary.get("incident_type", "Unknown Incident")
    severity = incident_summary.get("severity", "High")
    affected_service = incident_summary.get("affected_service", "Unknown Service")
    category = incident_summary.get("category", "Unknown")
    business_impact = incident_summary.get("business_impact", "Impact unknown.")

    # Agent 4 fields
    primary_root_cause = root_cause_analysis.get(
        "primary_root_cause", "Root cause not yet determined."
    )
    confidence_score = root_cause_analysis.get("confidence_score", 50)
    confidence_label = root_cause_analysis.get("confidence_label", "Medium")
    contributing_factors = root_cause_analysis.get("contributing_factors", [])

    # ── Step 2: Build contributing factors string for prompt ──────────────────
    contributing_factors_str = (
        "\n".join(f"• {factor}" for factor in contributing_factors if factor)
        if contributing_factors
        else "No contributing factors identified."
    )

    # ── Step 3: Build a timeline summary for the prompt ───────────────────────
    # WHY SUMMARY NOT FULL TIMELINE:
    #   By Agent 5, we don't need the full detailed timeline. A brief summary
    #   of the first few critical events provides sufficient context for
    #   generating relevant recommendations without inflating the prompt size.
    timeline_summary_events = []
    error_events = [e for e in timeline if e.get("severity") in ("ERROR", "CRITICAL")]
    summary_events = error_events[:5] if error_events else timeline[:5]

    for event in summary_events:
        timeline_summary_events.append(
            f"• [{event.get('timestamp', 'N/A')}] {event.get('source', 'System')}: "
            f"{event.get('event', 'Event description unavailable')}"
        )

    timeline_summary = (
        "\n".join(timeline_summary_events)
        if timeline_summary_events
        else "No timeline events available."
    )

    # ── Step 4: Build the prompt ───────────────────────────────────────────────
    try:
        prompt = build_recommendation_prompt(
            incident_type=incident_type,
            severity=severity,
            affected_service=affected_service,
            category=category,
            business_impact=business_impact,
            primary_root_cause=primary_root_cause,
            confidence_score=confidence_score,
            confidence_label=confidence_label,
            contributing_factors=contributing_factors_str,
            timeline_summary=timeline_summary,
        )
        logger.debug(f"{AGENT_NAME}: Prompt built ({len(prompt)} chars)")
    except Exception as e:
        error_msg = f"{AGENT_NAME}: Failed to build prompt – {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 5: Call Gemini API ───────────────────────────────────────────────
    try:
        client = get_gemini_client()
        raw_response = client.generate(prompt=prompt, agent_name=AGENT_NAME)
        logger.info(f"{AGENT_NAME}: Response received ({len(raw_response)} chars)")
    except Exception as e:
        error_msg = f"{AGENT_NAME}: Gemini API call failed – {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 6: Parse JSON response ───────────────────────────────────────────
    try:
        parsed = extract_json(
            raw_text=raw_response,
            expected_keys=["immediate_steps", "preventive_measures"],
            context=AGENT_NAME,
        )
    except (ValueError, Exception) as e:
        error_msg = f"{AGENT_NAME}: JSON parsing failed – {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 7: Map to Recommendations TypedDict ──────────────────────────────
    # WHY NORMALIZE EACH FIELD:
    #   The LLM might return lists with nested dicts, strings, or None.
    #   We normalize everything to flat lists of strings, which is what
    #   the UI and report generation agent expect.
    recommendations: Recommendations = {
        "immediate_steps": _ensure_string_list(
            safe_get(parsed, "immediate_steps", default=[], expected_type=list)
        ),
        "rollback_steps": _ensure_string_list(
            safe_get(parsed, "rollback_steps", default=[], expected_type=list)
        ),
        "preventive_measures": _ensure_string_list(
            safe_get(parsed, "preventive_measures", default=[], expected_type=list)
        ),
        "monitoring_improvements": _ensure_string_list(
            safe_get(parsed, "monitoring_improvements", default=[], expected_type=list)
        ),
        "escalation_path": _ensure_string_list(
            safe_get(parsed, "escalation_path", default=[], expected_type=list)
        ),
        "estimated_resolution_time": safe_get(
            parsed, "estimated_resolution_time", "30-60 minutes"
        ),
        "operational_best_practices": _ensure_string_list(
            safe_get(parsed, "operational_best_practices", default=[], expected_type=list)
        ),
        "priority_order": _ensure_string_list(
            safe_get(parsed, "priority_order", default=[], expected_type=list)
        ),
    }

    immediate_count = len(recommendations["immediate_steps"])
    preventive_count = len(recommendations["preventive_measures"])
    logger.info(
        f"✅ {AGENT_NAME} completed. "
        f"Immediate steps: {immediate_count} | "
        f"Preventive measures: {preventive_count}"
    )

    # ── Step 8: Return partial state update ───────────────────────────────────
    completed_agents = list(state.get("completed_agents", []))
    completed_agents.append(AGENT_NAME)

    agent_outputs = dict(state.get("agent_outputs", {}))
    agent_outputs[AGENT_NAME] = raw_response

    return {
        "recommendations": recommendations,
        "processing_status": f"✅ {AGENT_NAME} completed",
        "completed_agents": completed_agents,
        "agent_outputs": agent_outputs,
        "error": None,
    }


def _ensure_string_list(items: list) -> list[str]:
    """
    Ensures all items in a list are strings.

    WHY THIS EXISTS:
        LLMs occasionally return list items as nested dicts or non-string types.
        This helper flattens them to strings so all downstream code can safely
        iterate and display the list items.

    Args:
        items: A list that may contain strings, dicts, or other types.

    Returns:
        list[str]: All items converted to strings, None/empty items removed.
    """
    result = []
    for item in items:
        if isinstance(item, str) and item.strip():
            result.append(item.strip())
        elif isinstance(item, dict):
            # Try to extract a meaningful string from common dict patterns
            for key in ("step", "action", "measure", "description", "text", "recommendation"):
                if key in item and isinstance(item[key], str):
                    result.append(item[key].strip())
                    break
            else:
                # Fall back to JSON string representation
                import json
                result.append(json.dumps(item))
        elif item is not None:
            result.append(str(item).strip())
    return result
