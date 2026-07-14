# =============================================================================
# agents/report_generation_agent.py – Agent 6: Report Generation Agent
#
# WHY THIS AGENT EXISTS:
#   The Report Generation Agent is the final synthesis step in the SentinelAI
#   pipeline. It transforms the structured outputs of all five previous agents
#   into a single, comprehensive, human-readable executive report.
#
# WHY A DEDICATED REPORT AGENT (not just template rendering):
#   A pure template-based approach would produce mechanical, rigid reports.
#   An LLM-generated report can:
#     1. Write narrative prose that flows naturally between sections
#     2. Make intelligent formatting decisions based on content
#     3. Generate contextual "lessons learned" that synthesize insights
#     4. Adapt the executive summary tone to the severity of the incident
#     5. Identify "next steps" that are specific to this incident's unique context
#
#   The report generation agent produces content that could pass as written by
#   a senior SRE, not just formatted data from previous agents.
#
# WHY MARKDOWN OUTPUT (not JSON like other agents):
#   The output of this agent is intended for HUMAN CONSUMPTION, not further
#   machine processing. Markdown is the ideal format for:
#     - GitHub issues and wikis
#     - JIRA/Confluence documentation
#     - Slack/Teams messages
#     - PDF generation (via pandoc)
#     - Email reports
#
# WHAT THIS AGENT DOES:
#   - Assembles the complete intelligence package from all prior agents
#   - Sends it to Gemini with the report generation prompt
#   - Receives the complete Markdown report
#   - Adds a standardized header using utils/report_formatter.py
#   - Returns the report as the 'final_report' field in state
# =============================================================================

import json
import logging
from typing import Any

from core.gemini_client import get_gemini_client
from core.state import SentinelState
from prompts.report_generation_prompt import build_report_generation_prompt
from utils.report_formatter import generate_report_header

logger = logging.getLogger(__name__)

AGENT_NAME = "Report Generation Agent"


def run_report_generation_agent(state: SentinelState) -> dict[str, Any]:
    """
    LangGraph node function for the Report Generation Agent.

    The final agent in the SentinelAI pipeline. Synthesizes all prior agent
    outputs into a professional, executive-quality Markdown incident report.

    Args:
        state: Current SentinelState containing outputs from all previous agents:
               - 'incident_summary' (Agent 1)
               - 'timeline' (Agent 2)
               - 'evidence_assessment' (Agent 3)
               - 'root_cause_analysis' (Agent 4)
               - 'recommendations' (Agent 5)

    Returns:
        dict: Partial state update containing:
            - 'final_report': Complete Markdown report string
            - 'processing_status': "Analysis complete" success message
            - 'completed_agents': Extended to include this agent
            - 'agent_outputs': Raw LLM response for debugging

    Internal workflow:
        1. Extract and format all prior agent outputs
        2. Build the report generation prompt with the complete package
        3. Call Gemini to generate the full Markdown report
        4. Post-process the report (add metadata, clean formatting)
        5. Return partial state update with the final report
    """
    logger.info(f"🚀 Starting {AGENT_NAME}")

    # ── Step 1: Extract all prior agent outputs ────────────────────────────────
    incident_summary = state.get("incident_summary") or {}
    timeline = state.get("timeline") or []
    evidence_assessment = state.get("evidence_assessment") or {}
    root_cause_analysis = state.get("root_cause_analysis") or {}
    recommendations = state.get("recommendations") or {}

    # ── Agent 1 fields ─────────────────────────────────────────────────────────
    incident_id = incident_summary.get("incident_id", "INC-UNKNOWN")
    incident_type = incident_summary.get("incident_type", "Unknown Incident")
    severity = incident_summary.get("severity", "High")
    affected_service = incident_summary.get("affected_service", "Unknown Service")
    business_impact = incident_summary.get("business_impact", "Impact unknown.")
    category = incident_summary.get("category", "Unknown")
    reported_at = incident_summary.get("reported_at", "Unknown")
    raw_summary = incident_summary.get("raw_summary", "No summary available.")

    # ── Agent 2 fields – serialize timeline to JSON ────────────────────────────
    try:
        # Include up to 20 events in the report for readability
        timeline_for_report = timeline[:20] if len(timeline) > 20 else timeline
        timeline_json = json.dumps(timeline_for_report, indent=2)
    except Exception:
        timeline_json = "[]"

    # ── Agent 3 fields ─────────────────────────────────────────────────────────
    evidence_quality = evidence_assessment.get("evidence_quality", "Moderate")
    evidence_confidence = evidence_assessment.get("overall_confidence", 50)
    validation_notes = evidence_assessment.get("validation_notes", "")
    missing_information = evidence_assessment.get("missing_information", [])
    missing_info_str = _format_list(missing_information, "No missing information identified.")

    # ── Agent 4 fields ─────────────────────────────────────────────────────────
    primary_root_cause = root_cause_analysis.get(
        "primary_root_cause", "Root cause not determined."
    )
    rca_confidence_score = root_cause_analysis.get("confidence_score", 50)
    rca_confidence_label = root_cause_analysis.get("confidence_label", "Medium")
    reasoning_chain = root_cause_analysis.get("reasoning_chain", [])
    contributing_factors = root_cause_analysis.get("contributing_factors", [])
    alternative_causes = root_cause_analysis.get("alternative_causes", [])
    insufficient_evidence = root_cause_analysis.get("insufficient_evidence", False)

    reasoning_chain_str = _format_numbered_list(reasoning_chain, "Reasoning chain not available.")
    contributing_factors_str = _format_list(contributing_factors, "None identified.")
    alternative_causes_str = _format_list(alternative_causes, "No alternative causes identified.")

    # ── Agent 5 fields ─────────────────────────────────────────────────────────
    immediate_steps = recommendations.get("immediate_steps", [])
    rollback_steps = recommendations.get("rollback_steps", [])
    preventive_measures = recommendations.get("preventive_measures", [])
    monitoring_improvements = recommendations.get("monitoring_improvements", [])
    estimated_resolution_time = recommendations.get("estimated_resolution_time", "Unknown")
    escalation_path = recommendations.get("escalation_path", [])
    operational_best_practices = recommendations.get("operational_best_practices", [])

    immediate_steps_str = _format_numbered_list(immediate_steps, "No immediate steps specified.")
    rollback_steps_str = _format_numbered_list(rollback_steps, "No rollback steps specified.")
    preventive_str = _format_list(preventive_measures, "No preventive measures specified.")
    monitoring_str = _format_list(monitoring_improvements, "No monitoring improvements specified.")
    escalation_str = _format_list(escalation_path, "Contact on-call team via PagerDuty.")
    practices_str = _format_list(operational_best_practices, "No practices specified.")

    # ── Step 2: Build the prompt ───────────────────────────────────────────────
    try:
        prompt = build_report_generation_prompt(
            # Agent 1
            incident_id=incident_id,
            incident_type=incident_type,
            severity=severity,
            affected_service=affected_service,
            business_impact=business_impact,
            category=category,
            reported_at=reported_at,
            raw_summary=raw_summary,
            # Agent 2
            timeline_json=timeline_json,
            # Agent 3
            evidence_quality=evidence_quality,
            evidence_confidence=evidence_confidence,
            validation_notes=validation_notes,
            missing_information=missing_info_str,
            # Agent 4
            primary_root_cause=primary_root_cause,
            rca_confidence_score=rca_confidence_score,
            rca_confidence_label=rca_confidence_label,
            reasoning_chain=reasoning_chain_str,
            contributing_factors=contributing_factors_str,
            alternative_causes=alternative_causes_str,
            insufficient_evidence=insufficient_evidence,
            # Agent 5
            immediate_steps=immediate_steps_str,
            rollback_steps=rollback_steps_str,
            preventive_measures=preventive_str,
            monitoring_improvements=monitoring_str,
            estimated_resolution_time=estimated_resolution_time,
            escalation_path=escalation_str,
            operational_best_practices=practices_str,
        )
        logger.debug(f"{AGENT_NAME}: Prompt built ({len(prompt)} chars)")
    except Exception as e:
        error_msg = f"{AGENT_NAME}: Failed to build prompt – {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 3: Call Gemini API ───────────────────────────────────────────────
    try:
        client = get_gemini_client()
        raw_response = client.generate(prompt=prompt, agent_name=AGENT_NAME)
        logger.info(f"{AGENT_NAME}: Report generated ({len(raw_response)} chars)")
    except Exception as e:
        error_msg = f"{AGENT_NAME}: Gemini API call failed – {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 4: Post-process the report ──────────────────────────────────────
    # The model generates the complete report directly. We clean it up slightly.
    final_report = _clean_report_output(raw_response)

    logger.info(f"✅ {AGENT_NAME} completed. Report length: {len(final_report)} chars")

    # ── Step 5: Return partial state update ───────────────────────────────────
    completed_agents = list(state.get("completed_agents", []))
    completed_agents.append(AGENT_NAME)

    agent_outputs = dict(state.get("agent_outputs", {}))
    agent_outputs[AGENT_NAME] = raw_response

    return {
        "final_report": final_report,
        "processing_status": "✅ Analysis Complete – All agents finished successfully",
        "completed_agents": completed_agents,
        "agent_outputs": agent_outputs,
        "error": None,
    }


def _format_list(items: list, empty_message: str = "None") -> str:
    """
    Formats a list as a bullet-point string for prompt injection.

    Args:
        items: List of strings to format.
        empty_message: Return value if the list is empty.

    Returns:
        str: Bullet-point formatted string.
    """
    if not items:
        return empty_message
    return "\n".join(f"• {str(item)}" for item in items if item)


def _format_numbered_list(items: list, empty_message: str = "None") -> str:
    """
    Formats a list as a numbered list string for prompt injection.

    Args:
        items: List of strings to format.
        empty_message: Return value if the list is empty.

    Returns:
        str: Numbered list formatted string.
    """
    if not items:
        return empty_message
    return "\n".join(f"{i}. {str(item)}" for i, item in enumerate(items, 1) if item)


def _clean_report_output(raw_text: str) -> str:
    """
    Cleans the LLM-generated report output for consistent presentation.

    WHY CLEANING IS NEEDED:
        The LLM sometimes adds preamble like "Here is the report:" before the
        actual Markdown. We strip these artifacts to ensure the report starts
        cleanly with the # title. We also remove any trailing fences the model
        might accidentally include.

    Args:
        raw_text: The raw Markdown string returned by Gemini.

    Returns:
        str: Cleaned Markdown report ready for display and download.
    """
    if not raw_text:
        return "# Report Generation Failed\n\nNo report content was generated."

    # Remove common preamble patterns the model might add
    preamble_phrases = [
        "Here is the incident report:",
        "Here's the incident report:",
        "Below is the report:",
        "Here is the generated report:",
        "Here is the complete report:",
    ]
    cleaned = raw_text.strip()
    for phrase in preamble_phrases:
        if cleaned.lower().startswith(phrase.lower()):
            cleaned = cleaned[len(phrase):].strip()

    # Remove wrapping code fences if the model accidentally added them
    if cleaned.startswith("```markdown"):
        cleaned = cleaned[len("```markdown"):].strip()
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:].strip()

    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()

    return cleaned
