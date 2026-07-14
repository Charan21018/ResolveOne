# =============================================================================
# agents/evidence_validation_agent.py – Agent 3: Evidence Validation Agent
#
# WHY THIS AGENT EXISTS:
#   This agent embodies one of the most important principles in Agentic AI
#   design: METACOGNITION. Rather than blindly proceeding to root cause analysis
#   with whatever evidence is available, SentinelAI pauses to evaluate whether
#   the evidence is actually sufficient to support a conclusion.
#
#   This mirrors real SRE practice: a skilled engineer reviews the available
#   logs and asks "Do I have enough information to diagnose this?" before
#   drawing conclusions. This agent automates that judgment.
#
# WHY THIS PREVENTS HALLUCINATION:
#   Without evidence validation, the Root Cause Agent would receive sparse
#   or ambiguous logs and still produce a confident-sounding root cause because
#   LLMs are trained to be helpful and complete. The evidence validation creates
#   an explicit "gate" – if the evidence is insufficient, the Root Cause Agent
#   is instructed to acknowledge that rather than fabricate confidence.
#
# WHAT THIS AGENT DOES:
#   - Reads the timeline from Agent 2 and incident summary from Agent 1
#   - Evaluates the quality and completeness of the evidence
#   - Identifies what IS known and what IS MISSING
#   - Produces a confidence score and quality assessment
#   - Sets the can_determine_root_cause flag used by Agent 4
# =============================================================================

import json
import logging
from typing import Any

from core.gemini_client import get_gemini_client
from core.state import SentinelState, EvidenceAssessment
from prompts.evidence_validation_prompt import build_evidence_validation_prompt
from utils.json_parser import extract_json, safe_get

logger = logging.getLogger(__name__)

AGENT_NAME = "Evidence Validation Agent"


def run_evidence_validation_agent(state: SentinelState) -> dict[str, Any]:
    """
    LangGraph node function for the Evidence Validation Agent.

    Evaluates the quality and completeness of the extracted timeline as
    evidence for root cause analysis. Acts as a quality gate before the
    Root Cause Analysis Agent runs.

    Args:
        state: Current SentinelState containing:
               - 'incident_summary' from Agent 1
               - 'timeline' from Agent 2
               - Raw incident input data

    Returns:
        dict: Partial state update containing:
            - 'evidence_assessment': EvidenceAssessment TypedDict with quality metrics
            - 'processing_status': Updated status
            - 'completed_agents': Extended list
            - 'agent_outputs': Raw LLM response
            - 'error': Set if something failed

    Internal workflow:
        1. Read incident summary (Agent 1) and timeline (Agent 2) from state
        2. Serialize the timeline to JSON for the prompt
        3. Build the evidence validation prompt with all context
        4. Call Gemini API
        5. Parse response and map to EvidenceAssessment TypedDict
        6. Return partial state update
    """
    logger.info(f"🚀 Starting {AGENT_NAME}")

    # ── Step 1: Read prior agent outputs ──────────────────────────────────────
    incident_summary = state.get("incident_summary") or {}
    incident_type = incident_summary.get("incident_type", "Unknown Incident")
    severity = incident_summary.get("severity", "High")
    affected_service = incident_summary.get("affected_service", "Unknown Service")
    business_impact = incident_summary.get("business_impact", "Business impact unknown.")

    timeline = state.get("timeline") or []

    # ── Step 2: Serialize timeline to JSON string for the prompt ──────────────
    # WHY SERIALIZE TO JSON STRING:
    #   We need to embed the timeline in a text prompt. JSON serialization
    #   is the most structured and parseable format for the model to reason about.
    try:
        timeline_json = json.dumps(timeline, indent=2)
    except Exception as e:
        logger.warning(f"{AGENT_NAME}: Failed to serialize timeline: {e}. Using empty list.")
        timeline_json = "[]"

    # ── Step 3: Build combined raw input reference ────────────────────────────
    raw_incident_text = state.get("raw_incident_text", "").strip()
    raw_log_content = state.get("raw_log_content", "").strip()
    file_name = state.get("file_name", "")

    input_parts = []
    if raw_incident_text:
        input_parts.append(f"=== INCIDENT DESCRIPTION ===\n{raw_incident_text}")
    if raw_log_content:
        input_parts.append(f"=== LOG ({file_name}) ===\n{raw_log_content[:3000]}...")  # Truncate for context

    raw_input_ref = "\n\n".join(input_parts) if input_parts else "No raw input available."

    # ── Step 4: Build the prompt ───────────────────────────────────────────────
    try:
        prompt = build_evidence_validation_prompt(
            raw_input=raw_input_ref,
            incident_type=incident_type,
            severity=severity,
            affected_service=affected_service,
            business_impact=business_impact,
            timeline_json=timeline_json,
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
            expected_keys=["overall_confidence", "evidence_quality"],
            context=AGENT_NAME,
        )
    except (ValueError, Exception) as e:
        error_msg = f"{AGENT_NAME}: JSON parsing failed – {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 7: Map to EvidenceAssessment TypedDict ───────────────────────────
    # Extract nested objects safely – the LLM might return these as dicts
    supporting_evidence_raw = safe_get(parsed, "supporting_evidence", default=[], expected_type=list)
    contradicting_evidence_raw = safe_get(parsed, "contradicting_evidence", default=[], expected_type=list)

    # Normalize evidence items – convert nested dicts to strings for easier downstream use
    supporting_evidence = _normalize_evidence_list(supporting_evidence_raw)
    contradicting_evidence = _normalize_evidence_list(contradicting_evidence_raw)

    evidence_assessment: EvidenceAssessment = {
        "overall_confidence": safe_get(parsed, "overall_confidence", default=50, expected_type=int),
        "evidence_quality": safe_get(parsed, "evidence_quality", "Moderate"),
        "can_determine_root_cause": bool(parsed.get("can_determine_root_cause", True)),
        "supporting_evidence": supporting_evidence,
        "contradicting_evidence": contradicting_evidence,
        "missing_information": safe_get(parsed, "missing_information", default=[], expected_type=list),
        "validation_notes": safe_get(parsed, "validation_notes", "Evidence validation completed."),
    }

    logger.info(
        f"✅ {AGENT_NAME} completed. "
        f"Quality: {evidence_assessment['evidence_quality']} | "
        f"Confidence: {evidence_assessment['overall_confidence']}% | "
        f"Can determine RCA: {evidence_assessment['can_determine_root_cause']}"
    )

    # ── Step 8: Return partial state update ───────────────────────────────────
    completed_agents = list(state.get("completed_agents", []))
    completed_agents.append(AGENT_NAME)

    agent_outputs = dict(state.get("agent_outputs", {}))
    agent_outputs[AGENT_NAME] = raw_response

    return {
        "evidence_assessment": evidence_assessment,
        "processing_status": f"✅ {AGENT_NAME} completed",
        "completed_agents": completed_agents,
        "agent_outputs": agent_outputs,
        "error": None,
    }


def _normalize_evidence_list(evidence_list: list) -> list:
    """
    Normalizes a list of evidence items to a list of strings.

    WHY THIS HELPER EXISTS:
        The LLM may return evidence items as either strings or dicts with fields
        like {"event_timestamp": "...", "evidence_item": "...", "significance": "..."}.
        We normalize both formats to readable strings for consistent downstream use.

    Args:
        evidence_list: List of evidence items (may be strings or dicts).

    Returns:
        list[str]: Normalized list of string descriptions.
    """
    normalized = []
    for item in evidence_list:
        if isinstance(item, str):
            normalized.append(item)
        elif isinstance(item, dict):
            # Try to construct a readable string from the dict fields
            parts = []
            if "event_timestamp" in item:
                parts.append(f"[{item['event_timestamp']}]")
            if "evidence_item" in item:
                parts.append(item["evidence_item"])
            elif "event" in item:
                parts.append(item["event"])
            if "significance" in item:
                parts.append(f"– {item['significance']}")
            elif "concern" in item:
                parts.append(f"– {item['concern']}")

            if parts:
                normalized.append(" ".join(parts))
        # Skip None or empty items
    return normalized
