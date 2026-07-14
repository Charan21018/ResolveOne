# =============================================================================
# agents/root_cause_agent.py – Agent 4: Root Cause Analysis Agent
#
# WHY THIS IS THE MOST IMPORTANT AGENT:
#   The Root Cause Analysis Agent is the reasoning engine at the heart of
#   SentinelAI. It performs the highest-value cognitive task in any incident
#   response workflow: answering the question "What caused this incident?"
#
#   This agent receives the full intelligence package from all previous agents:
#   - Incident classification (Agent 1)
#   - Cleaned timeline (Agent 2)
#   - Evidence quality assessment (Agent 3)
#
#   It synthesizes all of this into a single, reasoned conclusion with a
#   confidence score, reasoning chain, and alternative hypotheses.
#
# WHY AGENT 4 (NOT AGENT 1):
#   A common mistake in naive LLM applications is asking the model to diagnose
#   the root cause immediately from raw logs. This produces poor results because:
#     1. The model must simultaneously parse, clean, classify, and analyze
#     2. Context window attention is diluted across too many tasks
#     3. There's no evidence quality gate preventing hallucinated conclusions
#
#   By making RCA Agent 4, it receives structured, pre-processed inputs from
#   three specialized prior agents. Each prior agent narrows the problem space,
#   so the RCA agent can focus entirely on reasoning.
#
# HALLUCINATION PREVENTION:
#   The evidence_assessment from Agent 3 includes a 'can_determine_root_cause'
#   flag. If this is False, the RCA prompt explicitly instructs the model to
#   acknowledge insufficient evidence rather than fabricating a conclusion.
#   This is the most important hallucination prevention mechanism in SentinelAI.
# =============================================================================

import json
import logging
from typing import Any

from core.gemini_client import get_gemini_client
from core.state import SentinelState, RootCauseAnalysis
from prompts.root_cause_prompt import build_root_cause_prompt
from utils.json_parser import extract_json, safe_get

logger = logging.getLogger(__name__)

AGENT_NAME = "Root Cause Analysis Agent"


def run_root_cause_agent(state: SentinelState) -> dict[str, Any]:
    """
    LangGraph node function for the Root Cause Analysis Agent.

    The reasoning engine of SentinelAI. Synthesizes all prior agent outputs
    to identify the most probable root cause with a confidence score and
    structured reasoning chain.

    Args:
        state: Current SentinelState containing:
               - 'incident_summary' (Agent 1 output)
               - 'timeline' (Agent 2 output)
               - 'evidence_assessment' (Agent 3 output)

    Returns:
        dict: Partial state update containing:
            - 'root_cause_analysis': RootCauseAnalysis TypedDict
            - 'processing_status': Updated status
            - 'completed_agents': Extended list
            - 'agent_outputs': Raw LLM response for debugging

    Internal workflow:
        1. Extract and format all prior agent outputs for the prompt
        2. Build the RCA prompt with the complete intelligence package
        3. Call Gemini with the reasoning-focused prompt
        4. Parse and validate the JSON response
        5. Map to RootCauseAnalysis TypedDict with appropriate defaults
        6. Return partial state update
    """
    logger.info(f"🚀 Starting {AGENT_NAME}")

    # ── Step 1: Read all prior agent outputs ──────────────────────────────────
    incident_summary = state.get("incident_summary") or {}
    timeline = state.get("timeline") or []
    evidence_assessment = state.get("evidence_assessment") or {}

    # Extract fields from Agent 1 output
    incident_type = incident_summary.get("incident_type", "Unknown Incident")
    severity = incident_summary.get("severity", "High")
    affected_service = incident_summary.get("affected_service", "Unknown Service")
    business_impact = incident_summary.get("business_impact", "Impact unknown.")
    category = incident_summary.get("category", "Unknown")
    raw_summary = incident_summary.get("raw_summary", "No summary available.")

    # Extract fields from Agent 3 output
    evidence_quality = evidence_assessment.get("evidence_quality", "Moderate")
    evidence_confidence = evidence_assessment.get("overall_confidence", 50)
    can_determine_root_cause = evidence_assessment.get("can_determine_root_cause", True)
    validation_notes = evidence_assessment.get("validation_notes", "")
    missing_information = evidence_assessment.get("missing_information", [])
    supporting_evidence = evidence_assessment.get("supporting_evidence", [])

    # ── Step 2: Format evidence for the prompt ────────────────────────────────
    # Convert lists to bullet point strings for readable prompt injection
    supporting_evidence_str = _format_list_for_prompt(
        supporting_evidence, "No supporting evidence available."
    )
    missing_information_str = _format_list_for_prompt(
        missing_information, "No missing information identified."
    )

    # ── Step 3: Serialize timeline to JSON for the prompt ─────────────────────
    try:
        # Only include the top 15 most relevant events to keep prompt focused
        relevant_events = [e for e in timeline if e.get("relevant", True)]
        timeline_subset = relevant_events[:15] if len(relevant_events) > 15 else relevant_events
        if not timeline_subset:
            timeline_subset = timeline[:15]  # Fall back to all events if none marked relevant
        timeline_json = json.dumps(timeline_subset, indent=2)
    except Exception:
        timeline_json = json.dumps(timeline[:10], indent=2) if timeline else "[]"

    # ── Step 4: Build the prompt ───────────────────────────────────────────────
    try:
        prompt = build_root_cause_prompt(
            incident_type=incident_type,
            severity=severity,
            affected_service=affected_service,
            business_impact=business_impact,
            category=category,
            raw_summary=raw_summary,
            evidence_quality=evidence_quality,
            evidence_confidence=evidence_confidence,
            can_determine_root_cause=can_determine_root_cause,
            validation_notes=validation_notes,
            supporting_evidence=supporting_evidence_str,
            missing_information=missing_information_str,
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
            expected_keys=["primary_root_cause", "confidence_score"],
            context=AGENT_NAME,
        )
    except (ValueError, Exception) as e:
        error_msg = f"{AGENT_NAME}: JSON parsing failed – {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 7: Map to RootCauseAnalysis TypedDict ────────────────────────────
    confidence_score = safe_get(parsed, "confidence_score", default=50, expected_type=int)
    # Clamp confidence to valid range [0, 100]
    confidence_score = max(0, min(100, confidence_score))

    # Derive confidence label from score if not provided by the model
    confidence_label = safe_get(parsed, "confidence_label", None)
    if not confidence_label:
        confidence_label = _score_to_label(confidence_score)

    root_cause_analysis: RootCauseAnalysis = {
        "primary_root_cause": safe_get(
            parsed, "primary_root_cause",
            "Root cause could not be determined from available evidence."
        ),
        "confidence_score": confidence_score,
        "confidence_label": confidence_label,
        "reasoning_chain": safe_get(parsed, "reasoning_chain", default=[], expected_type=list),
        "evidence_used": safe_get(parsed, "evidence_used", default=[], expected_type=list),
        "alternative_causes": _normalize_alternative_causes(
            safe_get(parsed, "alternative_causes", default=[], expected_type=list)
        ),
        "contributing_factors": safe_get(
            parsed, "contributing_factors", default=[], expected_type=list
        ),
        "insufficient_evidence": bool(parsed.get("insufficient_evidence", False)),
        "insufficient_reason": safe_get(parsed, "insufficient_reason", ""),
    }

    logger.info(
        f"✅ {AGENT_NAME} completed. "
        f"Root cause: {root_cause_analysis['primary_root_cause'][:80]}... | "
        f"Confidence: {root_cause_analysis['confidence_score']}% "
        f"({root_cause_analysis['confidence_label']})"
    )

    # ── Step 8: Return partial state update ───────────────────────────────────
    completed_agents = list(state.get("completed_agents", []))
    completed_agents.append(AGENT_NAME)

    agent_outputs = dict(state.get("agent_outputs", {}))
    agent_outputs[AGENT_NAME] = raw_response

    return {
        "root_cause_analysis": root_cause_analysis,
        "processing_status": f"✅ {AGENT_NAME} completed",
        "completed_agents": completed_agents,
        "agent_outputs": agent_outputs,
        "error": None,
    }


def _format_list_for_prompt(items: list, empty_message: str = "None") -> str:
    """
    Formats a list of items as a bullet-point string for prompt injection.

    Args:
        items: List of strings to format.
        empty_message: Message to return if the list is empty.

    Returns:
        str: Bullet-point formatted string or empty_message.
    """
    if not items:
        return empty_message
    return "\n".join(f"• {item}" for item in items if item)


def _score_to_label(score: int) -> str:
    """
    Converts a numeric confidence score to a human-readable label.

    Args:
        score: Integer confidence score from 0 to 100.

    Returns:
        str: One of: High, Medium, Low, Insufficient
    """
    if score >= 75:
        return "High"
    elif score >= 50:
        return "Medium"
    elif score >= 25:
        return "Low"
    else:
        return "Insufficient"


def _normalize_alternative_causes(causes: list) -> list:
    """
    Normalizes alternative causes from the LLM response to a consistent format.

    The LLM may return alternative causes as either:
    - Strings: "Network connectivity issue between services"
    - Dicts: {"cause": "...", "likelihood": "Low", "why_less_likely": "..."}

    We normalize both to strings for simpler downstream rendering.

    Args:
        causes: List of alternative cause items (strings or dicts).

    Returns:
        list[str]: Normalized list of string descriptions.
    """
    normalized = []
    for cause in causes:
        if isinstance(cause, str):
            normalized.append(cause)
        elif isinstance(cause, dict):
            cause_text = cause.get("cause", "")
            likelihood = cause.get("likelihood", "")
            why_less = cause.get("why_less_likely", "")
            if cause_text:
                parts = [cause_text]
                if likelihood:
                    parts.append(f"(Likelihood: {likelihood})")
                if why_less:
                    parts.append(f"— {why_less}")
                normalized.append(" ".join(parts))
    return normalized
