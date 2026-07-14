# =============================================================================
# agents/timeline_extraction_agent.py – Agent 2: Timeline Extraction Agent
#
# WHY THIS AGENT EXISTS:
#   Raw incident logs are inherently unstructured. They contain thousands of
#   lines mixing relevant events with irrelevant noise. Before any meaningful
#   analysis can occur, the logs must be transformed into a clean, structured,
#   chronological timeline of significant events.
#
#   This agent bridges the gap between raw log data and structured analysis.
#   Without it, the Root Cause Agent would receive unstructured text and have
#   to do its own parsing internally – mixing two responsibilities (parsing
#   and reasoning) into a single agent, which violates the Single Responsibility
#   Principle and reduces analysis quality.
#
# WHAT THIS AGENT DOES:
#   - Reads the raw incident input (text + logs) from state
#   - Uses context from Agent 1 (incident type, severity, service) to focus extraction
#   - Sends the log content to Gemini with the timeline extraction prompt
#   - Parses the response into a list of TimelineEvent TypedDicts
#   - Validates the parsed events for basic correctness
#   - Updates the shared state with the 'timeline' field
#
# HOW IT USES AGENT 1's OUTPUT:
#   The incident summary from Agent 1 is injected into the timeline extraction
#   prompt. This tells the model WHAT TYPE of events to look for, making
#   extraction more focused and accurate.
# =============================================================================

import json
import logging
from typing import Any

from core.gemini_client import get_gemini_client
from core.state import SentinelState, TimelineEvent
from prompts.timeline_extraction_prompt import build_timeline_extraction_prompt
from utils.json_parser import extract_json, safe_get

logger = logging.getLogger(__name__)

AGENT_NAME = "Timeline Extraction Agent"


def run_timeline_extraction_agent(state: SentinelState) -> dict[str, Any]:
    """
    LangGraph node function for the Timeline Extraction Agent.

    Extracts a clean, chronological list of significant events from the raw
    incident logs. Depends on the incident_summary from Agent 1 to provide
    context about what types of events are most relevant.

    Args:
        state: Current SentinelState. Must contain:
               - 'raw_incident_text' and/or 'raw_log_content'
               - 'incident_summary' (output from Agent 1)

    Returns:
        dict: Partial state update containing:
            - 'timeline': List of TimelineEvent TypedDicts (Agent 2 output)
            - 'processing_status': Updated agent status
            - 'completed_agents': Extended list
            - 'agent_outputs': Raw LLM response stored for debugging
            - 'error': Set if something went wrong

    Internal workflow:
        1. Read incident summary from Agent 1 for context
        2. Build combined input from raw text and log content
        3. Call Gemini with the timeline extraction prompt
        4. Parse JSON response and extract the 'timeline' array
        5. Validate and clean each timeline event
        6. Return partial state update with the timeline
    """
    logger.info(f"🚀 Starting {AGENT_NAME}")

    # ── Step 1: Read Agent 1 outputs from state ───────────────────────────────
    # The incident_summary populated by Agent 1 provides context for this agent.
    # If Agent 1 failed (incident_summary is None), we use safe defaults.
    incident_summary = state.get("incident_summary") or {}
    incident_type = incident_summary.get("incident_type", "Unknown Incident")
    severity = incident_summary.get("severity", "High")
    affected_service = incident_summary.get("affected_service", "Unknown Service")

    # ── Step 2: Build combined input ──────────────────────────────────────────
    raw_incident_text = state.get("raw_incident_text", "").strip()
    raw_log_content = state.get("raw_log_content", "").strip()
    file_name = state.get("file_name", "uploaded log")

    input_parts = []
    if raw_incident_text:
        input_parts.append(f"=== INCIDENT DESCRIPTION ===\n{raw_incident_text}\n=== END ===")
    if raw_log_content:
        input_parts.append(f"=== LOG FILE ({file_name}) ===\n{raw_log_content}\n=== END ===")

    if not input_parts:
        error_msg = f"{AGENT_NAME}: No input data available in state."
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    combined_input = "\n\n".join(input_parts)

    # ── Step 3: Build the prompt ───────────────────────────────────────────────
    # WHY INJECT INCIDENT CONTEXT:
    #   Telling the model the incident type (e.g., "Database Connection Timeout")
    #   helps it focus on database-related log entries rather than treating all
    #   log lines with equal weight.
    try:
        prompt = build_timeline_extraction_prompt(
            raw_input=combined_input,
            incident_type=incident_type,
            severity=severity,
            affected_service=affected_service,
        )
        logger.debug(f"{AGENT_NAME}: Prompt built ({len(prompt)} chars)")
    except Exception as e:
        error_msg = f"{AGENT_NAME}: Failed to build prompt – {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 4: Call Gemini ───────────────────────────────────────────────────
    try:
        client = get_gemini_client()
        raw_response = client.generate(prompt=prompt, agent_name=AGENT_NAME)
        logger.info(f"{AGENT_NAME}: Response received ({len(raw_response)} chars)")
    except Exception as e:
        error_msg = f"{AGENT_NAME}: Gemini API call failed – {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 5: Parse JSON response ───────────────────────────────────────────
    try:
        parsed = extract_json(
            raw_text=raw_response,
            expected_keys=["timeline"],
            context=AGENT_NAME,
        )
    except (ValueError, Exception) as e:
        error_msg = f"{AGENT_NAME}: JSON parsing failed – {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 6: Extract and validate timeline events ──────────────────────────
    raw_timeline = safe_get(parsed, "timeline", default=[], expected_type=list)

    # Ensure each event has all required fields with sensible defaults.
    # WHY VALIDATE: LLMs sometimes omit fields or use wrong types even when
    # the prompt specifies the exact schema. We normalize here so downstream
    # agents receive clean, consistent data.
    timeline: list[TimelineEvent] = []
    for i, event in enumerate(raw_timeline):
        if not isinstance(event, dict):
            logger.warning(f"{AGENT_NAME}: Event {i} is not a dict, skipping: {event}")
            continue

        clean_event: TimelineEvent = {
            "timestamp": safe_get(event, "timestamp", f"Event {i+1}"),
            "event": safe_get(event, "event", "Event description unavailable"),
            "source": safe_get(event, "source", "Unknown"),
            "severity": _normalize_severity(safe_get(event, "severity", "INFO")),
            "relevant": bool(event.get("relevant", True)),
        }
        timeline.append(clean_event)

    # Sort timeline by timestamp if possible (maintains chronological order)
    # WHY SORT AGAIN: Even though the prompt asks for chronological order,
    # the model sometimes makes minor ordering mistakes.
    try:
        from datetime import datetime
        def parse_ts(event_dict):
            ts = event_dict.get("timestamp", "")
            try:
                # Support standard ISO 8601 formatting, adjusting Z for backwards compatibility
                clean_ts = ts.replace('Z', '+00:00')
                return datetime.fromisoformat(clean_ts)
            except Exception:
                return ts

        timeline.sort(key=parse_ts)
        logger.info(f"✅ {AGENT_NAME}: Sorted {len(timeline)} timeline events chronologically.")
    except Exception as e:
        logger.warning(f"⚠️ {AGENT_NAME}: Failed to sort timeline events: {str(e)}")

    logger.info(
        f"✅ {AGENT_NAME} completed. "
        f"Events extracted: {len(timeline)} | "
        f"Relevant events: {sum(1 for e in timeline if e.get('relevant', True))}"
    )

    # Update shared state fields
    completed_agents = list(state.get("completed_agents", []))
    completed_agents.append(AGENT_NAME)

    agent_outputs = dict(state.get("agent_outputs", {}))
    agent_outputs[AGENT_NAME] = raw_response

    return {
        "timeline": timeline,
        "processing_status": f"✅ {AGENT_NAME} completed",
        "completed_agents": completed_agents,
        "agent_outputs": agent_outputs,
        "error": None,
    }


def _normalize_severity(severity: str) -> str:
    """
    Normalizes severity strings to a standard set of values.

    WHY THIS HELPER EXISTS:
        LLMs sometimes return severity values like "WARNING" instead of "WARN",
        or "FATAL" instead of "CRITICAL". This function normalizes all variants
        to a consistent set so the UI can apply consistent styling.

    Args:
        severity: Raw severity string from LLM output.

    Returns:
        str: One of: INFO, WARN, ERROR, CRITICAL
    """
    severity_upper = (severity or "INFO").strip().upper()

    normalization_map = {
        "WARNING": "WARN",
        "FATAL": "CRITICAL",
        "DEBUG": "INFO",
        "TRACE": "INFO",
        "SEVERE": "CRITICAL",
        "ALERT": "CRITICAL",
        "NOTICE": "INFO",
    }

    # Apply normalization mapping
    normalized = normalization_map.get(severity_upper, severity_upper)

    # Ensure it's one of our accepted values
    if normalized not in ("INFO", "WARN", "ERROR", "CRITICAL"):
        return "INFO"

    return normalized
