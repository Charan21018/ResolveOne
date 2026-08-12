# =============================================================================
# agents/incident_intake_agent.py – Agent 1: Incident Intake Agent
#
# WHY THIS FILE EXISTS:
#   This file contains the first agent in the SentinelAI pipeline. It is a
#   LangGraph "node" function that processes raw incident input and classifies it.
#
# KEY LANGGRAPH CONCEPT – NODE FUNCTIONS:
#   In LangGraph, a "node" is just a Python function with a specific signature:
#
#       def node_function(state: StateType) -> dict:
#           # Read from state
#           # Do computation
#           # Return ONLY the fields that changed
#           return {"field_to_update": new_value}
#
#   The function takes the FULL state dict as input and returns a PARTIAL dict
#   containing only the fields it updated. LangGraph merges this partial dict
#   back into the full state automatically.
#
# WHY SINGLE RESPONSIBILITY:
#   The Incident Intake Agent does EXACTLY ONE THING: classify the incident.
#   It doesn't extract the timeline (Agent 2), validate evidence (Agent 3),
#   or generate recommendations (Agent 5). This separation makes each agent:
#     - Easier to test independently
#     - Easier to debug when something goes wrong
#     - Possible to replace or improve without affecting other agents
#     - Clearly explainable to stakeholders ("This agent classifies the incident")
#
# RESPONSIBILITIES:
#   - Read raw_incident_text and raw_log_content from state
#   - Build the incident intake prompt using prompts/incident_intake_prompt.py
#   - Call the Gemini API via the shared GeminiClient
#   - Parse the JSON response using utils/json_parser.py
#   - Update the shared state with the incident_summary field
#   - Handle errors gracefully by setting state.error
# =============================================================================

import json
import logging
from typing import Any

from core.gemini_client import get_gemini_client
from core.state import SentinelState, IncidentSummary
from prompts.incident_intake_prompt import build_incident_intake_prompt
from utils.json_parser import extract_json, safe_get

logger = logging.getLogger(__name__)

# The human-readable name of this agent, used in logging and UI status messages
AGENT_NAME = "Incident Intake Agent"


def run_incident_intake_agent(state: SentinelState) -> dict[str, Any]:
    """
    LangGraph node function for the Incident Intake Agent.

    This is the first agent in the SentinelAI pipeline. It reads the raw
    incident input, sends it to Gemini for classification, and returns
    a structured IncidentSummary that subsequent agents can build upon.

    LANGGRAPH NODE CONTRACT:
        - INPUT: Receives the full SentinelState dict
        - OUTPUT: Returns a PARTIAL dict with only the fields this agent updates
        - NEVER modifies the state directly – always returns a new dict

    Args:
        state: The current SentinelState containing raw_incident_text and
               raw_log_content from the initial state creation.

    Returns:
        dict: Partial state update containing:
            - 'incident_summary': The structured IncidentSummary TypedDict
            - 'processing_status': Updated status message
            - 'completed_agents': Updated list of completed agents
            - 'agent_outputs': Raw LLM response for debugging
            - 'error': Set to an error message if something went wrong

    Internal workflow:
        1. Extract input data from state
        2. Build the prompt with incident context
        3. Call Gemini API via the shared client
        4. Parse the JSON response
        5. Map parsed data to the IncidentSummary TypedDict
        6. Return the partial state update
    """
    logger.info(f"🚀 Starting {AGENT_NAME}")

    # ── Step 1: Extract inputs from the shared state ──────────────────────────
    # State fields may be None or empty strings – handle both cases.
    # We combine the incident text and log content into a single input string.
    raw_incident_text = state.get("raw_incident_text", "").strip()
    raw_log_content = state.get("raw_log_content", "").strip()

    # Build the combined input that will be sent to Gemini.
    # If both are present, include both. If only one, use that one.
    input_parts = []
    if raw_incident_text:
        input_parts.append(f"=== INCIDENT DESCRIPTION ===\n{raw_incident_text}\n=== END ===")
    if raw_log_content:
        file_name = state.get("file_name", "uploaded log")
        input_parts.append(
            f"=== LOG FILE ({file_name}) ===\n{raw_log_content}\n=== END ==="
        )

    # Validate that we have at least some input to work with
    if not input_parts:
        error_msg = (
            f"{AGENT_NAME}: No incident data found in state. "
            "Both raw_incident_text and raw_log_content are empty."
        )
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    combined_input = "\n\n".join(input_parts)

    # ── Step 2: Build the prompt ───────────────────────────────────────────────
    try:
        prompt = build_incident_intake_prompt(raw_input=combined_input)
        logger.debug(f"{AGENT_NAME}: Prompt built ({len(prompt)} chars)")
    except ValueError as e:
        error_msg = f"{AGENT_NAME}: Failed to build prompt – {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 3: Call the Gemini API ───────────────────────────────────────────
    # WHY get_gemini_client() HERE:
    #   We call get_gemini_client() instead of storing the client as a variable
    #   because get_gemini_client() returns the cached singleton. The first call
    #   initializes it; subsequent calls return the same object. This is
    #   dependency injection via a factory function – clean and testable.
    try:
        client = get_gemini_client()
        raw_response = client.generate(prompt=prompt, agent_name=AGENT_NAME)
        logger.info(f"{AGENT_NAME}: Gemini response received ({len(raw_response)} chars)")
    except Exception as e:
        error_msg = (
            f"{AGENT_NAME}: Gemini API call failed – {str(e)}. "
            "Please check your API key and network connection."
        )
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 4: Parse the JSON response ──────────────────────────────────────
    try:
        parsed = extract_json(
            raw_text=raw_response,
            expected_keys=["incident_type", "severity", "affected_service"],
            context=AGENT_NAME,
        )
        logger.debug(f"{AGENT_NAME}: JSON parsed successfully. Keys: {list(parsed.keys())}")
    except (ValueError, Exception) as e:
        error_msg = (
            f"{AGENT_NAME}: Failed to parse Gemini response as JSON – {str(e)}. "
            f"Response preview: {raw_response[:200]}"
        )
        logger.error(error_msg)
        return {"error": error_msg, "processing_status": f"❌ {AGENT_NAME} failed"}

    # ── Step 5: Map parsed data to IncidentSummary TypedDict ─────────────────
    # WHY USE safe_get INSTEAD OF DIRECT DICT ACCESS:
    #   LLM outputs can have missing keys even when prompted correctly.
    #   safe_get provides defaults so the application never crashes on a
    #   missing key. We always validate and sanitize LLM output.
    from datetime import datetime

    # WHY MANUAL BOOL COERCION (not safe_get's expected_type=bool):
    #   safe_get's type coercion does `bool(value)`, which turns the STRING
    #   "false" into True (any non-empty string is truthy). Since incident_detected
    #   gates whether the rest of the pipeline runs at all, we coerce explicitly
    #   instead of risking that trap. Default is True (assume a real incident)
    #   so ambiguous/missing values fail safe toward the old "always analyze"
    #   behavior rather than silently hiding a real incident.
    raw_incident_detected = parsed.get("incident_detected", True)
    if isinstance(raw_incident_detected, bool):
        incident_detected = raw_incident_detected
    elif isinstance(raw_incident_detected, str):
        incident_detected = raw_incident_detected.strip().lower() not in ("false", "no", "0", "")
    else:
        incident_detected = True

    incident_summary: IncidentSummary = {
        "incident_detected": incident_detected,
        "no_incident_reason": safe_get(parsed, "no_incident_reason", ""),
        "incident_type": safe_get(parsed, "incident_type", "Unknown Incident"),
        "severity": safe_get(parsed, "severity", "High"),
        "affected_service": safe_get(parsed, "affected_service", "Unknown Service"),
        "business_impact": safe_get(parsed, "business_impact", "Business impact assessment pending."),
        "category": safe_get(parsed, "category", "Unknown"),
        "incident_id": safe_get(
            parsed, "incident_id",
            f"INC-AUTO-{datetime.now().strftime('%Y%m%d')}-001"
        ),
        "reported_at": safe_get(
            parsed, "reported_at",
            datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ")
        ),
        "raw_summary": safe_get(parsed, "raw_summary", "Incident analysis in progress."),
    }

    logger.info(
        f"✅ {AGENT_NAME} completed. "
        f"Incident detected: {incident_detected} | "
        f"Type: {incident_summary['incident_type']} | "
        f"Severity: {incident_summary['severity']} | "
        f"Service: {incident_summary['affected_service']}"
    )

    # ── Step 6: Return the partial state update ───────────────────────────────
    # WHY ONLY RETURN CHANGED FIELDS:
    #   LangGraph merges partial updates back into the full state using a reducer.
    #   Returning only changed fields is more efficient and avoids accidentally
    #   overwriting other agents' outputs with stale data.
    #
    # WHY UPDATE completed_agents BY EXTENDING:
    #   We read the current list, extend it, and write it back. This builds
    #   a running history of which agents have completed, useful for UI display
    #   and debugging when the workflow is interrupted.
    completed_agents = list(state.get("completed_agents", []))
    completed_agents.append(AGENT_NAME)

    # Store raw LLM response for debugging (accessible from UI or logs)
    agent_outputs = dict(state.get("agent_outputs", {}))
    agent_outputs[AGENT_NAME] = raw_response

    return {
        "incident_summary": incident_summary,
        "processing_status": f"✅ {AGENT_NAME} completed",
        "completed_agents": completed_agents,
        "agent_outputs": agent_outputs,
        "error": None,  # Clear any previous error
    }
