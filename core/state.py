# =============================================================================
# core/state.py – LangGraph Shared State Definition
#
# WHY THIS FILE EXISTS:
#   In LangGraph, a "state" is the central data structure that flows through
#   the entire multi-agent workflow. Every agent (node) reads from this state
#   and writes its outputs back into it. The state is the communication bus
#   that connects all agents together.
#
# KEY LANGGRAPH CONCEPT – TypedDict State:
#   LangGraph requires the state to be a TypedDict (or a Pydantic BaseModel).
#   TypedDict is chosen here because:
#     1. It's a standard Python type – no extra dependency
#     2. LangGraph can serialize/deserialize it efficiently
#     3. It provides type hints for IDE autocompletion
#     4. It's simpler than Pydantic for this use case (no validation needed)
#
# HOW THE STATE FLOWS:
#   START
#     └─► incident_intake_agent  → writes: incident_summary
#           └─► timeline_extraction_agent → writes: timeline
#                 └─► evidence_validation_agent → writes: evidence_assessment
#                       └─► root_cause_agent → writes: root_cause_analysis
#                             └─► recommendation_agent → writes: recommendations
#                                   └─► report_generation_agent → writes: final_report
#                                         └─► END
#
#   Each node RECEIVES the full state dict and RETURNS a partial dict with
#   only the fields it updated. LangGraph merges the partial update back
#   into the full state using a "reducer" strategy (default: last-write-wins).
#
# RESPONSIBILITIES:
#   - Define the complete schema of all fields that flow through the graph
#   - Provide TypedDicts for nested structures (IncidentSummary, TimelineEvent, etc.)
#   - Keep state definitions here so agents don't define their own types
# =============================================================================

from typing import Any, Optional
from typing_extensions import TypedDict


# =============================================================================
# Nested TypedDicts – Structured outputs from each agent
# =============================================================================

class IncidentSummary(TypedDict, total=False):
    """
    Output produced by the Incident Intake Agent (Agent 1).

    WHY TYPED:
        Forcing a structured output from the LLM ensures that downstream agents
        can reliably access fields like incident_type and severity without
        needing to parse free-form text. This is the core value of structured
        agent outputs in Agentic AI pipelines.

    Fields:
        incident_detected: Whether the input actually shows evidence of a real
            incident/problem. False means the log/description shows normal,
            healthy operation — the downstream agents are skipped in that case.
        no_incident_reason: Brief explanation of why no incident was found
            (only meaningful when incident_detected is False).
        incident_type: Classification of the incident (e.g., "Database Failure").
        severity: Impact level – Critical / High / Medium / Low.
        affected_service: The primary system or service experiencing the issue.
        business_impact: Human-readable description of how the business is affected.
        category: Technical category (e.g., "Infrastructure", "Application", "Security").
        incident_id: Auto-generated or extracted incident identifier.
        reported_at: Timestamp when the incident was first reported.
        raw_summary: The original incident description in plain text.
    """
    incident_detected: bool
    no_incident_reason: str
    incident_type: str
    severity: str
    affected_service: str
    business_impact: str
    category: str
    incident_id: str
    reported_at: str
    raw_summary: str


class TimelineEvent(TypedDict, total=False):
    """
    A single chronological event extracted from the incident log (Agent 2 output).

    WHY A LIST OF EVENTS:
        The Timeline Extraction Agent transforms raw, noisy log text into a
        structured list of meaningful events. This clean structure is then
        consumed by the Evidence Validation and Root Cause agents, which need
        to reason about specific events rather than raw log lines.

    Fields:
        timestamp: ISO-format or log-format timestamp of the event.
        event: Short description of what happened at this timestamp.
        source: Which system, service, or component generated this event.
        severity: Event-level severity (INFO, WARN, ERROR, CRITICAL).
        relevant: Whether this event is directly relevant to the incident.
    """
    timestamp: str
    event: str
    source: str
    severity: str
    relevant: bool


class EvidenceAssessment(TypedDict, total=False):
    """
    Output produced by the Evidence Validation Agent (Agent 3).

    WHY EVIDENCE VALIDATION EXISTS:
        Before performing root cause analysis, a real SRE (Site Reliability
        Engineer) would ask: "Do we have enough evidence to draw conclusions?"
        The Evidence Validation Agent mimics this judgment call. It prevents
        the Root Cause Agent from hallucinating confident conclusions when the
        logs are sparse or inconclusive.

    Fields:
        overall_confidence: Percentage (0-100) representing evidence completeness.
        supporting_evidence: List of specific log entries that support a conclusion.
        contradicting_evidence: Evidence that contradicts the leading hypothesis.
        missing_information: What additional data would strengthen the analysis.
        evidence_quality: Qualitative rating – Strong / Moderate / Weak / Insufficient.
        can_determine_root_cause: Boolean indicating if RCA is feasible.
        validation_notes: Free-form notes from the validation process.
    """
    overall_confidence: int
    supporting_evidence: list
    contradicting_evidence: list
    missing_information: list
    evidence_quality: str
    can_determine_root_cause: bool
    validation_notes: str


class RootCauseAnalysis(TypedDict, total=False):
    """
    Output produced by the Root Cause Analysis Agent (Agent 4).

    WHY THIS IS THE MOST CRITICAL AGENT:
        Root Cause Analysis is the highest-value output of any incident response
        workflow. It requires reasoning across multiple data sources simultaneously:
        the incident summary, the cleaned timeline, and the evidence assessment.
        This is why RCA is Agent 4 (not Agent 1) – it builds on every prior agent.

    Fields:
        primary_root_cause: The single most probable root cause explanation.
        confidence_score: Percentage confidence in the primary root cause (0-100).
        confidence_label: Human-readable confidence label (High/Medium/Low/Insufficient).
        alternative_causes: List of other possible but less likely root causes.
        reasoning_chain: Step-by-step explanation of how the conclusion was reached.
        contributing_factors: Environmental or systemic factors that contributed.
        evidence_used: Which specific evidence items supported this conclusion.
        insufficient_evidence: True if the agent cannot determine a root cause.
        insufficient_reason: Explanation of why evidence is insufficient (if applicable).
    """
    primary_root_cause: str
    confidence_score: int
    confidence_label: str
    alternative_causes: list
    reasoning_chain: list
    contributing_factors: list
    evidence_used: list
    insufficient_evidence: bool
    insufficient_reason: str


class Recommendations(TypedDict, total=False):
    """
    Output produced by the Recommendation Agent (Agent 5).

    WHY RECOMMENDATIONS ARE SEPARATED FROM RCA:
        Separating "what caused it" (RCA) from "what to do about it" (Recommendations)
        follows the Single Responsibility Principle. It also allows the Recommendation
        Agent to use a different reasoning strategy – focusing on actionability and
        prioritization rather than causal analysis.

    Fields:
        immediate_steps: Actions to take RIGHT NOW to resolve the incident.
        rollback_steps: Steps to safely rollback a bad deployment or change.
        preventive_measures: Long-term actions to prevent recurrence.
        monitoring_improvements: New alerts, dashboards, or SLOs to add.
        escalation_path: Who to contact if the immediate steps don't work.
        estimated_resolution_time: Rough estimate of time to resolve.
        operational_best_practices: General SRE/DevOps practices relevant to this incident.
        priority_order: Recommended order in which to execute the steps.
    """
    immediate_steps: list
    rollback_steps: list
    preventive_measures: list
    monitoring_improvements: list
    escalation_path: list
    estimated_resolution_time: str
    operational_best_practices: list
    priority_order: list


# =============================================================================
# Main LangGraph State – The central shared state object
# =============================================================================

class SentinelState(TypedDict, total=False):
    """
    The master shared state TypedDict for the SentinelAI LangGraph workflow.

    KEY LANGGRAPH CONCEPT – How State Works:
        LangGraph passes this state dict to every node (agent) in the graph.
        Each node:
          1. READS fields it needs from the incoming state
          2. PERFORMS its computation (calls Gemini, processes data)
          3. RETURNS a dict containing ONLY the fields it updated

        LangGraph then MERGES the returned partial dict back into the full
        state using a reducer. The default reducer is last-write-wins, meaning
        later agents can overwrite earlier agents' outputs (though this doesn't
        happen in our linear chain).

    WHY total=False:
        Setting total=False makes all keys optional in TypedDict. This is
        necessary because at the START of the workflow, only raw_incident_text
        and raw_log_content are populated. Other fields are None until their
        respective agents run. Without total=False, Python's type checker would
        complain about missing required keys.

    Fields:
        raw_incident_text: The original incident description text entered by the user.
        raw_log_content: The raw content of the uploaded log file (may be empty).
        incident_summary: Structured output from Agent 1 (Incident Intake).
        timeline: List of structured events from Agent 2 (Timeline Extraction).
        evidence_assessment: Structured output from Agent 3 (Evidence Validation).
        root_cause_analysis: Structured output from Agent 4 (Root Cause Analysis).
        recommendations: Structured output from Agent 5 (Recommendation).
        final_report: Markdown-formatted executive report from Agent 6 (Report Generation).
        processing_status: Current status message displayed in the Streamlit UI.
        error: Any error message that occurred during processing.
        agent_outputs: Raw LLM responses for debugging purposes.
    """

    # ── Input fields (populated before the graph starts) ─────────────────────
    raw_incident_text: str          # User-entered incident description
    raw_log_content: str            # Content from uploaded .txt file (may be "")
    file_name: str                  # Name of the uploaded file (for display)

    # ── Agent output fields (populated as agents execute) ────────────────────
    incident_summary: Optional[IncidentSummary]          # Agent 1 output
    timeline: Optional[list[TimelineEvent]]              # Agent 2 output
    evidence_assessment: Optional[EvidenceAssessment]    # Agent 3 output
    root_cause_analysis: Optional[RootCauseAnalysis]     # Agent 4 output
    recommendations: Optional[Recommendations]           # Agent 5 output
    final_report: Optional[str]                          # Agent 6 output (Markdown)

    # ── Orchestration metadata ────────────────────────────────────────────────
    processing_status: str          # Current agent name / status for UI display
    error: Optional[str]            # Error message if any agent fails
    completed_agents: list          # List of agent names that have completed
    agent_outputs: dict             # Raw LLM response strings for debug/logging


def create_initial_state(
    incident_text: str,
    log_content: str = "",
    file_name: str = ""
) -> SentinelState:
    """
    Factory function that creates a fresh, initialized SentinelState.

    WHY A FACTORY FUNCTION:
        Rather than constructing the TypedDict manually at multiple call sites
        (which would require repeating all the default values), this factory
        ensures every new workflow invocation starts with a consistent,
        fully-initialized state. This prevents KeyError exceptions when agents
        try to access fields that were never set.

    Args:
        incident_text: The incident description provided by the user.
        log_content: The text content of the uploaded log file.
        file_name: The name of the uploaded file, used for display purposes.

    Returns:
        SentinelState: A fully-initialized state dict ready to be passed
                       to the LangGraph workflow.

    Internal workflow:
        1. Set input fields from the provided arguments
        2. Initialize all agent output fields to None (not yet computed)
        3. Initialize orchestration metadata with sensible defaults
    """
    return SentinelState(
        # Input data
        raw_incident_text=incident_text,
        raw_log_content=log_content,
        file_name=file_name,

        # Agent outputs – None until each agent runs
        incident_summary=None,
        timeline=None,
        evidence_assessment=None,
        root_cause_analysis=None,
        recommendations=None,
        final_report=None,

        # Orchestration metadata
        processing_status="Initializing...",
        error=None,
        completed_agents=[],
        agent_outputs={},
    )
