# =============================================================================
# workflow/graph.py – LangGraph StateGraph Construction and Execution
#
# WHY THIS FILE EXISTS:
#   This is the orchestration layer of SentinelAI – the file that transforms
#   six independent agent functions into a coordinated, stateful multi-agent
#   workflow using LangGraph.
#
# KEY LANGGRAPH CONCEPTS EXPLAINED HERE:
#
#   1. StateGraph: A directed graph where each node is a function that reads
#      from and writes to a shared state object. Unlike a simple sequence of
#      function calls, the StateGraph:
#      - Manages state immutability and merging automatically
#      - Provides checkpointing for resumable workflows (future feature)
#      - Enables conditional branching and parallel execution (future feature)
#      - Produces a visualization of the agent workflow
#
#   2. Nodes: Each node is a Python function with signature (state) -> dict.
#      Nodes are added with add_node("name", function).
#
#   3. Edges: Connections between nodes defining execution order.
#      add_edge("source_node", "destination_node") creates a directed edge.
#      START and END are special LangGraph constants for the graph boundaries.
#
#   4. Compilation: graph.compile() validates the graph structure, checks for
#      cycles (only allowed with conditional edges), and produces an executable
#      CompiledGraph object. Compilation happens ONCE; execution happens many times.
#
#   5. Invocation: compiled_graph.invoke(initial_state) executes the full graph
#      synchronously, returning the final state after all nodes complete.
#
# WHY COMPILE ONCE, INVOKE MANY TIMES:
#   LangGraph compilation validates the entire graph structure (node connections,
#   missing edges, etc.) and optimizes the execution plan. This is expensive
#   to do repeatedly. By compiling once and caching the result in Streamlit's
#   session_state, we ensure fast execution on each "Analyze Incident" click.
#
# THE GRAPH STRUCTURE:
#   START → incident_intake → timeline_extraction → evidence_validation
#         → root_cause_analysis → recommendation → report_generation → END
#
# WHY LINEAR (NO BRANCHING IN THIS VERSION):
#   The linear structure is intentional for the POC. Every incident goes through
#   all six agents. The Evidence Validation Agent flags insufficient evidence in
#   the state (via can_determine_root_cause=False), and the Root Cause Agent
#   reads that flag and adjusts its response accordingly. This is "soft branching"
#   via state flags rather than "hard branching" via conditional LangGraph edges.
#
#   Future versions could add conditional edges to skip certain agents or route
#   to specialized agents based on incident category.
# =============================================================================

import logging
from typing import Callable, Optional, Iterator

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph

from core.state import SentinelState, create_initial_state
from agents.incident_intake_agent import run_incident_intake_agent
from agents.timeline_extraction_agent import run_timeline_extraction_agent
from agents.evidence_validation_agent import run_evidence_validation_agent
from agents.root_cause_agent import run_root_cause_agent
from agents.recommendation_agent import run_recommendation_agent
from agents.report_generation_agent import run_report_generation_agent
from agents.no_incident_agent import run_no_incident_agent

logger = logging.getLogger(__name__)

# ── Agent Registry ─────────────────────────────────────────────────────────────
# This ordered list defines the node names and their corresponding functions.
# The ORDER matters – it defines the execution sequence.
# WHY A LIST OF TUPLES:
#   This registry pattern makes it easy to add a new agent by appending
#   to the list without modifying the graph construction code below.
AGENT_REGISTRY: list[tuple[str, Callable]] = [
    ("incident_intake", run_incident_intake_agent),
    ("timeline_extraction", run_timeline_extraction_agent),
    ("evidence_validation", run_evidence_validation_agent),
    ("root_cause_analysis", run_root_cause_agent),
    ("recommendation", run_recommendation_agent),
    ("report_generation", run_report_generation_agent),
]

# Human-readable display names for UI progress indicators
AGENT_DISPLAY_NAMES = {
    "incident_intake": "🔍 Incident Intake Agent",
    "timeline_extraction": "📅 Timeline Extraction Agent",
    "evidence_validation": "🔬 Evidence Validation Agent",
    "root_cause_analysis": "🎯 Root Cause Analysis Agent",
    "recommendation": "💡 Recommendation Agent",
    "report_generation": "📝 Report Generation Agent",
    "no_incident_report": "✅ No Incident Detected",
}


def _route_after_intake(state: SentinelState) -> str:
    """
    Conditional edge function evaluated right after the Incident Intake Agent.

    WHY THIS EXISTS:
        Without this branch, every uploaded log — even a clean, healthy one —
        was forced through Timeline Extraction, Evidence Validation, Root
        Cause Analysis, and Recommendations, all of which assume an incident
        exists and have no way to say otherwise. This function reads the
        'incident_detected' flag the Incident Intake Agent just set and routes
        straight to the short-circuit "no incident" node when it's False,
        instead of continuing the full pipeline.

    Args:
        state: Current SentinelState after the incident_intake node has run.

    Returns:
        str: The name of the next node to execute.
    """
    incident_summary = state.get("incident_summary") or {}
    if incident_summary.get("incident_detected") is False:
        return "no_incident_report"
    return "timeline_extraction"


def build_sentinel_graph() -> CompiledStateGraph:
    """
    Constructs and compiles the SentinelAI LangGraph StateGraph.

    WHY THIS FUNCTION EXISTS AS A SEPARATE FUNCTION:
        The graph construction is separated from app.py so that:
        1. The graph can be unit-tested without running Streamlit
        2. The graph can be reused in batch processing scripts
        3. The construction logic is readable and maintainable

    LANGGRAPH CONSTRUCTION WALKTHROUGH:
        1. Create a StateGraph bound to our SentinelState type
        2. Register each agent function as a named node
        3. Connect the nodes with directed edges in sequence
        4. Set the entry point (START → first node)
        5. Set the exit point (last node → END)
        6. Compile the graph into an executable object

    Returns:
        CompiledStateGraph: A compiled, ready-to-invoke LangGraph object.
                       Invoke it with: graph.invoke(initial_state)

    Raises:
        Exception: If graph construction or compilation fails due to
                   invalid node connections or missing required edges.
    """
    logger.info("🔧 Building ResolveOne LangGraph StateGraph...")

    # ── Step 1: Create the StateGraph ─────────────────────────────────────────
    # The StateGraph is parameterized with our SentinelState TypedDict.
    # This tells LangGraph what the state looks like and how to merge
    # partial updates from node functions back into the full state.
    #
    # WHY StateGraph(SentinelState):
    #   The type annotation enables LangGraph to validate that node functions
    #   accept and return the correct state type, catching errors at compile
    #   time rather than runtime.
    graph_builder = StateGraph(SentinelState)

    # ── Step 2: Add agent nodes to the graph ──────────────────────────────────
    # add_node(name, function) registers the agent function as a named node.
    # The 'name' is used in add_edge() to define connections.
    # WHY LOOP THROUGH REGISTRY:
    #   This pattern keeps the node registration DRY (Don't Repeat Yourself).
    #   Adding a new agent requires only appending to AGENT_REGISTRY above.
    for node_name, node_function in AGENT_REGISTRY:
        graph_builder.add_node(node_name, node_function)
        logger.debug(f"  ✅ Node added: {node_name}")

    # The no-incident short-circuit node isn't part of the main linear
    # registry because it's only reached conditionally (see below).
    graph_builder.add_node("no_incident_report", run_no_incident_agent)
    logger.debug("  ✅ Node added: no_incident_report")

    # ── Step 3: Connect nodes with directed edges ─────────────────────────────
    # add_edge(source, destination) creates a directed connection.
    # The graph will execute source → destination in order.
    #
    # GRAPH STRUCTURE:
    #   START → incident_intake ─┬─(incident detected)──→ timeline_extraction
    #                             │                         → evidence_validation
    #                             │                         → root_cause_analysis
    #                             │                         → recommendation
    #                             │                         → report_generation → END
    #                             └─(no incident)─────────→ no_incident_report → END

    # Connect START to the first node (graph entry point)
    # START is a LangGraph constant representing the beginning of the workflow
    graph_builder.add_edge(START, AGENT_REGISTRY[0][0])

    # incident_intake branches conditionally instead of a fixed add_edge:
    # if the Incident Intake Agent found no real incident, skip straight to
    # the short-circuit node instead of forcing the rest of the pipeline to
    # analyze a non-existent problem.
    graph_builder.add_conditional_edges(
        AGENT_REGISTRY[0][0],
        _route_after_intake,
        {
            "timeline_extraction": "timeline_extraction",
            "no_incident_report": "no_incident_report",
        },
    )
    logger.debug("  ✅ Conditional edge added: incident_intake → {timeline_extraction | no_incident_report}")

    # Connect each remaining agent to the next agent in sequence
    # (starting at index 1 since incident_intake's outgoing edge is conditional)
    for i in range(1, len(AGENT_REGISTRY) - 1):
        current_node = AGENT_REGISTRY[i][0]
        next_node = AGENT_REGISTRY[i + 1][0]
        graph_builder.add_edge(current_node, next_node)
        logger.debug(f"  ✅ Edge added: {current_node} → {next_node}")

    # Connect the last node to END (graph exit point)
    # END is a LangGraph constant representing the end of the workflow
    last_node = AGENT_REGISTRY[-1][0]
    graph_builder.add_edge(last_node, END)
    logger.debug(f"  ✅ Edge added: {last_node} → END")

    # The short-circuit node also terminates the workflow
    graph_builder.add_edge("no_incident_report", END)
    logger.debug("  ✅ Edge added: no_incident_report → END")

    # ── Step 4: Compile the graph ─────────────────────────────────────────────
    # compile() validates the graph structure and produces an executable object.
    # After compilation, the graph cannot be modified.
    #
    # WHY COMPILE:
    #   LangGraph compilation:
    #   - Validates that all nodes referenced in edges actually exist
    #   - Validates that the graph has exactly one START and at least one END
    #   - Validates there are no isolated nodes (nodes with no edges)
    #   - Generates internal execution plans for efficient state passing
    compiled_graph = graph_builder.compile()

    logger.info(
        f"✅ ResolveOne graph compiled successfully. "
        f"Nodes: {len(AGENT_REGISTRY) + 1} | "
        f"Edges: {len(AGENT_REGISTRY) + 2}"
    )

    return compiled_graph


def run_sentinel_workflow(
    incident_text: str,
    log_content: str = "",
    file_name: str = "",
    progress_callback: Optional[Callable[[str, int], None]] = None,
) -> SentinelState:
    """
    Executes the complete SentinelAI multi-agent workflow synchronously.

    This is the primary entry point for running the full analysis pipeline.
    It handles graph compilation (or reuse), state initialization, invocation,
    and error propagation.

    WHY SYNCHRONOUS (not async):
        Streamlit's primary execution model is single-threaded. While async
        is possible with Streamlit, it adds complexity. For this POC, synchronous
        execution is simpler and the Gemini API calls are the bottleneck,
        not Python concurrency.

    Args:
        incident_text: The incident description text entered by the user.
        log_content: The preprocessed content from the uploaded log file.
        file_name: The name of the uploaded file (used for display/logging).
        progress_callback: Optional callback function called after each agent
                          completes. Signature: callback(agent_name: str, step: int)
                          Used to update Streamlit progress indicators.

    Returns:
        SentinelState: The final state after all agents have executed.
                       The state contains outputs from all six agents plus
                       any error information if something failed.

    Raises:
        Exception: Re-raises critical errors after logging them.

    Internal workflow:
        1. Build (or retrieve cached) compiled graph
        2. Create the initial state from user inputs
        3. Invoke the graph with the initial state
        4. Return the final state
    """
    logger.info(
        f"🚀 Starting SentinelAI workflow. "
        f"Input: {len(incident_text)} chars text + {len(log_content)} chars logs"
    )

    # ── Step 1: Build the graph ────────────────────────────────────────────────
    # In a production system, we'd cache this between requests.
    # Here we build it fresh each invocation for simplicity.
    # The build is fast (< 100ms), so this is acceptable.
    try:
        compiled_graph = build_sentinel_graph()
    except Exception as e:
        logger.error(f"❌ Failed to build LangGraph: {str(e)}")
        raise

    # ── Step 2: Create the initial state ──────────────────────────────────────
    # create_initial_state() returns a fully initialized SentinelState TypedDict
    # with all agent output fields set to None (their initial "not yet computed" value).
    initial_state = create_initial_state(
        incident_text=incident_text,
        log_content=log_content,
        file_name=file_name,
    )
    logger.debug("Initial state created. Starting graph invocation...")

    # ── Step 3: Invoke the graph ───────────────────────────────────────────────
    # graph.invoke() executes the entire workflow:
    #   - Passes initial_state to the first node (incident_intake)
    #   - Merges the returned partial dict into the state
    #   - Passes the updated state to the next node (timeline_extraction)
    #   - Continues until the last node (report_generation) returns
    #   - Returns the final, fully-populated state
    #
    # HOW invoke() HANDLES ERRORS:
    #   If a node function raises an exception, LangGraph propagates it here.
    #   We wrap in try/except to ensure we can always return a state with
    #   error information rather than crashing the Streamlit app.
    try:
        final_state = compiled_graph.invoke(initial_state)
        logger.info("✅ ResolveOne workflow completed successfully")
        return final_state

    except Exception as e:
        logger.error(f"❌ Workflow execution failed: {str(e)}")
        # Return a state with the error set so the UI can display it gracefully
        error_state = dict(initial_state)
        error_state["error"] = (
            f"Workflow execution failed: {str(e)}. "
            "Please check your API key and try again."
        )
        error_state["processing_status"] = "❌ Workflow failed"
        return error_state


def run_sentinel_workflow_streaming(
    incident_text: str,
    log_content: str = "",
    file_name: str = "",
) -> Iterator[tuple[str, SentinelState]]:
    """
    Executes the SentinelAI workflow with streaming updates after each agent.

    WHY STREAMING:
        The synchronous invoke() blocks until all six agents complete, which
        can take 30-60 seconds. Streaming allows the Streamlit UI to update
        after each agent completes, providing visual feedback of progress.

    HOW LANGGRAPH STREAMING WORKS:
        compiled_graph.stream() is a generator that yields state snapshots
        after each node execution. We yield each snapshot so the caller
        (app.py) can update the UI incrementally.

    Args:
        incident_text: The incident description text.
        log_content: The preprocessed log file content.
        file_name: The uploaded file name.

    Yields:
        tuple[str, SentinelState]: (agent_display_name, current_state_snapshot)
            The display name of the just-completed agent and the current state.

    Raises:
        Exception: If graph construction or any node execution fails.
    """
    logger.info("🚀 Starting ResolveOne streaming workflow")

    compiled_graph = build_sentinel_graph()
    initial_state = create_initial_state(
        incident_text=incident_text,
        log_content=log_content,
        file_name=file_name,
    )

    # stream() yields (node_name, state_snapshot) after each node completes
    # WHY stream_mode="updates":
    #   "updates" mode yields only the fields that changed in each step,
    #   which is more efficient than "values" mode (which yields the full state).
    try:
        for node_outputs in compiled_graph.stream(initial_state, stream_mode="updates"):
            # node_outputs is a dict: {node_name: partial_update_dict}
            for node_name, partial_update in node_outputs.items():
                display_name = AGENT_DISPLAY_NAMES.get(node_name, node_name)
                logger.info(f"📡 Streaming update from: {display_name}")

                # Build current state snapshot for the UI
                # Merge the partial update into what we know about the state
                yield display_name, partial_update

    except Exception as e:
        logger.error(f"❌ Streaming workflow failed: {str(e)}")
        yield "❌ Error", {"error": str(e), "processing_status": "❌ Workflow failed"}
