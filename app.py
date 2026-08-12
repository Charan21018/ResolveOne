# =============================================================================
# app.py – SentinelAI Streamlit Application Entry Point
#
# WHY THIS FILE EXISTS:
#   This is the main entry point for the SentinelAI web application. It handles:
#   1. Page configuration and dark theme CSS injection
#   2. Configuration validation at startup
#   3. The upload/input UI (sidebar + main area)
#   4. Triggering the LangGraph workflow on button click
#   5. Real-time agent progress visualization
#   6. Rendering the final analysis dashboard
#   7. The downloadable incident report button
#
# HOW STREAMLIT WORKS (for learning):
#   Streamlit is a "reactive" web framework. Every user interaction (button click,
#   file upload, text input change) causes Streamlit to RE-RUN the entire app.py
#   from top to bottom. This means:
#
#   - You cannot store state in Python variables between reruns
#   - Use st.session_state (a dict that persists across reruns) for any data
#     that needs to survive user interactions
#   - Use @st.cache_resource for expensive operations that should run only once
#     (like compiling the LangGraph or initializing the Gemini client)
#
# STREAMLIT EXECUTION MODEL:
#   1. User opens the browser → Streamlit runs app.py once (initial render)
#   2. User uploads a file → Streamlit reruns app.py (file is in session_state)
#   3. User clicks "Analyze" → Streamlit reruns app.py (button returns True)
#   4. During analysis, st.status/st.empty containers update in place
#   5. After analysis completes, final results are in session_state
#   6. Next user action → Streamlit reruns app.py again (results still in state)
#
# RESPONSIBILITIES:
#   - Configure the page (title, icon, layout, theme)
#   - Inject custom CSS for the enterprise dark theme
#   - Validate configuration and show errors clearly
#   - Render the upload and input form
#   - Trigger and visualize the multi-agent workflow
#   - Display all analysis results in a professional dashboard
#   - Provide a download button for the Markdown report
# =============================================================================

import logging
import json
import time
from datetime import datetime
from typing import Optional

import streamlit as st

# Configure logging before any other imports
# WHY EARLY LOGGING SETUP:
#   Setting up logging before other modules import ensures that all log
#   messages from all modules use the same format and are captured correctly.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Application imports ────────────────────────────────────────────────────────
# Import in dependency order: config → core → utils → workflow
from config.settings import settings
from core.gemini_client import get_gemini_client
from core.state import SentinelState
from utils.log_processor import LogProcessor
from utils.report_formatter import (
    get_severity_emoji,
    get_confidence_emoji,
    get_category_emoji,
    format_confidence_bar,
    report_to_bytes,
    generate_download_filename,
)
from workflow.graph import run_sentinel_workflow_streaming, AGENT_DISPLAY_NAMES


# =============================================================================
# Page Configuration
# WHY set_page_config MUST BE THE FIRST STREAMLIT CALL:
#   Streamlit requires page configuration to be set before any other st.*
#   calls. Placing it after any st.write(), st.title(), etc. raises an error.
# =============================================================================
st.set_page_config(
    page_title=f"{settings.app_name} – Incident Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": f"**{settings.app_name} v{settings.app_version}**\nMulti-Agent Incident Intelligence Platform",
    },
)


# =============================================================================
# Custom CSS – Enterprise Dark Theme
# WHY INJECT CSS VIA st.markdown:
#   Streamlit doesn't have a built-in theming system rich enough for enterprise
#   designs. We inject CSS using st.markdown(unsafe_allow_html=True) to achieve
#   the modern dark glassmorphism look with custom colors, fonts, and animations.
# =============================================================================
CUSTOM_CSS = """
<style>
/* ── Import Google Fonts ────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root Variables (Design Tokens) ─────────────────────────────────────── */
:root {
    --primary: #6366f1;
    --primary-light: #818cf8;
    --primary-dark: #4f46e5;
    --secondary: #06b6d4;
    --accent: #f59e0b;
    --danger: #ef4444;
    --warning: #f97316;
    --success: #22c55e;
    
    --bg-primary: #0a0e1a;
    --bg-secondary: #0f1629;
    --bg-card: #131d35;
    --bg-card-hover: #1a2644;
    --bg-glass: rgba(19, 29, 53, 0.8);
    
    --border-color: rgba(99, 102, 241, 0.2);
    --border-glow: rgba(99, 102, 241, 0.4);
    
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
    
    --font-sans: 'Inter', system-ui, sans-serif;
    --font-mono: 'JetBrains Mono', 'Courier New', monospace;
    
    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 16px;
    --radius-xl: 24px;
    
    --shadow-card: 0 4px 24px rgba(0, 0, 0, 0.4);
    --shadow-glow: 0 0 40px rgba(99, 102, 241, 0.15);
}

/* ── Global Reset & Base ─────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: var(--font-sans) !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* ── Main App Background ─────────────────────────────────────────────────── */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1426 50%, #0a0e1a 100%) !important;
    background-attachment: fixed !important;
}

/* ── Sidebar Styling ─────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1626 0%, #0a1020 100%) !important;
    border-right: 1px solid var(--border-color) !important;
}

[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--primary-light) !important;
}

/* ── Header / Brand ──────────────────────────────────────────────────────── */
.sentinel-header {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(6, 182, 212, 0.08) 100%);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-xl);
    padding: 32px 40px;
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
}

.sentinel-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at center, rgba(99, 102, 241, 0.08) 0%, transparent 70%);
    animation: headerGlow 6s ease-in-out infinite;
}

@keyframes headerGlow {
    0%, 100% { opacity: 0.5; transform: scale(1); }
    50% { opacity: 1; transform: scale(1.1); }
}

.sentinel-title {
    font-size: 2.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #818cf8 0%, #06b6d4 50%, #f59e0b 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    letter-spacing: -0.02em;
}

.sentinel-subtitle {
    color: var(--text-secondary);
    font-size: 1rem;
    margin-top: 8px;
    font-weight: 400;
}

/* ── Cards ───────────────────────────────────────────────────────────────── */
.sentinel-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-lg);
    padding: 24px;
    margin-bottom: 20px;
    box-shadow: var(--shadow-card);
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}

.sentinel-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--primary) 0%, var(--secondary) 100%);
    border-radius: var(--radius-lg) var(--radius-lg) 0 0;
}

.sentinel-card:hover {
    border-color: var(--border-glow);
    box-shadow: var(--shadow-glow);
    transform: translateY(-2px);
}

/* ── Agent Status Cards ──────────────────────────────────────────────────── */
.agent-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-md);
    padding: 16px 20px;
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 12px;
    transition: all 0.4s ease;
}

.agent-card.running {
    border-color: var(--primary);
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, var(--bg-card) 100%);
    animation: agentPulse 2s ease-in-out infinite;
}

.agent-card.completed {
    border-color: rgba(34, 197, 94, 0.4);
    background: linear-gradient(135deg, rgba(34, 197, 94, 0.06) 0%, var(--bg-card) 100%);
}

.agent-card.pending {
    opacity: 0.5;
}

@keyframes agentPulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(99, 102, 241, 0); }
    50% { box-shadow: 0 0 0 8px rgba(99, 102, 241, 0.1); }
}

/* ── Severity Badges ─────────────────────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

.badge-critical { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3); }
.badge-high     { background: rgba(249, 115, 22, 0.15); color: #fb923c; border: 1px solid rgba(249, 115, 22, 0.3); }
.badge-medium   { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }
.badge-low      { background: rgba(34, 197, 94, 0.15);  color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.3); }

/* ── Confidence Bar ──────────────────────────────────────────────────────── */
.confidence-bar-container {
    background: rgba(99, 102, 241, 0.1);
    border-radius: 999px;
    height: 8px;
    overflow: hidden;
    margin: 8px 0;
}

.confidence-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--primary) 0%, var(--secondary) 100%);
    transition: width 1s ease;
}

/* ── Metric Cards ────────────────────────────────────────────────────────── */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: var(--radius-md);
    padding: 20px;
    text-align: center;
    position: relative;
    overflow: hidden;
}

.metric-value {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--primary-light) 0%, var(--secondary) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.metric-label {
    color: var(--text-secondary);
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 500;
    margin-top: 4px;
}

/* ── Section Headers ─────────────────────────────────────────────────────── */
.section-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 20px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border-color);
}

.section-icon {
    width: 36px;
    height: 36px;
    border-radius: var(--radius-sm);
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.3) 0%, rgba(6, 182, 212, 0.2) 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.1rem;
}

.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--text-primary);
}

/* ── Timeline Events ─────────────────────────────────────────────────────── */
.timeline-event {
    border-left: 3px solid var(--border-color);
    padding: 12px 16px;
    margin-bottom: 8px;
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    background: rgba(19, 29, 53, 0.5);
    transition: all 0.2s ease;
}

.timeline-event:hover { border-left-color: var(--primary); }
.timeline-event.critical { border-left-color: #ef4444; }
.timeline-event.error { border-left-color: #f97316; }
.timeline-event.warn { border-left-color: #f59e0b; }
.timeline-event.info { border-left-color: #6366f1; }

.timeline-timestamp {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-bottom: 4px;
}

.timeline-source {
    display: inline-block;
    background: rgba(99, 102, 241, 0.15);
    color: var(--primary-light);
    border-radius: 4px;
    padding: 1px 6px;
    font-size: 0.7rem;
    font-weight: 600;
    margin-right: 8px;
    font-family: var(--font-mono);
}

/* ── Root Cause Box ──────────────────────────────────────────────────────── */
.root-cause-box {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, rgba(6, 182, 212, 0.06) 100%);
    border: 1px solid var(--border-glow);
    border-radius: var(--radius-md);
    padding: 20px 24px;
    margin: 16px 0;
}

.root-cause-text {
    font-size: 1rem;
    color: var(--text-primary);
    font-weight: 500;
    line-height: 1.6;
}

/* ── Reasoning Chain ─────────────────────────────────────────────────────── */
.reasoning-step {
    display: flex;
    gap: 12px;
    margin-bottom: 12px;
    align-items: flex-start;
}

.step-number {
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
    color: white;
    font-size: 0.7rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 2px;
}

.step-text {
    color: var(--text-secondary);
    font-size: 0.9rem;
    line-height: 1.6;
}

/* ── Recommendation Items ────────────────────────────────────────────────── */
.rec-item {
    display: flex;
    gap: 12px;
    padding: 12px 16px;
    background: rgba(19, 29, 53, 0.6);
    border-radius: var(--radius-sm);
    margin-bottom: 8px;
    border-left: 3px solid var(--primary);
    transition: all 0.2s ease;
}

.rec-item:hover {
    background: rgba(99, 102, 241, 0.08);
    border-left-color: var(--primary-light);
}

.rec-number {
    color: var(--primary-light);
    font-weight: 700;
    font-size: 0.85rem;
    min-width: 24px;
}

.rec-text {
    color: var(--text-secondary);
    font-size: 0.9rem;
    line-height: 1.5;
}

/* ── Streamlit Button Override ───────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dark) 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: var(--radius-md) !important;
    font-family: var(--font-sans) !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 12px 24px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 16px rgba(99, 102, 241, 0.3) !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(99, 102, 241, 0.5) !important;
}

/* ── File Uploader ───────────────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: rgba(19, 29, 53, 0.5) !important;
    border: 2px dashed var(--border-color) !important;
    border-radius: var(--radius-md) !important;
    transition: all 0.3s ease !important;
}

[data-testid="stFileUploader"]:hover {
    border-color: var(--primary) !important;
    background: rgba(99, 102, 241, 0.05) !important;
}

/* ── Text Area ───────────────────────────────────────────────────────────── */
.stTextArea textarea {
    background: rgba(19, 29, 53, 0.8) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.85rem !important;
    transition: all 0.3s ease !important;
}

.stTextArea textarea:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.2) !important;
}

/* ── Progress & Status ───────────────────────────────────────────────────── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, var(--primary) 0%, var(--secondary) 100%) !important;
    border-radius: 999px !important;
}

/* ── Selectbox ───────────────────────────────────────────────────────────── */
[data-testid="stSelectbox"] > div > div {
    background: rgba(19, 29, 53, 0.8) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
}

/* ── Expander ────────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-md) !important;
}

/* ── Divider ─────────────────────────────────────────────────────────────── */
hr {
    border-color: var(--border-color) !important;
    margin: 24px 0 !important;
}

/* ── Download Button ─────────────────────────────────────────────────────── */
.stDownloadButton > button {
    background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
    box-shadow: 0 4px 16px rgba(5, 150, 105, 0.3) !important;
}

.stDownloadButton > button:hover {
    box-shadow: 0 8px 24px rgba(5, 150, 105, 0.5) !important;
}

/* ── Info/Warning/Error boxes ────────────────────────────────────────────── */
.stAlert {
    border-radius: var(--radius-md) !important;
    border: 1px solid var(--border-color) !important;
}

/* ── Spinner ─────────────────────────────────────────────────────────────── */
.stSpinner > div {
    border-top-color: var(--primary) !important;
}

/* ── Hide Streamlit defaults ─────────────────────────────────────────────── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
.stDeployButton { display: none; }
header[data-testid="stHeader"] { background: transparent !important; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# Helper Functions
# =============================================================================

def render_severity_badge(severity: str) -> str:
    """Renders an HTML severity badge for display."""
    sev_lower = severity.lower()
    emoji = get_severity_emoji(severity)
    return f'<span class="badge badge-{sev_lower}">{emoji} {severity}</span>'


def render_metric_card(value: str, label: str) -> str:
    """Renders a metric display card."""
    return f"""
    <div class="metric-card">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """


def render_section_header(icon: str, title: str) -> str:
    """Renders a standardized section header."""
    return f"""
    <div class="section-header">
        <div class="section-icon">{icon}</div>
        <div class="section-title">{title}</div>
    </div>
    """


def render_timeline_event(event: dict) -> str:
    """Renders a single timeline event card."""
    severity = event.get("severity", "INFO").lower()
    severity_class = {
        "critical": "critical",
        "error": "error",
        "warn": "warn",
        "warning": "warn",
        "info": "info",
    }.get(severity, "info")

    severity_emoji = {
        "critical": "🔴",
        "error": "🟠",
        "warn": "🟡",
        "warning": "🟡",
        "info": "🔵",
    }.get(severity, "⚪")

    return f"""
    <div class="timeline-event {severity_class}">
        <div class="timeline-timestamp">{event.get('timestamp', 'N/A')}</div>
        <div>
            <span class="timeline-source">{event.get('source', 'System')}</span>
            {severity_emoji} {event.get('event', 'No description')}
        </div>
    </div>
    """


def render_recommendation_item(number: int, text: str) -> str:
    """Renders a numbered recommendation item."""
    return f"""
    <div class="rec-item">
        <span class="rec-number">{number:02d}</span>
        <span class="rec-text">{text}</span>
    </div>
    """


# =============================================================================
# Sidebar – Configuration & Sample Logs
# =============================================================================

def render_sidebar() -> Optional[str]:
    """
    Renders the application sidebar with configuration info and sample log selector.

    WHY THE SIDEBAR:
        Streamlit sidebars are ideal for settings, metadata, and secondary controls
        that don't need to dominate the main content area. The sidebar here shows:
        - Model information (which Gemini model is active)
        - A sample log selector for demo purposes
        - Links and documentation

    Returns:
        Optional[str]: The content of the selected sample log file (if any).
    """
    with st.sidebar:
        # ── Brand Logo & Title ─────────────────────────────────────────────────
        st.markdown("""
        <div style="text-align: center; padding: 20px 0;">
            <div style="font-size: 3rem; margin-bottom: 8px;">🛡️</div>
            <div style="font-size: 1.3rem; font-weight: 800; background: linear-gradient(135deg, #818cf8, #06b6d4); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">
                ResolveOne
            </div>
            <div style="color: #64748b; font-size: 0.75rem; margin-top: 4px;">
                Multi-Agent Incident Intelligence
            </div>
        </div>
        <hr style="margin: 0 0 20px 0;">
        """, unsafe_allow_html=True)

        # ── Configuration Status ───────────────────────────────────────────────
        is_valid, error_msg = settings.validate()

        if not is_valid:
            st.error(f"Configuration Error:\n{error_msg}")

        # ── Model Info ─────────────────────────────────────────────────────────
        st.markdown("#### 🤖 AI Configuration")
        st.markdown(f"""
        <div style="background: rgba(99, 102, 241, 0.08); border: 1px solid rgba(99, 102, 241, 0.2); 
                    border-radius: 8px; padding: 12px; margin-bottom: 16px;">
            <div style="color: #94a3b8; font-size: 0.75rem; text-transform: uppercase; 
                       letter-spacing: 0.05em; margin-bottom: 6px;">Active Model</div>
            <div style="color: #818cf8; font-weight: 600; font-family: 'JetBrains Mono';">
                {settings.gemini_model}
            </div>
            <div style="color: #64748b; font-size: 0.72rem; margin-top: 6px;">
                Temp: {settings.gemini_temperature} · Max tokens: {settings.gemini_max_output_tokens:,}
            </div>
        </div>
        """, unsafe_allow_html=True)

        selected_content = None

        # ── Agent Pipeline Visualization ───────────────────────────────────────
        st.markdown("#### 🔄 Agent Pipeline")
        agents_info = [
            ("🔍", "Incident Intake", "Classify & summarize"),
            ("📅", "Timeline Extraction", "Extract key events"),
            ("🔬", "Evidence Validation", "Assess evidence quality"),
            ("🎯", "Root Cause Analysis", "Determine root cause"),
            ("💡", "Recommendation", "Generate action plan"),
            ("📝", "Report Generation", "Synthesize final report"),
        ]
        for i, (icon, name, desc) in enumerate(agents_info, 1):
            st.markdown(f"""
            <div style="display: flex; align-items: center; gap: 10px; padding: 8px 0; 
                        border-bottom: 1px solid rgba(99, 102, 241, 0.1);">
                <div style="color: #6366f1; font-weight: 700; min-width: 20px; font-size: 0.8rem;">{i}</div>
                <div style="font-size: 1rem;">{icon}</div>
                <div>
                    <div style="color: #f1f5f9; font-size: 0.8rem; font-weight: 600;">{name}</div>
                    <div style="color: #64748b; font-size: 0.7rem;">{desc}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Footer ─────────────────────────────────────────────────────────────
        st.markdown(f"""
        <div style="margin-top: 32px; padding-top: 16px; border-top: 1px solid rgba(99, 102, 241, 0.15);
                    color: #475569; font-size: 0.7rem; text-align: center;">
            ResolveOne v{settings.app_version}<br>
            Powered by Google Gemini<br>
            Built with LangGraph + Streamlit
        </div>
        """, unsafe_allow_html=True)

        return selected_content


# =============================================================================
# Analysis Progress Visualization
# =============================================================================

def render_agent_progress(agent_states: dict) -> None:
    """
    Renders the real-time agent execution progress panel.

    WHY VISUAL PROGRESS MATTERS:
        A key goal of SentinelAI is demonstrating Agentic AI visually. Without
        progress visualization, users just see a spinner for 30-60 seconds.
        With this panel, they can watch each agent activate, run, and complete,
        which demonstrates the multi-agent architecture to stakeholders.

    Args:
        agent_states: Dict mapping agent display names to their status:
                      {"pending", "running", "completed", "failed"}
    """
    all_agents = list(AGENT_DISPLAY_NAMES.values())

    for agent_display_name in all_agents:
        status = agent_states.get(agent_display_name, "pending")

        if status == "running":
            status_icon = "⚡"
            status_label = "RUNNING"
            card_class = "running"
            status_color = "#818cf8"
        elif status == "completed":
            status_icon = "✅"
            status_label = "COMPLETE"
            card_class = "completed"
            status_color = "#4ade80"
        elif status == "failed":
            status_icon = "❌"
            status_label = "FAILED"
            card_class = "completed"
            status_color = "#f87171"
        else:
            status_icon = "⏳"
            status_label = "PENDING"
            card_class = "pending"
            status_color = "#64748b"

        st.markdown(f"""
        <div class="agent-card {card_class}">
            <div style="font-size: 1.3rem;">{status_icon}</div>
            <div style="flex: 1;">
                <div style="color: #f1f5f9; font-weight: 600; font-size: 0.9rem;">{agent_display_name}</div>
            </div>
            <div style="background: rgba(0,0,0,0.2); border-radius: 999px; padding: 2px 10px;">
                <span style="color: {status_color}; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.1em;">
                    {status_label}
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# Dashboard Rendering Functions
# =============================================================================

def render_incident_overview(state: SentinelState) -> None:
    """
    Renders the incident classification summary at the top of the dashboard.

    WHY THIS SECTION FIRST:
        Executives and managers reading an incident report first want to know:
        "What happened? How severe is it? What's affected?" These three questions
        are answered by the Incident Intake Agent output, which we show first.

    Args:
        state: The final SentinelState after all agents complete.
    """
    summary = state.get("incident_summary", {}) or {}
    if not summary:
        return

    severity = summary.get("severity", "High")
    category = summary.get("category", "Unknown")
    severity_emoji = get_severity_emoji(severity)
    category_emoji = get_category_emoji(category)

    st.markdown(render_section_header("🎯", "Incident Overview"), unsafe_allow_html=True)

    # Top metric cards row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            render_metric_card(f"{severity_emoji} {severity}", "SEVERITY"),
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            render_metric_card(f"{category_emoji}", f"{category.upper()}"),
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            render_metric_card(summary.get("incident_id", "N/A"), "INCIDENT ID"),
            unsafe_allow_html=True
        )
    with col4:
        evidence = state.get("evidence_assessment", {}) or {}
        confidence = evidence.get("overall_confidence", 0)
        st.markdown(
            render_metric_card(f"{confidence}%", "EVIDENCE CONFIDENCE"),
            unsafe_allow_html=True
        )

    # Incident details
    with st.container():
        st.markdown(f"""
        <div class="sentinel-card">
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 16px;">
                <div>
                    <div style="color: #64748b; font-size: 0.75rem; text-transform: uppercase; 
                               letter-spacing: 0.1em; margin-bottom: 4px;">Incident Type</div>
                    <div style="color: #f1f5f9; font-weight: 600;">{summary.get('incident_type', 'N/A')}</div>
                </div>
                <div>
                    <div style="color: #64748b; font-size: 0.75rem; text-transform: uppercase; 
                               letter-spacing: 0.1em; margin-bottom: 4px;">Affected Service</div>
                    <div style="color: #818cf8; font-weight: 600; font-family: 'JetBrains Mono';">
                        {summary.get('affected_service', 'N/A')}
                    </div>
                </div>
                <div style="grid-column: 1 / -1;">
                    <div style="color: #64748b; font-size: 0.75rem; text-transform: uppercase; 
                               letter-spacing: 0.1em; margin-bottom: 4px;">Business Impact</div>
                    <div style="color: #94a3b8; line-height: 1.6;">{summary.get('business_impact', 'N/A')}</div>
                </div>
                <div style="grid-column: 1 / -1;">
                    <div style="color: #64748b; font-size: 0.75rem; text-transform: uppercase; 
                               letter-spacing: 0.1em; margin-bottom: 4px;">Executive Summary</div>
                    <div style="color: #cbd5e1; line-height: 1.7;">{summary.get('raw_summary', 'N/A')}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


def render_timeline_section(state: SentinelState) -> None:
    """
    Renders the incident timeline extracted by Agent 2.

    Args:
        state: The final SentinelState.
    """
    timeline = state.get("timeline", []) or []
    if not timeline:
        return

    st.markdown(render_section_header("📅", f"Incident Timeline ({len(timeline)} events)"), unsafe_allow_html=True)

    with st.container():
        # Show first 15 events by default, with expander for more
        visible_events = timeline[:15]
        remaining_events = timeline[15:]

        for event in visible_events:
            st.markdown(render_timeline_event(event), unsafe_allow_html=True)

        if remaining_events:
            with st.expander(f"Show {len(remaining_events)} more events"):
                for event in remaining_events:
                    st.markdown(render_timeline_event(event), unsafe_allow_html=True)


def render_evidence_section(state: SentinelState) -> None:
    """
    Renders the evidence assessment from Agent 3.

    Args:
        state: The final SentinelState.
    """
    evidence = state.get("evidence_assessment", {}) or {}
    if not evidence:
        return

    st.markdown(render_section_header("🔬", "Evidence Assessment"), unsafe_allow_html=True)

    quality = evidence.get("evidence_quality", "Moderate")
    confidence = evidence.get("overall_confidence", 50)
    can_determine = evidence.get("can_determine_root_cause", True)

    quality_colors = {
        "Strong": "#4ade80",
        "Moderate": "#fbbf24",
        "Weak": "#f97316",
        "Insufficient": "#f87171",
    }
    quality_color = quality_colors.get(quality, "#94a3b8")

    st.markdown(f"""
    <div class="sentinel-card">
        <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 16px;">
            <div>
                <div style="color: #64748b; font-size: 0.75rem; text-transform: uppercase; 
                           letter-spacing: 0.1em; margin-bottom: 6px;">Evidence Quality</div>
                <div style="color: {quality_color}; font-weight: 700; font-size: 1.1rem;">{quality}</div>
            </div>
            <div>
                <div style="color: #64748b; font-size: 0.75rem; text-transform: uppercase; 
                           letter-spacing: 0.1em; margin-bottom: 6px;">Confidence Score</div>
                <div style="color: #818cf8; font-weight: 700; font-size: 1.1rem;">{confidence}%</div>
                <div class="confidence-bar-container">
                    <div class="confidence-bar-fill" style="width: {confidence}%;"></div>
                </div>
            </div>
            <div>
                <div style="color: #64748b; font-size: 0.75rem; text-transform: uppercase; 
                           letter-spacing: 0.1em; margin-bottom: 6px;">RCA Feasibility</div>
                <div style="color: {'#4ade80' if can_determine else '#f87171'}; font-weight: 700;">
                    {'✅ Feasible' if can_determine else '⚠️ Limited'}
                </div>
            </div>
        </div>
        <div style="color: #94a3b8; font-size: 0.9rem; line-height: 1.6; border-top: 1px solid rgba(99,102,241,0.15); 
                    padding-top: 16px;">
            {evidence.get('validation_notes', '')}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Supporting evidence and missing info in columns
    col1, col2 = st.columns(2)
    with col1:
        supporting = evidence.get("supporting_evidence", [])
        if supporting:
            st.markdown("**✅ Supporting Evidence**")
            for item in supporting[:5]:
                st.markdown(f'<div style="background: rgba(34,197,94,0.06); border-left: 3px solid #22c55e; '
                           f'padding: 8px 12px; border-radius: 0 6px 6px 0; margin-bottom: 6px; '
                           f'color: #94a3b8; font-size: 0.85rem;">{item}</div>', unsafe_allow_html=True)

    with col2:
        missing = evidence.get("missing_information", [])
        if missing:
            st.markdown("**⚠️ Missing Information**")
            for item in missing[:5]:
                st.markdown(f'<div style="background: rgba(245,158,11,0.06); border-left: 3px solid #f59e0b; '
                           f'padding: 8px 12px; border-radius: 0 6px 6px 0; margin-bottom: 6px; '
                           f'color: #94a3b8; font-size: 0.85rem;">{item}</div>', unsafe_allow_html=True)


def render_root_cause_section(state: SentinelState) -> None:
    """
    Renders the root cause analysis from Agent 4.

    Args:
        state: The final SentinelState.
    """
    rca = state.get("root_cause_analysis", {}) or {}
    if not rca:
        return

    st.markdown(render_section_header("🎯", "Root Cause Analysis"), unsafe_allow_html=True)

    insufficient = rca.get("insufficient_evidence", False)
    confidence_score = rca.get("confidence_score", 0)
    confidence_label = rca.get("confidence_label", "Medium")
    confidence_emoji = get_confidence_emoji(confidence_label)

    # Root cause display
    if insufficient:
        st.warning(
            f"⚠️ **Insufficient Evidence**: {rca.get('insufficient_reason', 'Unable to determine root cause from available evidence.')}"
        )
    else:
        st.markdown(f"""
        <div class="root-cause-box">
            <div style="color: #64748b; font-size: 0.75rem; text-transform: uppercase; 
                       letter-spacing: 0.1em; margin-bottom: 10px;">🎯 PRIMARY ROOT CAUSE</div>
            <div class="root-cause-text">{rca.get('primary_root_cause', 'Not determined')}</div>
            <div style="margin-top: 16px; display: flex; align-items: center; gap: 16px;">
                <div>
                    <div style="color: #64748b; font-size: 0.7rem; text-transform: uppercase; margin-bottom: 4px;">Confidence</div>
                    <div style="color: #818cf8; font-weight: 700;">{confidence_emoji} {confidence_score}% {confidence_label}</div>
                </div>
                <div style="flex: 1;">
                    <div class="confidence-bar-container">
                        <div class="confidence-bar-fill" style="width: {confidence_score}%;"></div>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Reasoning chain
    reasoning_chain = rca.get("reasoning_chain", [])
    if reasoning_chain:
        st.markdown("**🔍 Reasoning Chain**")
        for i, step in enumerate(reasoning_chain, 1):
            st.markdown(f"""
            <div class="reasoning-step">
                <div class="step-number">{i}</div>
                <div class="step-text">{step}</div>
            </div>
            """, unsafe_allow_html=True)

    # Contributing factors and alternatives in columns
    col1, col2 = st.columns(2)
    with col1:
        factors = rca.get("contributing_factors", [])
        if factors:
            st.markdown("**⚡ Contributing Factors**")
            for factor in factors:
                st.markdown(f'<div style="background: rgba(99,102,241,0.08); border-left: 3px solid #6366f1; '
                           f'padding: 8px 12px; border-radius: 0 6px 6px 0; margin-bottom: 6px; '
                           f'color: #94a3b8; font-size: 0.85rem;">{factor}</div>', unsafe_allow_html=True)

    with col2:
        alternatives = rca.get("alternative_causes", [])
        if alternatives:
            st.markdown("**🔀 Alternative Hypotheses**")
            for alt in alternatives:
                st.markdown(f'<div style="background: rgba(245,158,11,0.06); border-left: 3px solid #f59e0b; '
                           f'padding: 8px 12px; border-radius: 0 6px 6px 0; margin-bottom: 6px; '
                           f'color: #94a3b8; font-size: 0.85rem;">{alt}</div>', unsafe_allow_html=True)


def render_recommendations_section(state: SentinelState) -> None:
    """
    Renders the recommendations from Agent 5.

    Args:
        state: The final SentinelState.
    """
    recs = state.get("recommendations", {}) or {}
    if not recs:
        return

    st.markdown(render_section_header("💡", "Remediation & Recommendations"), unsafe_allow_html=True)

    # Resolution time banner
    resolution_time = recs.get("estimated_resolution_time", "Unknown")
    st.markdown(f"""
    <div style="background: rgba(6, 182, 212, 0.08); border: 1px solid rgba(6, 182, 212, 0.2); 
                border-radius: 10px; padding: 12px 20px; margin-bottom: 16px; display: flex; 
                align-items: center; gap: 12px;">
        <div style="font-size: 1.5rem;">⏱️</div>
        <div>
            <div style="color: #64748b; font-size: 0.7rem; text-transform: uppercase; margin-bottom: 2px;">
                Estimated Resolution Time
            </div>
            <div style="color: #06b6d4; font-weight: 600;">{resolution_time}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🚨 Immediate Actions", "🛡️ Preventive Measures", "📊 Monitoring", "📋 Best Practices"]
    )

    with tab1:
        immediate = recs.get("immediate_steps", [])
        rollback = recs.get("rollback_steps", [])

        if immediate:
            st.markdown("**Execute these actions NOW to mitigate the incident:**")
            for i, step in enumerate(immediate, 1):
                st.markdown(render_recommendation_item(i, step), unsafe_allow_html=True)

        if rollback:
            st.markdown("**🔄 Rollback Procedure:**")
            for i, step in enumerate(rollback, 1):
                st.markdown(render_recommendation_item(i, step), unsafe_allow_html=True)

    with tab2:
        preventive = recs.get("preventive_measures", [])
        if preventive:
            for i, measure in enumerate(preventive, 1):
                st.markdown(render_recommendation_item(i, measure), unsafe_allow_html=True)

    with tab3:
        monitoring = recs.get("monitoring_improvements", [])
        if monitoring:
            for i, item in enumerate(monitoring, 1):
                st.markdown(render_recommendation_item(i, item), unsafe_allow_html=True)

    with tab4:
        practices = recs.get("operational_best_practices", [])
        if practices:
            for i, practice in enumerate(practices, 1):
                st.markdown(render_recommendation_item(i, practice), unsafe_allow_html=True)

        escalation = recs.get("escalation_path", [])
        if escalation:
            st.markdown("**📞 Escalation Path:**")
            for item in escalation:
                st.markdown(f"- {item}")


def render_no_incident_panel(state: SentinelState) -> None:
    """
    Renders a clean "no incident detected" panel instead of the full
    severity/RCA dashboard.

    WHY THIS EXISTS:
        When the Incident Intake Agent determines the uploaded log shows no
        real problem, the workflow short-circuits (see workflow/graph.py)
        and skips Timeline/Evidence/RCA/Recommendation entirely. Showing the
        normal dashboard in that case would still display a fabricated
        severity badge for something that isn't an incident, so this renders
        a distinct, honest panel instead.

    Args:
        state: The final SentinelState after the short-circuited workflow.
    """
    summary = state.get("incident_summary", {}) or {}
    reason = summary.get("no_incident_reason") or (
        "The analyzed log shows normal, healthy operation with no errors or anomalies."
    )

    st.markdown(f"""
    <div class="sentinel-card" style="text-align: center; padding: 40px 24px;">
        <div style="font-size: 3rem; margin-bottom: 12px;">✅</div>
        <div style="color: #4ade80; font-weight: 700; font-size: 1.2rem; margin-bottom: 12px;">
            No Incident Detected
        </div>
        <div style="color: #94a3b8; max-width: 600px; margin: 0 auto; line-height: 1.7;">
            {reason}
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_report_section(state: SentinelState) -> None:
    """
    Renders the final report section with download button.

    Args:
        state: The final SentinelState.
    """
    final_report = state.get("final_report", "")
    if not final_report:
        return

    st.markdown(render_section_header("📝", "Executive Incident Report"), unsafe_allow_html=True)

    # Download button
    summary = state.get("incident_summary", {}) or {}
    incident_type = summary.get("incident_type", "Incident")
    incident_id = summary.get("incident_id", "INC-UNKNOWN")

    download_filename = generate_download_filename(incident_type, incident_id)
    report_bytes = report_to_bytes(final_report)

    col1, col2 = st.columns([1, 3])
    with col1:
        st.download_button(
            label="⬇️ Download Report (.md)",
            data=report_bytes,
            file_name=download_filename,
            mime="text/markdown",
            use_container_width=True,
        )

    with st.expander("📄 Preview Full Report", expanded=False):
        st.markdown(final_report)


# =============================================================================
# Main Application
# =============================================================================

def main():
    """
    Main application entry point.

    WHY main() FUNCTION:
        Wrapping the Streamlit app in a main() function makes it:
        1. Testable – can be called from test scripts
        2. Readable – the top-level execution flow is clear
        3. Importable – other scripts can import without executing

    HOW STREAMLIT RUNS THIS:
        When you run `streamlit run app.py`, Streamlit calls this file's
        module-level code. The if __name__ == "__main__": guard at the bottom
        ensures main() is called on both direct execution and streamlit serving.
    """

    # ── Render Sidebar ─────────────────────────────────────────────────────────
    sample_log_content = render_sidebar()

    # ── Main Header ────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="sentinel-header">
        <h1 class="sentinel-title">🛡️ ResolveOne</h1>
        <p class="sentinel-subtitle">
            Multi-Agent Incident Intelligence Platform · Powered by Google Gemini · Built with LangGraph
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Configuration Validation ───────────────────────────────────────────────
    is_valid, config_error = settings.validate()
    if not is_valid:
        st.error(f"**Configuration Required**\n\n{config_error}")
        st.info(
            "**Setup Instructions:**\n"
            "1. Copy `.env.example` to `.env`\n"
            "2. Add your Google AI Studio API key: `GOOGLE_API_KEY=your_key_here`\n"
            "3. Get your API key at: https://aistudio.google.com/app/apikey\n"
            "4. Restart the Streamlit app"
        )
        st.stop()  # WHY st.stop(): Prevents rendering the rest of the UI when config is invalid

    # ── Input Section ──────────────────────────────────────────────────────────
    st.markdown("""
    <div style="margin-bottom: 24px;">
        <h2 style="color: #f1f5f9; font-size: 1.2rem; font-weight: 700; margin-bottom: 4px;">
            📥 Incident Input
        </h2>
        <p style="color: #64748b; font-size: 0.875rem;">
            Upload a log file (.txt) below, then click Analyze
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── File Upload (expanded end-to-end) ──────────────────────────────────────
    uploaded_file = st.file_uploader(
        label="📎 Upload Incident Log (.txt)",
        type=["txt"],
        help="Upload a server log, application log, or any text-based incident log file (max 5MB)",
        key="log_file_upload",
    )

    incident_text = ""

    # ── Centered Analyze Button ────────────────────────────────────────────────
    _, btn_col, _ = st.columns([1, 1, 1])
    with btn_col:
        analyze_clicked = st.button(
            label="🚀 Analyze Incident",
            use_container_width=True,
            type="primary",
            key="analyze_button",
        )

    # ── Validate and Trigger Analysis ──────────────────────────────────────────
    if analyze_clicked:
        # Validate that there is something to analyze
        has_file = uploaded_file is not None

        if not has_file:
            st.error(
                "⚠️ **No log file provided.** "
                "Please upload a log file before analyzing."
            )
            st.stop()

        # ── Process uploaded file ──────────────────────────────────────────────
        log_processor = LogProcessor()
        log_content = ""
        file_name = ""

        if has_file:
            file_result = log_processor.process_uploaded_file(uploaded_file)
            if not file_result.success:
                st.error(f"⚠️ **File Error:** {file_result.error}")
                st.stop()
            log_content = file_result.content
            file_name = file_result.metadata.file_name

            # Show file metadata
            meta = file_result.metadata
            st.success(
                f"✅ Log file processed: **{meta.file_name}** | "
                f"{meta.total_lines:,} lines → {meta.processed_lines:,} relevant lines | "
                f"Encoding: {meta.encoding_used}"
            )

        # ── Run the Multi-Agent Workflow ───────────────────────────────────────
        st.markdown("---")
        st.markdown("""
        <h2 style="color: #f1f5f9; font-size: 1.2rem; font-weight: 700; margin-bottom: 16px;">
            🤖 Multi-Agent Analysis in Progress
        </h2>
        """, unsafe_allow_html=True)

        # Initialize agent tracking state
        # WHY DICT FOR TRACKING: We need to update individual agent statuses
        # as each one completes, without re-rendering the entire UI.
        agent_states = {name: "pending" for name in AGENT_DISPLAY_NAMES.values()}
        progress_placeholder = st.empty()
        status_text = st.empty()
        progress_bar = st.progress(0)

        total_agents = len(AGENT_DISPLAY_NAMES)
        agents_completed = 0
        final_state = {}

        try:
            # WHY run_sentinel_workflow_streaming:
            #   The streaming version yields partial state updates after each
            #   agent completes. This allows us to update the progress UI
            #   incrementally rather than blocking until all agents finish.
            from workflow.graph import run_sentinel_workflow_streaming

            current_full_state = {
                "raw_incident_text": incident_text,
                "raw_log_content": log_content,
                "file_name": file_name,
            }

            workflow_succeeded = True
            for display_name, partial_update in run_sentinel_workflow_streaming(
                incident_text=incident_text,
                log_content=log_content,
                file_name=file_name,
            ):
                # Merge partial update into our local state tracker
                current_full_state.update(partial_update)

                # Update the agent status
                if "error" in partial_update and partial_update["error"]:
                    # If there's an error, mark the current agent as failed
                    agent_states[display_name] = "failed"
                    # Render progress
                    with progress_placeholder.container():
                        render_agent_progress(agent_states)
                    status_text.error(
                        f"❌ **{display_name}** failed: {partial_update['error']}"
                    )
                    workflow_succeeded = False
                    break
                else:
                    # Mark previous running agents as completed first
                    for name in agent_states:
                        if agent_states[name] == "running":
                            agent_states[name] = "completed"

                    # Mark this agent as completed (since streaming yields AFTER completion)
                    agent_states[display_name] = "completed"
                    agents_completed += 1

                    # Update progress bar
                    progress_bar.progress(agents_completed / total_agents)
                    status_text.info(f"✅ **{display_name}** completed")

                # Render updated agent progress
                with progress_placeholder.container():
                    render_agent_progress(agent_states)

                # Store final state
                final_state = current_full_state

            if workflow_succeeded:
                # Mark any remaining as completed
                for name in agent_states:
                    if agent_states[name] == "pending":
                        agent_states[name] = "completed"

                progress_bar.progress(1.0)
                status_text.success("✅ **All agents completed successfully!** Rendering results...")

                # Store results in session state so they persist across Streamlit reruns
                # WHY st.session_state:
                #   When the user interacts with tabs, expanders, or download buttons
                #   AFTER the analysis, Streamlit reruns app.py. Without session_state,
                #   the analysis results would be lost and the UI would reset.
                st.session_state["analysis_results"] = final_state
                st.session_state["analysis_complete"] = True
            else:
                st.session_state["analysis_complete"] = False

        except Exception as e:
            logger.error(f"Workflow execution error: {str(e)}", exc_info=True)
            status_text.error(
                f"❌ **Analysis failed:** {str(e)}\n\n"
                "Please check your API key, network connection, and try again."
            )
            st.session_state["analysis_complete"] = False

    # ── Render Results Dashboard ───────────────────────────────────────────────
    # WHY CHECK session_state INSTEAD OF A RETURN VALUE:
    #   Streamlit reruns the entire script on every user interaction. By storing
    #   results in session_state and checking here, the dashboard persists even
    #   after the user interacts with tabs, expanders, or the download button.
    if st.session_state.get("analysis_complete") and st.session_state.get("analysis_results"):
        final_state = st.session_state["analysis_results"]

        st.markdown("---")
        st.markdown("""
        <h2 style="color: #f1f5f9; font-size: 1.3rem; font-weight: 700; margin-bottom: 24px;">
            📊 Incident Intelligence Dashboard
        </h2>
        """, unsafe_allow_html=True)

        # Check for any errors in the final state
        error = final_state.get("error")
        if error:
            st.error(f"⚠️ **Partial results may be incomplete:** {error}")

        # WHY BRANCH HERE:
        #   When the Incident Intake Agent found no real incident, the graph
        #   short-circuits (workflow/graph.py) and skips straight to a final
        #   report — timeline/evidence/RCA/recommendations were never run, so
        #   render a dedicated panel instead of the full severity dashboard.
        incident_summary = final_state.get("incident_summary", {}) or {}
        if incident_summary.get("incident_detected") is False:
            render_no_incident_panel(final_state)
            st.markdown("---")
            render_report_section(final_state)
        else:
            # Render all dashboard sections
            render_incident_overview(final_state)
            st.markdown("---")

            render_timeline_section(final_state)
            st.markdown("---")

            render_evidence_section(final_state)
            st.markdown("---")

            render_root_cause_section(final_state)
            st.markdown("---")

            render_recommendations_section(final_state)
            st.markdown("---")

            render_report_section(final_state)

        # ── Debug Section (Development Mode Only) ─────────────────────────────
        if settings.is_development():
            with st.expander("🔧 Developer: Raw Agent Outputs (Debug)", expanded=False):
                agent_outputs = final_state.get("agent_outputs", {})
                for agent_name, output in agent_outputs.items():
                    st.markdown(f"**{agent_name}:**")
                    st.code(output[:2000] + "..." if len(output) > 2000 else output, language="json")

    elif not analyze_clicked:
        # ── Welcome / Empty State ──────────────────────────────────────────────
        st.markdown("""
        <div style="text-align: center; padding: 60px 20px;">
            <div style="font-size: 4rem; margin-bottom: 20px; opacity: 0.7;">🛡️</div>
            <h3 style="color: #94a3b8; font-weight: 600; margin-bottom: 12px;">
                Ready to Analyze Your Incident
            </h3>
            <p style="color: #475569; max-width: 500px; margin: 0 auto; line-height: 1.7;">
                Upload a production log file or paste an incident description above, 
                then click <strong style="color: #818cf8;">Analyze Incident</strong> to trigger 
                the 6-agent AI pipeline.
            </p>
            <div style="margin-top: 40px; display: flex; justify-content: center; gap: 24px; flex-wrap: wrap;">
                <div style="background: rgba(99,102,241,0.08); border: 1px solid rgba(99,102,241,0.2); 
                            border-radius: 12px; padding: 16px 24px; text-align: center; min-width: 140px;">
                    <div style="font-size: 1.5rem; margin-bottom: 6px;">🔍</div>
                    <div style="color: #818cf8; font-weight: 600; font-size: 0.85rem;">6 AI Agents</div>
                    <div style="color: #475569; font-size: 0.75rem;">Sequential pipeline</div>
                </div>
                <div style="background: rgba(6,182,212,0.08); border: 1px solid rgba(6,182,212,0.2); 
                            border-radius: 12px; padding: 16px 24px; text-align: center; min-width: 140px;">
                    <div style="font-size: 1.5rem; margin-bottom: 6px;">🔗</div>
                    <div style="color: #06b6d4; font-weight: 600; font-size: 0.85rem;">LangGraph</div>
                    <div style="color: #475569; font-size: 0.75rem;">State orchestration</div>
                </div>
                <div style="background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.2); 
                            border-radius: 12px; padding: 16px 24px; text-align: center; min-width: 140px;">
                    <div style="font-size: 1.5rem; margin-bottom: 6px;">✨</div>
                    <div style="color: #f59e0b; font-weight: 600; font-size: 0.85rem;">Gemini AI</div>
                    <div style="color: #475569; font-size: 0.75rem;">Powered by Google</div>
                </div>
            </div>
            <div style="margin-top: 28px; color: #475569; font-size: 0.8rem;">
                💡 Try a sample scenario from the left sidebar to see a demo
            </div>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# Entry Point
# WHY if __name__ == "__main__":
#   This guard ensures main() is only called when this file is run directly
#   (e.g., `python app.py` or `streamlit run app.py`), not when it's imported
#   as a module by another script.
# =============================================================================
if __name__ == "__main__":
    main()
