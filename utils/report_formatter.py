# =============================================================================
# utils/report_formatter.py – Markdown Report Formatting Utilities
#
# WHY THIS FILE EXISTS:
#   The Report Generation Agent (Agent 6) produces the final incident report
#   as a Markdown string. This utility provides helper functions to:
#     1. Format the Markdown consistently with headers, tables, and badges
#     2. Convert the final report to a downloadable format (bytes for Streamlit)
#     3. Generate a metadata header for the report
#     4. Format individual sections for display in the Streamlit UI
#
# WHY SEPARATE FROM THE AGENT:
#   Formatting concerns (how data looks) are separated from business logic
#   (what data means). If we later wanted to export to PDF or HTML instead
#   of Markdown, we would only change this file, not the agent.
#
# RESPONSIBILITIES:
#   - Build consistent Markdown headers and section dividers
#   - Format severity badges, confidence scores, and status indicators
#   - Generate downloadable report bytes for Streamlit's download button
#   - Provide template sections for the executive report
# =============================================================================

import logging
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


# =============================================================================
# Severity and confidence display utilities
# =============================================================================

SEVERITY_EMOJI = {
    "critical": "🔴",
    "high": "🟠",
    "medium": "🟡",
    "low": "🟢",
    "unknown": "⚪",
}

CONFIDENCE_EMOJI = {
    "high": "🎯",
    "medium": "📊",
    "low": "⚠️",
    "insufficient": "❓",
}

CATEGORY_EMOJI = {
    "infrastructure": "🏗️",
    "application": "💻",
    "database": "🗄️",
    "network": "🌐",
    "security": "🔒",
    "deployment": "🚀",
    "performance": "⚡",
    "storage": "💾",
    "memory": "🧠",
    "authentication": "🔑",
    "unknown": "📋",
}


def get_severity_emoji(severity: str) -> str:
    """
    Returns an emoji representing the incident severity level.

    Args:
        severity: Severity string (case-insensitive): Critical/High/Medium/Low

    Returns:
        str: Emoji character corresponding to the severity level.
    """
    return SEVERITY_EMOJI.get(severity.lower(), "⚪")


def get_confidence_emoji(confidence_label: str) -> str:
    """
    Returns an emoji representing the confidence level of RCA.

    Args:
        confidence_label: Confidence label string (case-insensitive).

    Returns:
        str: Emoji character corresponding to the confidence level.
    """
    return CONFIDENCE_EMOJI.get(confidence_label.lower(), "📊")


def get_category_emoji(category: str) -> str:
    """
    Returns an emoji representing the incident category.

    Args:
        category: Category string (case-insensitive).

    Returns:
        str: Emoji character for the category.
    """
    return CATEGORY_EMOJI.get(category.lower(), "📋")


def format_confidence_bar(score: int) -> str:
    """
    Creates an ASCII-art progress bar representing confidence percentage.

    WHY: A visual progress bar in the Markdown report gives readers an
    immediate intuition of confidence level without reading the number.

    Args:
        score: Integer from 0 to 100 representing confidence percentage.

    Returns:
        str: A formatted string like "████████░░ 80%" (10-character bar).

    Example:
        >>> format_confidence_bar(75)
        "███████░░░ 75%"
    """
    filled = int(score / 10)
    empty = 10 - filled
    bar = "█" * filled + "░" * empty
    return f"{bar} {score}%"


def format_list_as_markdown(items: list, numbered: bool = False) -> str:
    """
    Converts a Python list to a formatted Markdown list string.

    Args:
        items: List of strings to format.
        numbered: If True, creates a numbered list. If False, creates a bullet list.

    Returns:
        str: Markdown-formatted list. Returns "(None)" if items is empty.
    """
    if not items:
        return "*(None specified)*"

    lines = []
    for i, item in enumerate(items, start=1):
        if numbered:
            lines.append(f"{i}. {item}")
        else:
            lines.append(f"- {item}")

    return '\n'.join(lines)


def generate_report_header(
    incident_id: str,
    incident_type: str,
    severity: str,
    affected_service: str,
    generated_at: Optional[str] = None,
) -> str:
    """
    Generates a standardized Markdown header for the incident report.

    WHY A STANDARD HEADER:
        Every professional incident report needs a clear header that identifies
        the document instantly: what incident, what severity, when it was analyzed.
        This provides that context before any analysis content.

    Args:
        incident_id: Unique identifier for the incident.
        incident_type: Classification of the incident.
        severity: Incident severity level.
        affected_service: The service or system that was affected.
        generated_at: ISO timestamp of when the report was generated.
                      Defaults to current time if not provided.

    Returns:
        str: A formatted Markdown header block.
    """
    if generated_at is None:
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")

    sev_emoji = get_severity_emoji(severity)

    header = f"""# 🛡️ ResolveOne Incident Intelligence Report

---

| Field | Value |
|-------|-------|
| **Incident ID** | `{incident_id}` |
| **Incident Type** | {incident_type} |
| **Severity** | {sev_emoji} {severity} |
| **Affected Service** | `{affected_service}` |
| **Report Generated** | {generated_at} |
| **Analyzed By** | ResolveOne Multi-Agent System |
| **Model Used** | Google Gemini |

---

> *This report was automatically generated by the ResolveOne Multi-Agent Incident 
> Intelligence Platform. All findings should be reviewed by a qualified Site Reliability 
> Engineer before implementing recommendations.*

---
"""
    return header


def format_timeline_as_markdown(timeline: list) -> str:
    """
    Formats a list of TimelineEvent dicts as a Markdown table.

    WHY A TABLE FORMAT:
        Timeline events are inherently tabular data (timestamp, event, source, severity).
        A Markdown table is much more readable than a bulleted list for this use case.

    Args:
        timeline: List of TimelineEvent TypedDict objects.

    Returns:
        str: Markdown table with columns: Timestamp | Severity | Source | Event
    """
    if not timeline:
        return "*No timeline events were extracted.*"

    lines = [
        "| Timestamp | Severity | Source | Event |",
        "|-----------|----------|--------|-------|",
    ]

    for event in timeline:
        timestamp = event.get('timestamp', 'Unknown')
        severity = event.get('severity', 'INFO')
        source = event.get('source', 'Unknown')
        description = event.get('event', 'No description')

        # Add severity emoji to table
        sev_emoji = {
            'CRITICAL': '🔴',
            'ERROR': '🟠',
            'WARN': '🟡',
            'WARNING': '🟡',
            'INFO': '🔵',
        }.get(severity.upper(), '⚪')

        lines.append(f"| `{timestamp}` | {sev_emoji} {severity} | {source} | {description} |")

    return '\n'.join(lines)


def report_to_bytes(report_markdown: str) -> bytes:
    """
    Converts a Markdown report string to UTF-8 bytes for Streamlit download.

    WHY BYTES FOR DOWNLOAD:
        Streamlit's st.download_button() requires bytes (not strings) as the
        data parameter. This utility handles the encoding conversion cleanly.

    Args:
        report_markdown: The complete Markdown report string.

    Returns:
        bytes: UTF-8 encoded bytes ready for st.download_button().
    """
    return report_markdown.encode('utf-8')


def generate_download_filename(incident_type: str, incident_id: str) -> str:
    """
    Generates a descriptive filename for the downloadable incident report.

    Args:
        incident_type: The type of incident (e.g., "Database Failure").
        incident_id: The incident identifier.

    Returns:
        str: A safe filename like "sentinel_database_failure_INC001_20240115.md"
    """
    # Sanitize incident type for use in a filename
    safe_type = incident_type.lower().replace(' ', '_').replace('/', '_')
    safe_type = ''.join(c for c in safe_type if c.isalnum() or c == '_')

    date_stamp = datetime.now().strftime("%Y%m%d_%H%M")
    safe_id = incident_id.replace(' ', '').replace('/', '-')

    return f"sentinel_{safe_type}_{safe_id}_{date_stamp}.md"


def format_recommendations_as_markdown(recommendations: dict) -> str:
    """
    Formats the Recommendations TypedDict into a structured Markdown section.

    Args:
        recommendations: The Recommendations TypedDict from the recommendation agent.

    Returns:
        str: Formatted Markdown with subsections for each recommendation type.
    """
    if not recommendations:
        return "*No recommendations available.*"

    sections = []

    # Immediate actions (highest priority)
    immediate = recommendations.get('immediate_steps', [])
    if immediate:
        sections.append("### 🚨 Immediate Actions (Execute Now)\n")
        for i, step in enumerate(immediate, 1):
            sections.append(f"{i}. {step}")
        sections.append("")

    # Rollback steps
    rollback = recommendations.get('rollback_steps', [])
    if rollback:
        sections.append("### 🔄 Rollback Procedure\n")
        for i, step in enumerate(rollback, 1):
            sections.append(f"{i}. {step}")
        sections.append("")

    # Preventive measures
    preventive = recommendations.get('preventive_measures', [])
    if preventive:
        sections.append("### 🛡️ Preventive Measures (Short-term)\n")
        for step in preventive:
            sections.append(f"- {step}")
        sections.append("")

    # Monitoring improvements
    monitoring = recommendations.get('monitoring_improvements', [])
    if monitoring:
        sections.append("### 📊 Monitoring & Alerting Improvements\n")
        for step in monitoring:
            sections.append(f"- {step}")
        sections.append("")

    # Best practices
    practices = recommendations.get('operational_best_practices', [])
    if practices:
        sections.append("### 📋 Operational Best Practices (Long-term)\n")
        for practice in practices:
            sections.append(f"- {practice}")
        sections.append("")

    # Estimated resolution time
    resolution_time = recommendations.get('estimated_resolution_time', '')
    if resolution_time:
        sections.append(f"### ⏱️ Estimated Resolution Time\n")
        sections.append(f"{resolution_time}")

    return '\n'.join(sections)
