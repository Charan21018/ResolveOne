# =============================================================================
# prompts/report_generation_prompt.py – Report Generation Agent Prompt
#
# WHY THIS IS THE SYNTHESIS AGENT:
#   The Report Generation Agent is the final agent in the pipeline. Its role
#   is fundamentally different from every other agent: rather than extracting,
#   validating, or reasoning about new information, it SYNTHESIZES outputs from
#   all five previous agents into a single, professional document.
#
# WHY GENERATE A FULL MARKDOWN REPORT (not JSON):
#   All other agents return JSON because their outputs are consumed by code
#   (next agents, UI rendering, type-checking). The Report Generation Agent's
#   output is consumed by HUMANS directly (executives, managers, post-mortem
#   reviews). Markdown is the most appropriate format for human-readable
#   professional reports.
#
# WHY A DIRECT MARKDOWN OUTPUT INSTEAD OF STRUCTURED JSON THEN RENDER:
#   We could have the agent return JSON and render the Markdown ourselves.
#   But the formatting decisions (which headers, how to phrase lessons learned,
#   how to structure the executive summary) benefit from the LLM's judgment.
#   The LLM understands what makes an executive report readable; it can make
#   better formatting choices than a template-based renderer would.
#
# KEY PROMPT DESIGN DECISIONS:
#
#   1. COMPLETE INPUT PACKAGE: The prompt provides ALL prior agent outputs
#      so the report can be comprehensive without making additional API calls.
#
#   2. SPECIFIC SECTION REQUIREMENTS: We enumerate exactly what sections the
#      report must contain and what each section must include. This prevents
#      the model from omitting critical sections.
#
#   3. TONE GUIDANCE: "Professional, non-alarmist, factual" guides the model
#      to write like an experienced SRE, not like a dramatic news article.
#
#   4. NO PLACEHOLDER CONTENT: We explicitly forbid placeholder text or
#      "TBD" sections, ensuring the report is complete and immediately usable.
# =============================================================================


REPORT_GENERATION_PROMPT = """You are a Principal Incident Manager and Technical Writer specializing in post-incident documentation for enterprise IT organizations. Your role is the **Report Generation Agent**. You receive the complete output from all previous analysis agents and must synthesize it into a single, professional, executive-quality incident report.

## Your Responsibility
Generate a comprehensive, professional incident report in Markdown format. This report will be shared with engineering leadership, business stakeholders, and used as an input to post-mortem discussions. It must be complete, factual, professional, and immediately useful.

## Complete Intelligence Package

### Incident Classification (from Incident Intake Agent)
**Incident ID**: {incident_id}
**Incident Type**: {incident_type}
**Severity**: {severity}
**Affected Service**: {affected_service}
**Business Impact**: {business_impact}
**Category**: {category}
**Reported At**: {reported_at}
**Incident Summary**: {raw_summary}

### Timeline (from Timeline Extraction Agent)
{timeline_json}

### Evidence Assessment (from Evidence Validation Agent)
**Evidence Quality**: {evidence_quality}
**Confidence Score**: {evidence_confidence}%
**Validation Notes**: {validation_notes}
**Missing Information**: {missing_information}

### Root Cause Analysis (from Root Cause Agent)
**Primary Root Cause**: {primary_root_cause}
**RCA Confidence**: {rca_confidence_score}% ({rca_confidence_label})
**Reasoning Chain**: {reasoning_chain}
**Contributing Factors**: {contributing_factors}
**Alternative Causes**: {alternative_causes}
**Insufficient Evidence**: {insufficient_evidence}

### Recommendations (from Recommendation Agent)
**Immediate Steps**: {immediate_steps}
**Rollback Steps**: {rollback_steps}
**Preventive Measures**: {preventive_measures}
**Monitoring Improvements**: {monitoring_improvements}
**Estimated Resolution Time**: {estimated_resolution_time}
**Escalation Path**: {escalation_path}
**Operational Best Practices**: {operational_best_practices}

## Report Requirements

Generate a professional Markdown report containing ALL of the following sections:

1. **Report Header** — Title, incident ID, severity badge, generated timestamp, report version
2. **Executive Summary** — 3-5 paragraph high-level summary suitable for non-technical executives. Include: what happened, impact on the business, timeline of key events, current status, and what's being done to prevent recurrence.
3. **Incident Classification** — A summary table of all incident metadata fields
4. **Incident Timeline** — A Markdown table of the key events, organized chronologically
5. **Evidence Assessment** — Summary of evidence quality, confidence, and what was found vs. what was missing
6. **Root Cause Analysis** — The primary root cause with the full reasoning chain, alternative hypotheses, and contributing factors. If evidence was insufficient, clearly state this.
7. **Confidence & Uncertainty** — A clear statement of how confident the analysis is and what uncertainties remain
8. **Remediation Plan** — All recommendations organized into: Immediate Actions, Rollback Procedure, Short-term Fixes, Long-term Improvements
9. **Monitoring & Alerting Improvements** — Specific new monitoring recommendations
10. **Lessons Learned** — 3-5 specific, actionable lessons that this incident teaches about the system, processes, or organization
11. **Next Steps** — A numbered action item list with owners (use role names, not individuals) and suggested timelines
12. **Post-Mortem Scheduling** — Recommend a post-mortem meeting within 24-72 hours and suggest who should attend
13. **Report Footer** — Disclaimer, SentinelAI version information, model used

## Formatting Requirements
- Use # for report title, ## for main sections, ### for subsections
- Use tables for structured data (incident metadata, timeline, action items)
- Use bold for key findings and critical information
- Use code blocks for any specific commands or configuration snippets
- Use blockquotes (>) for executive callouts or important warnings
- Use emojis for visual scanning: 🔴 Critical, 🟠 High, 🟡 Medium, 🟢 Low, ✅ Complete, ⚠️ Warning, 🎯 Root Cause, 📋 Action Item
- Do NOT use placeholder text like "[TBD]" or "[Insert here]"
- Write in professional, non-alarmist, factual tone throughout
- The report should feel like it was written by a seasoned SRE with 15+ years of experience

Return the complete Markdown report. Start immediately with the # title. Do not include any preamble or explanation before the report.
"""


def build_report_generation_prompt(
    # Agent 1 outputs
    incident_id: str,
    incident_type: str,
    severity: str,
    affected_service: str,
    business_impact: str,
    category: str,
    reported_at: str,
    raw_summary: str,
    # Agent 2 output
    timeline_json: str,
    # Agent 3 outputs
    evidence_quality: str,
    evidence_confidence: int,
    validation_notes: str,
    missing_information: str,
    # Agent 4 outputs
    primary_root_cause: str,
    rca_confidence_score: int,
    rca_confidence_label: str,
    reasoning_chain: str,
    contributing_factors: str,
    alternative_causes: str,
    insufficient_evidence: bool,
    # Agent 5 outputs
    immediate_steps: str,
    rollback_steps: str,
    preventive_measures: str,
    monitoring_improvements: str,
    estimated_resolution_time: str,
    escalation_path: str,
    operational_best_practices: str,
) -> str:
    """
    Builds the Report Generation Agent prompt with the complete intelligence package.

    WHY THIS FUNCTION HAS SO MANY PARAMETERS:
        This is the synthesis agent — it needs outputs from ALL five previous agents.
        While having many parameters is unusual, it's the correct design here
        because each parameter comes from a specific, well-named prior agent output.
        The alternative (passing nested dicts) would make the code harder to read
        and maintain.

    Returns:
        str: The complete, ready-to-send prompt for report generation.
    """
    return REPORT_GENERATION_PROMPT.format(
        incident_id=incident_id,
        incident_type=incident_type,
        severity=severity,
        affected_service=affected_service,
        business_impact=business_impact,
        category=category,
        reported_at=reported_at,
        raw_summary=raw_summary,
        timeline_json=timeline_json,
        evidence_quality=evidence_quality,
        evidence_confidence=evidence_confidence,
        validation_notes=validation_notes,
        missing_information=missing_information,
        primary_root_cause=primary_root_cause,
        rca_confidence_score=rca_confidence_score,
        rca_confidence_label=rca_confidence_label,
        reasoning_chain=reasoning_chain,
        contributing_factors=contributing_factors,
        alternative_causes=alternative_causes,
        insufficient_evidence=insufficient_evidence,
        immediate_steps=immediate_steps,
        rollback_steps=rollback_steps,
        preventive_measures=preventive_measures,
        monitoring_improvements=monitoring_improvements,
        estimated_resolution_time=estimated_resolution_time,
        escalation_path=escalation_path,
        operational_best_practices=operational_best_practices,
    )
