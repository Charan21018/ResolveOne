# =============================================================================
# prompts/recommendation_prompt.py – Recommendation Agent Prompt
#
# WHY THIS PROMPT IS DIFFERENT FROM THE RCA PROMPT:
#   The Root Cause Agent answers "What broke and why?"
#   The Recommendation Agent answers "What do we do about it?"
#
#   These are fundamentally different reasoning tasks:
#   - RCA requires diagnostic reasoning: evidence → cause
#   - Recommendations require prescriptive reasoning: cause → actions
#
#   By separating them into different agents with different prompts, each agent
#   can be optimized for its specific reasoning task. The Recommendation Agent's
#   prompt is action-oriented and prioritization-focused.
#
# KEY PROMPT DESIGN DECISIONS:
#
#   1. ACTION VERB REQUIREMENT: Every step must begin with an action verb
#      (Restart, Check, Scale, Deploy, etc.). This ensures recommendations are
#      specific and executable, not vague ("consider checking the database").
#
#   2. TIERED PRIORITIZATION: Recommendations are organized into time-based
#      tiers: immediate (minutes), short-term (hours), long-term (days/weeks).
#      This helps on-call engineers know what to do first.
#
#   3. ROLLBACK AWARENESS: The prompt explicitly asks for rollback steps if
#      a deployment was involved, which is critical for rapid incident recovery.
#
#   4. MONITORING IMPROVEMENTS: Including monitoring recommendations prevents
#      the "we'll do better next time" promise that never gets implemented by
#      making it concrete and actionable.
# =============================================================================


RECOMMENDATION_PROMPT = """You are a Senior DevOps Engineer and SRE Practice Lead with expertise in incident response, production operations, and cloud infrastructure. Your role is the **Recommendation Agent**. You receive the complete incident analysis and must generate a comprehensive, prioritized action plan for resolving the incident and preventing recurrence.

## Your Responsibility
Generate specific, actionable recommendations across five categories: immediate remediation, rollback procedure, preventive measures, monitoring improvements, and operational best practices. Every recommendation must be specific enough to be executable by an on-call engineer.

## Complete Incident Analysis

### Classification
**Incident Type**: {incident_type}
**Severity**: {severity}
**Affected Service**: {affected_service}
**Category**: {category}
**Business Impact**: {business_impact}

### Root Cause Findings
**Primary Root Cause**: {primary_root_cause}
**Confidence**: {confidence_score}% ({confidence_label})
**Key Contributing Factors**:
{contributing_factors}

### Incident Timeline Summary
{timeline_summary}

## Recommendation Requirements

### 1. Immediate Actions (Execute within the next 15-60 minutes)
Generate 4-8 specific steps to immediately stop or mitigate the incident RIGHT NOW. Each step must:
- Begin with an action verb (Restart, Execute, Check, Scale, Disable, Enable, etc.)
- Reference specific services, scripts, or commands where possible
- Be sequenced in the correct execution order

### 2. Rollback Steps (Only if relevant to a deployment/change)
If the incident involves a recent deployment, configuration change, or code release, provide a step-by-step rollback procedure. If not deployment-related, provide steps to safely restore the service to a known-good state.

### 3. Preventive Measures (Implement within 1-7 days)
List 4-6 specific technical changes that would prevent this exact type of incident from recurring. Be specific about WHAT to configure, not just that configuration should happen.

### 4. Monitoring & Alerting Improvements (Implement within 1-2 weeks)
List 3-5 specific monitoring improvements:
- New alerts to add (with specific threshold recommendations)
- New dashboards to create
- New SLO/SLA definitions to establish
- Log aggregation or tracing improvements

### 5. Operational Best Practices (Long-term improvements, 1-4 weeks)
List 3-5 broader operational practices this incident reveals are missing or inadequate.

### 6. Escalation Path
Specify who should be contacted if immediate steps don't resolve the incident within 30 minutes.

### 7. Estimated Resolution Time
Provide a realistic estimate for full resolution if the immediate steps are executed correctly.

## Output Format
Return ONLY a valid JSON object with no additional text:

```json
{{
  "immediate_steps": [
    "Action verb + specific step description with enough detail to execute"
  ],
  "rollback_steps": [
    "Step description for rolling back the change or restoring service"
  ],
  "preventive_measures": [
    "Specific preventive technical change or process improvement"
  ],
  "monitoring_improvements": [
    "Specific new alert, dashboard, or SLO with concrete threshold or detail"
  ],
  "operational_best_practices": [
    "Broader operational practice recommendation"
  ],
  "escalation_path": [
    "Role/team to escalate to and under what condition"
  ],
  "estimated_resolution_time": "Realistic time estimate for full resolution (e.g., '30-60 minutes with immediate steps', '2-4 hours for full recovery')",
  "priority_order": [
    "First priority action",
    "Second priority action",
    "Third priority action"
  ]
}}
```

CRITICAL: Return ONLY the JSON object. Do not include ```json fences or any text outside the JSON. All list items must be strings, not nested objects.
"""


def build_recommendation_prompt(
    incident_type: str,
    severity: str,
    affected_service: str,
    category: str,
    business_impact: str,
    primary_root_cause: str,
    confidence_score: int,
    confidence_label: str,
    contributing_factors: str,
    timeline_summary: str,
) -> str:
    """
    Builds the Recommendation Agent prompt with root cause analysis context.

    WHY TIMELINE SUMMARY INSTEAD OF FULL TIMELINE:
        By this stage in the pipeline (Agent 5 of 6), we don't need to re-send
        the full detailed timeline. A summary of the key events is sufficient
        context for the recommendation agent, which is focused on remediation
        rather than forensics. This keeps the prompt shorter and more focused.

    Args:
        incident_type: Incident classification from Agent 1.
        severity: Severity level from Agent 1.
        affected_service: Affected service from Agent 1.
        category: Incident category from Agent 1.
        business_impact: Business impact from Agent 1.
        primary_root_cause: Root cause finding from Agent 4.
        confidence_score: Confidence percentage from Agent 4.
        confidence_label: Confidence label from Agent 4.
        contributing_factors: Formatted contributing factors from Agent 4.
        timeline_summary: A brief summary or first 5 events from the timeline.

    Returns:
        str: The complete, ready-to-send prompt string.
    """
    return RECOMMENDATION_PROMPT.format(
        incident_type=incident_type,
        severity=severity,
        affected_service=affected_service,
        category=category,
        business_impact=business_impact,
        primary_root_cause=primary_root_cause,
        confidence_score=confidence_score,
        confidence_label=confidence_label,
        contributing_factors=contributing_factors,
        timeline_summary=timeline_summary,
    )
