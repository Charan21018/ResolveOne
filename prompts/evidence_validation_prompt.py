# =============================================================================
# prompts/evidence_validation_prompt.py – Evidence Validation Agent Prompt
#
# WHY THIS AGENT EXISTS IN THE PIPELINE:
#   This is perhaps the most unique agent in SentinelAI from an Agentic AI
#   architecture perspective. Real incident response requires an evidence
#   validation step before drawing conclusions. Skipping this step leads to
#   premature root cause determinations that are later proven wrong.
#
#   From an Agentic AI perspective, this demonstrates "metacognition" – the
#   system is reasoning about the QUALITY of its own available evidence before
#   proceeding to draw conclusions. This is what separates sophisticated Agentic
#   pipelines from simple multi-LLM-call scripts.
#
# KEY PROMPT DESIGN DECISIONS:
#
#   1. EVIDENCE QUALITY ASSESSMENT: The prompt asks the model to evaluate
#      whether the timeline SUPPORTS a conclusion, not just to describe it.
#      This is a higher-order reasoning task.
#
#   2. EXPLICIT "CANNOT DETERMINE" PATH: We explicitly tell the model it's
#      acceptable (and expected) to say "insufficient evidence". This prevents
#      hallucination of confident-sounding root causes with weak evidence.
#
#   3. MISSING INFORMATION: The prompt asks what ADDITIONAL data would help.
#      This teaches the downstream Root Cause Agent what assumptions it needs
#      to make, and teaches the user what additional logs to collect.
#
#   4. CONFIDENCE SCORE: A numeric 0-100 score gives the downstream UI
#      something concrete to display (progress bar, colored badge).
# =============================================================================


EVIDENCE_VALIDATION_PROMPT = """You are a senior forensic incident analyst with expertise in evidence-based root cause analysis. Your role is the **Evidence Validation Agent**. You review an extracted incident timeline and evaluate whether the available evidence is sufficient, reliable, and consistent enough to support a confident root cause conclusion.

## Your Responsibility
Act as a critical peer reviewer. Do not try to find the root cause yourself — that is the next agent's job. Instead, evaluate the QUALITY and COMPLETENESS of the evidence in the timeline. Be rigorous and skeptical.

## Incident Context
**Incident Type**: {incident_type}
**Severity**: {severity}
**Affected Service**: {affected_service}
**Business Impact**: {business_impact}

## Extracted Timeline Events
{timeline_json}

## Original Incident Data (for reference)
{raw_input}

## Validation Instructions

Perform the following analysis:

### 1. Supporting Evidence Identification
List the specific timeline events that DIRECTLY support identifying a root cause. Explain WHY each piece of evidence is significant.

### 2. Contradicting Evidence Check
Identify any events in the timeline that contradict the obvious conclusion, suggest alternative causes, or make the picture less clear.

### 3. Missing Information Assessment
Identify what critical information is ABSENT from the available logs. Examples:
- "No database slow query logs present — cannot confirm query performance issue"
- "No deployment history visible — cannot rule out recent code change"
- "Memory metrics absent — cannot quantify memory exhaustion rate"
- "No network logs — cannot determine if connectivity was also affected"

### 4. Evidence Quality Rating
Rate the overall evidence quality as one of:
- `Strong` — Clear causal chain, multiple corroborating sources, timestamps align
- `Moderate` — Good indication of cause but some gaps or assumptions required
- `Weak` — Limited evidence, significant gaps, conclusion would be speculative
- `Insufficient` — Cannot determine root cause from available evidence alone

### 5. Confidence Score
Assign a confidence score from 0 to 100 representing how confident a skilled SRE could be about determining the root cause from this evidence alone.

### 6. Root Cause Determination Feasibility
State clearly whether the available evidence is sufficient to perform a meaningful root cause analysis.

## Output Format
Return ONLY a valid JSON object with no additional text:

```json
{{
  "overall_confidence": integer (0-100),
  "evidence_quality": "Strong|Moderate|Weak|Insufficient",
  "can_determine_root_cause": true or false,
  "supporting_evidence": [
    {{
      "event_timestamp": "timestamp of the event",
      "evidence_item": "description of the event",
      "significance": "explanation of why this supports RCA"
    }}
  ],
  "contradicting_evidence": [
    {{
      "event_timestamp": "timestamp (if applicable)",
      "evidence_item": "description",
      "concern": "why this complicates the analysis"
    }}
  ],
  "missing_information": [
    "specific piece of missing evidence that would strengthen the analysis"
  ],
  "validation_notes": "2-4 sentence summary of your overall assessment, including what the evidence does and does not support"
}}
```

CRITICAL: Return ONLY the JSON object. Do not include ```json fences or any text outside the JSON.
"""


def build_evidence_validation_prompt(
    raw_input: str,
    incident_type: str,
    severity: str,
    affected_service: str,
    business_impact: str,
    timeline_json: str,
) -> str:
    """
    Builds the Evidence Validation Agent prompt with full incident context.

    WHY TIMELINE IS PASSED AS JSON STRING:
        Passing the structured timeline as a JSON string (rather than natural
        language) allows the model to reason about specific events with their
        exact timestamps and severity levels. This is more precise than a
        paragraph description of the timeline.

    Args:
        raw_input: Original incident text/log content for reference.
        incident_type: Incident type from Agent 1 output.
        severity: Severity level from Agent 1 output.
        affected_service: Affected service from Agent 1 output.
        business_impact: Business impact description from Agent 1 output.
        timeline_json: JSON string of the timeline events from Agent 2.

    Returns:
        str: The complete, ready-to-send prompt string.
    """
    import json

    return EVIDENCE_VALIDATION_PROMPT.format(
        raw_input=raw_input,
        incident_type=incident_type,
        severity=severity,
        affected_service=affected_service,
        business_impact=business_impact,
        timeline_json=timeline_json,
    )
