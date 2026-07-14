# =============================================================================
# prompts/root_cause_prompt.py – Root Cause Analysis Agent Prompt
#
# WHY THIS IS THE MOST CAREFULLY DESIGNED PROMPT:
#   The Root Cause Analysis Agent is the reasoning engine of SentinelAI. It
#   represents the highest-value output of the entire pipeline. A poorly designed
#   RCA prompt leads to one of two failure modes:
#
#   1. OVERCONFIDENCE: The model invents a root cause even when evidence is weak,
#      leading to wasted remediation effort on the wrong problem.
#
#   2. PARALYSIS: The model is so cautious it never commits to a root cause,
#      providing no actionable guidance.
#
#   This prompt is designed to navigate between these extremes by:
#
#   1. GROUNDING IN EVIDENCE: The prompt forces the model to cite specific
#      timeline events and evidence items as support for its conclusion.
#      A "reasoning chain" must be provided, not just a conclusion.
#
#   2. STRUCTURED REASONING FORMAT: We ask for a step-by-step reasoning chain
#      (similar to Chain-of-Thought prompting) which has been shown to dramatically
#      improve reasoning accuracy in complex analytical tasks.
#
#   3. EXPLICIT UNCERTAINTY HANDLING: The prompt provides a clear path for the
#      model to say "insufficient evidence" with specific reasons, rather than
#      hallucinating a confident-sounding root cause.
#
#   4. ALTERNATIVE CAUSES: Requiring alternative hypotheses forces the model
#      to consider multiple explanations, which mirrors real SRE practice.
#
#   5. CONFIDENCE SCORING: A concrete 0-100 score makes uncertainty quantifiable
#      and displayable in the UI, signaling to readers when to trust the analysis.
# =============================================================================


ROOT_CAUSE_PROMPT = """You are a Principal Site Reliability Engineer and incident forensics expert with 20+ years of experience performing root cause analysis on production incidents at Fortune 500 companies. Your role is the **Root Cause Analysis Agent** — the reasoning engine of the SentinelAI system.

## Your Responsibility
Synthesize all available evidence — the incident summary, validated timeline, and evidence assessment — to identify the most probable root cause of the incident. You must reason methodically and cite specific evidence for every conclusion you reach.

## ⚠️ Critical Rules for Honest Analysis
1. If the evidence is insufficient (as flagged by the Evidence Validation Agent), explicitly state that and explain what additional information is needed. Do NOT fabricate a root cause.
2. Every claim in your reasoning chain must be supported by a specific event from the timeline.
3. A confidence score of 70+ means you are reasonably confident. Below 50 means significant uncertainty.
4. Consider both technical causes (code, config, infrastructure) and process causes (deployment process, change management failures).

## Incident Intelligence Package

### Incident Classification
**Incident Type**: {incident_type}
**Severity**: {severity}
**Affected Service**: {affected_service}
**Business Impact**: {business_impact}
**Category**: {category}

### Executive Summary
{raw_summary}

### Validated Evidence Assessment
**Evidence Quality**: {evidence_quality}
**Evidence Confidence**: {evidence_confidence}%
**Can Determine Root Cause**: {can_determine_root_cause}
**Validation Notes**: {validation_notes}

### Supporting Evidence Items
{supporting_evidence}

### Missing Information
{missing_information}

### Incident Timeline
{timeline_json}

## Analysis Methodology
Perform your root cause analysis using the following methodology:

**Step 1 – Temporal Analysis**: Identify the first anomalous event in the timeline. This is often the root cause or closest precursor to it.

**Step 2 – Causal Chain Tracing**: Trace forward from the first anomaly: Event A caused Event B, which caused Event C. Build the complete causal chain.

**Step 3 – Hypothesis Formation**: Based on the causal chain, form 1-3 specific hypotheses about the root cause.

**Step 4 – Evidence Cross-Reference**: For each hypothesis, list the evidence that supports it and the evidence that contradicts it.

**Step 5 – Hypothesis Elimination**: Eliminate hypotheses that are contradicted by evidence. Select the remaining hypothesis with the most supporting evidence.

**Step 6 – Confidence Assessment**: Assign a confidence score based on: strength of evidence, completeness of timeline, absence of contradictions, and how many assumptions were required.

**Step 7 – Contributing Factors**: Identify systemic or environmental factors that allowed the root cause to have such a significant impact (e.g., "missing circuit breaker", "inadequate monitoring", "no automatic failover").

## Output Format
Return ONLY a valid JSON object with no additional text:

```json
{{
  "insufficient_evidence": false,
  "insufficient_reason": "",
  "primary_root_cause": "Clear, specific 1-2 sentence statement of the root cause",
  "confidence_score": integer (0-100),
  "confidence_label": "High|Medium|Low|Insufficient",
  "reasoning_chain": [
    "Step 1: [specific observation from timeline with timestamp] indicates [what it means]",
    "Step 2: [next observation] followed because [causal explanation]",
    "Step 3: [continued chain...]",
    "Step 4-6: Continue until the root cause is reached"
  ],
  "evidence_used": [
    "Specific event or evidence item that directly supports this root cause"
  ],
  "alternative_causes": [
    {{
      "cause": "Description of alternative root cause hypothesis",
      "likelihood": "Low|Medium",
      "why_less_likely": "Specific reason this hypothesis is less likely than the primary"
    }}
  ],
  "contributing_factors": [
    "Systemic or environmental factor that amplified the incident impact"
  ]
}}
```

If insufficient_evidence is true, set primary_root_cause to a clear explanation of what cannot be determined and why, and fill insufficient_reason with a detailed explanation.

CRITICAL: Return ONLY the JSON object. Do not include ```json fences or any text outside the JSON.
"""


def build_root_cause_prompt(
    incident_type: str,
    severity: str,
    affected_service: str,
    business_impact: str,
    category: str,
    raw_summary: str,
    evidence_quality: str,
    evidence_confidence: int,
    can_determine_root_cause: bool,
    validation_notes: str,
    supporting_evidence: str,
    missing_information: str,
    timeline_json: str,
) -> str:
    """
    Builds the Root Cause Analysis Agent prompt with the full intelligence package.

    WHY SO MANY PARAMETERS:
        The RCA Agent is a synthesis agent — it needs outputs from ALL previous
        agents to reason effectively. The incident summary (Agent 1), timeline
        (Agent 2), and evidence assessment (Agent 3) all feed into this prompt.
        This is the core value proposition of a multi-agent pipeline over a
        single monolithic prompt.

    Args:
        incident_type: Incident classification from Agent 1.
        severity: Severity level from Agent 1.
        affected_service: Affected service name from Agent 1.
        business_impact: Business impact description from Agent 1.
        category: Incident category from Agent 1.
        raw_summary: Executive summary from Agent 1.
        evidence_quality: Evidence quality rating from Agent 3.
        evidence_confidence: Evidence confidence percentage from Agent 3.
        can_determine_root_cause: Boolean from Agent 3.
        validation_notes: Validation notes from Agent 3.
        supporting_evidence: Formatted list of supporting evidence from Agent 3.
        missing_information: Formatted list of missing info from Agent 3.
        timeline_json: JSON string of the timeline events from Agent 2.

    Returns:
        str: The complete, ready-to-send prompt string.
    """
    return ROOT_CAUSE_PROMPT.format(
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
        supporting_evidence=supporting_evidence,
        missing_information=missing_information,
        timeline_json=timeline_json,
    )
