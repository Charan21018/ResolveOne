# =============================================================================
# prompts/timeline_extraction_prompt.py – Timeline Extraction Agent Prompt
#
# WHY THIS PROMPT IS DESIGNED THIS WAY:
#   Real incident logs contain thousands of noisy lines: health checks, metrics
#   scraping, successful requests, debug statements. The Timeline Extraction
#   Agent must act like a skilled SRE who scans logs and highlights only the
#   events that matter for understanding the incident sequence.
#
# KEY PROMPT DESIGN DECISIONS:
#
#   1. EXPLICIT NOISE FILTERING GUIDANCE: The prompt tells the model WHAT TO
#      IGNORE (health checks, successful requests, DEBUG messages). This prevents
#      the output from being polluted with irrelevant events.
#
#   2. CHRONOLOGICAL ORDERING: The prompt requires events to be sorted by time.
#      This is critical for the root cause agent which needs temporal relationships.
#
#   3. STRUCTURED EVENT FORMAT: Each event must have exactly the same fields
#      (timestamp, event, source, severity, relevant). Consistent structure
#      enables the UI to render a clean timeline table.
#
#   4. MAX EVENT COUNT: We cap at 30 events to ensure the output stays within
#      token limits and focuses on the most significant events.
# =============================================================================


TIMELINE_EXTRACTION_PROMPT = """You are an expert Site Reliability Engineer (SRE) specializing in log analysis and incident forensics. Your role is the **Timeline Extraction Agent**. You receive raw incident log data and must extract a clean, chronological sequence of significant events that are relevant to understanding the incident.

## Your Responsibility
Parse the provided log content, identify meaningful events, filter out noise, and produce a structured timeline of events ordered from earliest to latest.

## Incident Summary (from previous agent)
**Incident Type**: {incident_type}
**Severity**: {severity}
**Affected Service**: {affected_service}

## Raw Log / Incident Data to Analyze
{raw_input}

## Extraction Rules

### What TO Extract (relevant events):
- Service crashes, restarts, or failures
- Error messages, exceptions, and stack traces (first occurrence)
- Timeout messages and connection failures  
- Resource exhaustion (memory, disk, CPU, connection pool)
- Configuration changes or deployments detected in logs
- Authentication failures or security events
- Database errors, query failures, or connection pool issues
- Application startup/shutdown events
- Load balancer or health check failures
- Auto-scaling events (scale-up, scale-down, launch failures)
- Alert triggers and on-call notifications
- Recovery events (service restored, fallback activated)
- Any event that a forensic investigator would highlight

### What to FILTER OUT (noise):
- Successful health check responses (GET /health 200 OK)
- Successful routine requests with 200 status codes
- DEBUG or TRACE level log messages (unless they show the root cause)
- Repetitive identical log lines (show only the first and last occurrence)
- Metrics scraping requests (GET /metrics, prometheus scrape)
- Access log entries for normal business traffic
- Heartbeat or keep-alive messages

## Timeline Construction Rules
1. Sort events chronologically (earliest first)
2. Include no more than 30 most significant events
3. If the same error appears repeatedly, note the first and last occurrence with a count
4. Use the exact timestamp format from the logs (do not convert or normalize)
5. For the `source` field, use the service/component name (e.g., "PostgreSQL", "nginx", "payment-service", "Redis")
6. For the `severity` field, use: INFO, WARN, ERROR, or CRITICAL
7. Set `relevant` to true for events directly related to the incident, false for contextual background events

## Output Format
Return ONLY a valid JSON object with no additional text. Use this exact schema:

```json
{{
  "timeline": [
    {{
      "timestamp": "exact timestamp string from the log",
      "event": "concise but complete description of what happened (1-2 sentences)",
      "source": "component or service name",
      "severity": "INFO|WARN|ERROR|CRITICAL",
      "relevant": true
    }}
  ],
  "total_events_found": integer,
  "extraction_notes": "Brief note about any extraction decisions made (e.g., 'Omitted 150 identical timeout errors, showing first and last occurrence')"
}}
```

CRITICAL: Return ONLY the JSON object. Do not include ```json fences or any text outside the JSON.
"""


def build_timeline_extraction_prompt(
    raw_input: str,
    incident_type: str,
    severity: str,
    affected_service: str,
) -> str:
    """
    Builds the Timeline Extraction Agent prompt with incident context and raw data.

    WHY WE INJECT INCIDENT CONTEXT:
        By telling the Timeline agent what kind of incident we're dealing with
        (from Agent 1's output), the model can make better decisions about which
        log lines are relevant. A database incident makes database error lines
        most relevant; a deployment failure makes deployment logs most relevant.

    Args:
        raw_input: The combined incident text and log file content.
        incident_type: The incident type from the Incident Intake Agent output.
        severity: The severity level from the Incident Intake Agent output.
        affected_service: The affected service name from the Incident Intake Agent.

    Returns:
        str: The complete, ready-to-send prompt string.
    """
    return TIMELINE_EXTRACTION_PROMPT.format(
        raw_input=raw_input,
        incident_type=incident_type,
        severity=severity,
        affected_service=affected_service,
    )
