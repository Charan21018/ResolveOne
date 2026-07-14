import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import settings
from core.state import create_initial_state
from agents.incident_intake_agent import run_incident_intake_agent
from agents.timeline_extraction_agent import run_timeline_extraction_agent

# Make sure env is loaded
print("Validating settings...")
is_ok, err = settings.validate()
if not is_ok:
    print(f"Config error: {err}")
    sys.exit(1)

# Read the payment failure log
log_path = Path(__file__).parent.parent / "sample_logs" / "payment_failure.txt"
with open(log_path, "r") as f:
    log_content = f.read()

# Run agent 1 to get incident summary
state = create_initial_state(
    incident_text="Stripe webhooks are failing.",
    log_content=log_content,
    file_name="payment_failure.txt"
)

print("Running Agent 1...")
res1 = run_incident_intake_agent(state)
state.update(res1)

print("Incident type extracted:", state.get("incident_summary", {}).get("incident_type"))
print("Severity:", state.get("incident_summary", {}).get("severity"))
print("Affected service:", state.get("incident_summary", {}).get("affected_service"))

# Run Agent 2 (Timeline Extraction)
print("Running Agent 2...")
# Run Agent 2 (Timeline Extraction)
print("Running Agent 2...")
from core.gemini_client import get_gemini_client
from prompts.timeline_extraction_prompt import build_timeline_extraction_prompt
from utils.json_parser import extract_json

incident_summary = state.get("incident_summary") or {}
incident_type = incident_summary.get("incident_type", "Unknown Incident")
severity = incident_summary.get("severity", "High")
affected_service = incident_summary.get("affected_service", "Unknown Service")

combined_input = f"=== INCIDENT DESCRIPTION ===\n{state['raw_incident_text']}\n=== END ===\n\n=== LOG FILE (payment_failure.txt) ===\n{state['raw_log_content']}\n=== END ==="

prompt = build_timeline_extraction_prompt(
    raw_input=combined_input,
    incident_type=incident_type,
    severity=severity,
    affected_service=affected_service,
)

client = get_gemini_client()
raw_response = client.generate(prompt=prompt, agent_name="TestTimelineAgent")

print("\n--- RAW RESPONSE (LENGTH:", len(raw_response), ") ---")
print(raw_response)
print("--- END RAW RESPONSE ---")

try:
    parsed = extract_json(
        raw_text=raw_response,
        expected_keys=["timeline"],
        context="TestTimelineAgent",
    )
    print("Parsing Succeeded! Events:", len(parsed.get("timeline", [])))
    print("\n--- EXTRACTED EVENTS TIMESTAMPS ---")
    for i, event in enumerate(parsed.get("timeline", [])):
        print(f"{i+1:02d}. [{event.get('timestamp')}] {event.get('source')} - {event.get('event')[:60]}...")
except Exception as ex:
    print("Parsing Failed with exception:", ex)



