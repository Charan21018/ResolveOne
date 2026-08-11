# =============================================================================
# setup_check.py – ResolveOne Setup Verification Script
#
# PURPOSE:
#   Run this script to verify your ResolveOne installation is correct BEFORE
#   running `streamlit run app.py`. It checks all dependencies, configuration,
#   and does a basic Gemini API connectivity test.
#
# USAGE:
#   python setup_check.py
#
# This script is safe to run – it makes one test API call to Gemini
# to verify the API key is valid and the model is accessible.
# =============================================================================

import sys
import os

print("=" * 60)
print("  ResolveOne – Setup Verification Script")
print("=" * 60)
print()


def check(label: str, passed: bool, detail: str = ""):
    """Prints a formatted check result."""
    icon = "✅" if passed else "❌"
    status = "PASS" if passed else "FAIL"
    line = f"  {icon} [{status}] {label}"
    if detail:
        line += f"\n         → {detail}"
    print(line)
    return passed


all_passed = True

# ── Check 1: Python version ────────────────────────────────────────────────
# Added for PR-review agent POC: verifies python version compatibility
py_version = sys.version_info
py_ok = py_version >= (3, 10)
all_passed &= check(
    f"Python {py_version.major}.{py_version.minor}.{py_version.micro}",
    py_ok,
    "Python 3.10+ required" if not py_ok else "Requirement satisfied"
)

print()

# ── Check 2: Required packages ─────────────────────────────────────────────
packages = [
    ("streamlit", "streamlit"),
    ("google-generativeai", "google.generativeai"),
    ("langgraph", "langgraph"),
    ("langchain-core", "langchain_core"),
    ("python-dotenv", "dotenv"),
    ("pydantic", "pydantic"),
    ("typing-extensions", "typing_extensions"),
]

print("  Checking required packages:")
for pkg_name, import_name in packages:
    try:
        __import__(import_name)
        check(f"  {pkg_name}", True)
    except ImportError:
        check(f"  {pkg_name}", False, f"Run: pip install {pkg_name}")
        all_passed = False

print()

# ── Check 3: .env file ─────────────────────────────────────────────────────
env_exists = os.path.exists(".env")
all_passed &= check(
    ".env file exists",
    env_exists,
    "Copy .env.example to .env and add your GOOGLE_API_KEY" if not env_exists else ".env found"
)

# ── Check 4: Configuration validation ─────────────────────────────────────
try:
    from config.settings import settings
    is_valid, error_msg = settings.validate()
    all_passed &= check(
        "Configuration (GOOGLE_API_KEY + GEMINI_MODEL)",
        is_valid,
        error_msg or f"Model: {settings.gemini_model}, Temp: {settings.gemini_temperature}"
    )
except Exception as e:
    check("Configuration loading", False, str(e))
    all_passed = False

print()

# ── Check 5: Module imports ────────────────────────────────────────────────
print("  Checking ResolveOne modules:")
module_checks = [
    ("core.state", "SentinelState"),
    ("core.gemini_client", "GeminiClient"),
    ("workflow.graph", "build_sentinel_graph"),
    ("utils.json_parser", "extract_json"),
    ("utils.log_processor", "LogProcessor"),
]

for module_path, class_name in module_checks:
    try:
        module = __import__(module_path, fromlist=[class_name])
        getattr(module, class_name)
        check(f"  {module_path}.{class_name}", True)
    except Exception as e:
        check(f"  {module_path}.{class_name}", False, str(e))
        all_passed = False

print()

# ── Check 6: Gemini API connectivity test ─────────────────────────────────
if all_passed:
    print("  Testing Gemini API connectivity...")
    try:
        from core.gemini_client import get_gemini_client
        client = get_gemini_client()
        response = client.generate(
            prompt="Reply with exactly: SENTINEL_OK",
            agent_name="SetupCheck",
            max_retries=1,
        )
        api_ok = "SENTINEL_OK" in response or len(response) > 0
        all_passed &= check(
            "Gemini API connectivity",
            api_ok,
            f"Model: {settings.gemini_model} responded successfully"
        )
    except Exception as e:
        check("Gemini API connectivity", False, str(e))
        all_passed = False
else:
    print("  ⏭️  Skipping Gemini API test (fix issues above first)")

print()
print("=" * 60)

if all_passed:
    print("  ✅ ALL CHECKS PASSED! ResolveOne is ready to run.")
    print()
    print("  Start the application with:")
    print("    streamlit run app.py")
else:
    print("  ❌ SOME CHECKS FAILED. Fix the issues above before running.")
    print()
    print("  Common fixes:")
    print("    1. pip install -r requirements.txt")
    print("    2. cp .env.example .env")
    print("    3. Add GOOGLE_API_KEY to .env file")

print("=" * 60)
