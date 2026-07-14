# =============================================================================
# config/settings.py – Centralized Application Configuration
#
# WHY THIS FILE EXISTS:
#   In enterprise applications, configuration should never be scattered across
#   multiple files. A centralized settings module provides a single source of
#   truth for all configuration values. Any module that needs a setting imports
#   it from here instead of calling os.getenv() directly in business logic.
#
# RESPONSIBILITIES:
#   1. Load environment variables from the .env file using python-dotenv
#   2. Define typed, validated configuration constants
#   3. Expose a singleton Settings object used throughout the application
#   4. Validate that required secrets (API keys) are present at startup
#   5. Provide sensible defaults for optional configuration values
#
# HOW IT INTERACTS WITH THE REST OF THE APPLICATION:
#   - core/gemini_client.py reads GOOGLE_API_KEY and GEMINI_MODEL from here
#   - agents/*.py use GEMINI_TEMPERATURE and GEMINI_MAX_OUTPUT_TOKENS via client
#   - app.py reads APP_NAME, APP_VERSION for display in the Streamlit UI
#   - utils/*.py use FILE_SIZE_LIMIT for upload validation
# =============================================================================

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# python-dotenv automatically reads the .env file and loads each KEY=VALUE pair
# into os.environ. This must be called BEFORE any os.getenv() calls.
# WHY: Keeps secrets out of source code while still making them accessible
# through the standard Python environment variable mechanism.
from dotenv import load_dotenv

# ── Load .env file ────────────────────────────────────────────────────────────
# Resolve the path to the .env file relative to this config file's location.
# Using Path(__file__).parent.parent navigates from config/ up to the project root.
_PROJECT_ROOT = Path(__file__).parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"

# load_dotenv() returns True if the .env file was found and loaded.
# override=False means existing environment variables take precedence over .env
# (useful when deploying to cloud environments where secrets are injected).
_env_loaded = load_dotenv(dotenv_path=_ENV_FILE, override=False)


@dataclass(frozen=True)
class Settings:
    """
    Centralized, immutable configuration object for SentinelAI.

    WHY FROZEN DATACLASS:
        Using frozen=True makes the Settings object immutable after creation.
        This prevents accidental modification of global configuration during
        runtime, which is a common source of subtle bugs in large applications.

    WHY DATACLASS INSTEAD OF A PLAIN DICT:
        Dataclasses provide type hints, IDE autocompletion, and attribute-style
        access (settings.api_key) rather than dictionary-style (settings['api_key']).
        This makes the code more readable and easier to refactor.

    Attributes:
        google_api_key: Google AI Studio API key for authenticating Gemini calls.
        gemini_model: Name of the Gemini model to use for all agents.
        gemini_temperature: Sampling temperature controlling LLM output randomness.
        gemini_max_output_tokens: Maximum token count for each LLM response.
        app_name: Display name shown in the Streamlit UI.
        app_version: Semantic version string displayed in the UI footer.
        app_env: Deployment environment (development | staging | production).
        max_log_file_size_mb: Maximum allowed size for uploaded log files.
        supported_file_extensions: Tuple of allowed upload file extensions.
        project_root: Absolute path to the project root directory.
        sample_logs_dir: Absolute path to the sample_logs/ directory.
    """

    # ── Required: Google AI credentials ──────────────────────────────────────
    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))

    # ── Gemini model configuration ────────────────────────────────────────────
    # gemini-2.5-flash is the default: fast, cost-effective, capable enough for
    # structured JSON extraction and multi-step reasoning tasks.
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    )

    # Low temperature (0.2) for factual, deterministic incident analysis.
    # Higher values produce more creative but less reliable outputs.
    gemini_temperature: float = field(
        default_factory=lambda: float(os.getenv("GEMINI_TEMPERATURE", "0.2"))
    )

    # 8192 tokens is sufficient for detailed multi-section agent responses.
    gemini_max_output_tokens: int = field(
        default_factory=lambda: int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "8192"))
    )

    # ── Application metadata ──────────────────────────────────────────────────
    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "ResolveOne"))
    app_version: str = field(
        default_factory=lambda: os.getenv("APP_VERSION", "1.0.0")
    )
    app_env: str = field(
        default_factory=lambda: os.getenv("APP_ENV", "development")
    )

    # ── File upload constraints ───────────────────────────────────────────────
    max_log_file_size_mb: int = 5  # Maximum upload size in megabytes

    # Only .txt files are supported for log uploads (realistic for syslog/app logs)
    supported_file_extensions: tuple = (".txt",)

    # ── Path constants ────────────────────────────────────────────────────────
    project_root: Path = field(default_factory=lambda: _PROJECT_ROOT)
    sample_logs_dir: Path = field(
        default_factory=lambda: _PROJECT_ROOT / "sample_logs"
    )

    def validate(self) -> tuple[bool, Optional[str]]:
        """
        Validates that all required configuration values are present and valid.

        WHY THIS METHOD EXISTS:
            Rather than letting the application crash deep inside an agent with
            a cryptic error, we validate upfront at startup. This gives the user
            a clear, actionable error message immediately.

        Returns:
            tuple[bool, Optional[str]]: (is_valid, error_message)
                - (True, None) if all configuration is valid
                - (False, "descriptive error") if something is wrong

        Validation checks performed:
            1. GOOGLE_API_KEY is not empty
            2. GOOGLE_API_KEY does not still contain the placeholder text
            3. gemini_model is a non-empty string
            4. gemini_temperature is within the valid range [0.0, 1.0]
        """
        # Check 1: API key must be present
        if not self.google_api_key:
            return False, (
                "❌ GOOGLE_API_KEY is not set. "
                "Please copy .env.example to .env and add your Google AI Studio API key. "
                "Get your key at: https://aistudio.google.com/app/apikey"
            )

        # Check 2: API key must not be the placeholder from .env.example
        if "your_google_ai_studio_api_key_here" in self.google_api_key:
            return False, (
                "❌ GOOGLE_API_KEY still contains the placeholder value. "
                "Please replace it with your actual Google AI Studio API key."
            )

        # Check 3: Model name must be specified
        if not self.gemini_model:
            return False, (
                "❌ GEMINI_MODEL is not set. "
                "Add GEMINI_MODEL=gemini-2.5-flash to your .env file."
            )

        # Check 4: Temperature must be in valid range
        if not (0.0 <= self.gemini_temperature <= 1.0):
            return False, (
                f"❌ GEMINI_TEMPERATURE={self.gemini_temperature} is out of range. "
                "Must be between 0.0 and 1.0."
            )

        return True, None

    def is_development(self) -> bool:
        """Returns True if the application is running in development mode."""
        return self.app_env.lower() == "development"

    def __repr__(self) -> str:
        """Safe string representation that masks the API key."""
        masked_key = (
            f"{self.google_api_key[:8]}...{self.google_api_key[-4:]}"
            if len(self.google_api_key) > 12
            else "***"
        )
        return (
            f"Settings("
            f"model={self.gemini_model}, "
            f"temperature={self.gemini_temperature}, "
            f"env={self.app_env}, "
            f"api_key={masked_key})"
        )


# ── Singleton instance ────────────────────────────────────────────────────────
# WHY A MODULE-LEVEL SINGLETON:
#   Python modules are cached after the first import, so this Settings()
#   instance is created exactly once per Python process. All imports of
#   `from config.settings import settings` share the same object.
#   This is the simplest and most Pythonic way to implement a singleton.
settings = Settings()
