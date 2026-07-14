# =============================================================================
# core/gemini_client.py – Singleton Gemini API Client
#
# WHY THIS FILE EXISTS:
#   This is one of the most important architectural decisions in SentinelAI:
#   the Gemini client is initialized EXACTLY ONCE and shared across ALL agents.
#
# WHY INITIALIZE THE CLIENT ONLY ONCE:
#   1. PERFORMANCE: Each client initialization authenticates with the Google
#      API. Creating it once avoids repeated authentication overhead.
#
#   2. CONSISTENCY: All agents use the same model, temperature, and safety
#      settings. If we allowed each agent to create its own client, one agent
#      might accidentally use a different model or configuration.
#
#   3. CENTRALIZED ERROR HANDLING: API key validation, connection errors, and
#      rate limit handling all happen in one place. Agents don't need to
#      worry about client initialization – they just call generate().
#
#   4. TESTABILITY: In unit tests, we can mock this single client instead of
#      mocking multiple individual clients across all agent files.
#
#   5. RESOURCE EFFICIENCY: A single client uses a single connection pool.
#      Multiple clients would each maintain separate HTTP connections.
#
# SDK NOTE:
#   This module uses the `google-genai` package (import google.genai) which is
#   the current, actively maintained Google AI SDK. The older `google-generativeai`
#   package (import google.generativeai) has been deprecated.
#
# HOW IT WORKS:
#   The GeminiClient class wraps the google.genai SDK. It's instantiated
#   once via get_gemini_client() which uses a module-level cache (_client_instance).
#   Every agent imports get_gemini_client() and calls generate() on the result.
#
# RESPONSIBILITIES:
#   - Initialize the google-genai SDK with the API key
#   - Configure the GenerativeModel with generation config
#   - Provide a generate() method that all agents call
#   - Handle API errors gracefully and translate them to user-friendly messages
#   - Log API call metadata for debugging
# =============================================================================

import logging
import time
from typing import Optional

from config.settings import settings

# Configure module-level logger.
# WHY: Using Python's standard logging library (not print()) ensures log messages
# can be controlled by log level, redirected to files, and filtered in production.
logger = logging.getLogger(__name__)


class GeminiClient:
    """
    A wrapper around the Google Gen AI SDK providing a clean interface
    for all SentinelAI agents to generate text content.

    WHY A WRAPPER CLASS (not direct SDK usage):
        By wrapping the SDK in our own class, we can:
        1. Add retry logic without changing agent code
        2. Add logging to every API call
        3. Standardize error handling across all agents
        4. Add token counting or cost tracking in the future
        5. Switch to a different LLM provider by only changing this file

    Attributes:
        model_name: The name of the Gemini model being used.
        temperature: The sampling temperature for generation.
        max_output_tokens: Maximum tokens in the generated response.
        _call_count: Counter tracking total API calls made (for debugging).
        _client: The initialized google.genai.Client instance.
    """

    def __init__(self) -> None:
        """
        Initializes the Gemini client with settings from config.

        Internal workflow:
            1. Validate that GOOGLE_API_KEY is present
            2. Initialize the google.genai.Client with the API key
            3. Store configuration for generation calls

        Raises:
            ValueError: If GOOGLE_API_KEY is not set in environment
            Exception: If the Gemini SDK fails to initialize
        """
        # Store configuration for later reference and logging
        self.model_name = settings.gemini_model
        self.temperature = settings.gemini_temperature
        self.max_output_tokens = settings.gemini_max_output_tokens
        self._call_count = 0

        # Validate API key before attempting to use the SDK
        # This provides a clear error message instead of a cryptic SDK exception
        if not settings.google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is not set. "
                "Please configure your .env file before running SentinelAI."
            )

        # ── Initialize the google.genai Client ───────────────────────────────
        # The new google-genai SDK uses a Client object initialized with the API key.
        # WHY CLIENT PATTERN: Unlike the older SDK which used global configuration
        # (genai.configure()), the new SDK uses an explicit client object per session.
        # This is more Pythonic and testable.
        try:
            import google.genai as genai
            self._genai = genai
            self._client = genai.Client(api_key=settings.google_api_key)

            logger.info(
                f"GeminiClient initialized. "
                f"Model: {self.model_name}, Temperature: {self.temperature}"
            )
        except ImportError:
            raise ImportError(
                "Could not import 'google.genai'. "
                "Please install it with: pip install google-genai"
            )
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {str(e)}")
            raise

    def generate(
        self,
        prompt: str,
        agent_name: str = "Unknown Agent",
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> str:
        """
        Generates content using the Gemini API with automatic retry logic.

        WHY RETRY LOGIC:
            The Gemini API (like any external API) can experience transient
            failures: network hiccups, temporary rate limits, or brief service
            outages. Retrying with exponential backoff handles these gracefully
            without failing the entire incident analysis workflow.

        WHY THIS IS THE ONLY GENERATE METHOD:
            All agents use this single method. This ensures that logging,
            retry logic, and error handling are applied consistently across
            every API call in the application.

        Args:
            prompt: The complete prompt string to send to Gemini.
            agent_name: Human-readable name of the calling agent (for logging).
            max_retries: Maximum number of retry attempts before giving up.
            retry_delay: Base delay in seconds between retries (doubles each attempt).

        Returns:
            str: The generated text response from Gemini.

        Raises:
            ValueError: If the API returns an empty or blocked response.
            RuntimeError: If all retry attempts are exhausted.

        Internal workflow:
            1. Track the call for debugging
            2. Attempt to call the Gemini API
            3. Extract the text from the response
            4. On failure, wait and retry with exponential backoff
            5. After max_retries, raise a descriptive RuntimeError
        """
        self._call_count += 1
        call_id = self._call_count

        logger.info(
            f"[{agent_name}] API Call #{call_id} | "
            f"Prompt length: {len(prompt)} chars"
        )

        last_error: Optional[Exception] = None

        # Retry loop with exponential backoff
        for attempt in range(1, max_retries + 1):
            try:
                start_time = time.time()

                # ── Generate content using the new google.genai SDK ───────────
                # The new SDK uses client.models.generate_content() with a config object.
                # GenerateContentConfig holds temperature, max_output_tokens, etc.
                from google.genai import types as genai_types

                config_args = {
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_output_tokens,
                    "top_p": 0.8,
                }

                # Disable thinking for gemini-2.5-flash models. This prevents thinking tokens
                # from consuming the output token budget (which causes response truncation) and
                # dramatically reduces latency for extraction and formatting tasks.
                # Gemini 2.5 Pro does not support thinking_budget=0, and older 1.5 models do not support it.
                if "2.5-flash" in self.model_name.lower():
                    config_args["thinking_config"] = genai_types.ThinkingConfig(
                        thinking_budget=0
                    )

                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(**config_args),
                )

                elapsed = time.time() - start_time

                # Validate that the response contains actual text content.
                response_text = response.text if hasattr(response, 'text') else None

                if not response_text:
                    raise ValueError(
                        f"Gemini returned an empty response for {agent_name}. "
                        "This may be due to safety filters or an invalid prompt."
                    )

                logger.info(
                    f"[{agent_name}] Call #{call_id} completed in {elapsed:.2f}s | "
                    f"Response: {len(response_text)} chars"
                )

                return response_text

            except ValueError as e:
                # ValueError means empty/blocked response – don't retry, fail fast
                logger.error(f"[{agent_name}] Empty response error: {str(e)}")
                raise

            except Exception as e:
                last_error = e
                error_type = type(e).__name__

                if attempt < max_retries:
                    # Exponential backoff: wait 2s, then 4s, then 8s
                    wait_time = retry_delay * (2 ** (attempt - 1))
                    logger.warning(
                        f"[{agent_name}] Attempt {attempt}/{max_retries} failed "
                        f"({error_type}): {str(e)}. Retrying in {wait_time:.1f}s..."
                    )
                    time.sleep(wait_time)
                else:
                    logger.error(
                        f"[{agent_name}] All {max_retries} attempts exhausted. "
                        f"Last error: {str(e)}"
                    )

        # If we reach here, all retries failed
        raise RuntimeError(
            f"Gemini API call failed after {max_retries} attempts for {agent_name}. "
            f"Last error: {str(last_error)}. "
            "Please check your API key, network connection, and API quota."
        ) from last_error

    def get_model_info(self) -> dict:
        """
        Returns metadata about the current Gemini client configuration.

        WHY THIS EXISTS:
            Used by the Streamlit UI to display which model is running,
            and for debugging to confirm the correct configuration is active.

        Returns:
            dict: Configuration metadata including model name, temperature,
                  max tokens, and total API calls made this session.
        """
        return {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "total_api_calls": self._call_count,
        }


# =============================================================================
# Module-level singleton cache
# WHY A MODULE-LEVEL VARIABLE:
#   Python caches module imports, so this variable is initialized once when
#   core.gemini_client is first imported. Subsequent imports reuse the cached
#   module, which means _client_instance is never recreated.
# =============================================================================
_client_instance: Optional[GeminiClient] = None


def get_gemini_client() -> GeminiClient:
    """
    Returns the singleton GeminiClient instance, creating it on first call.

    WHY LAZY INITIALIZATION:
        The client is created on first use rather than at import time. This
        allows Streamlit to display the UI and validate configuration before
        attempting to connect to the Gemini API. If we initialized at import
        time and the API key was missing, the app would crash before showing
        any helpful error message.

    HOW THE SINGLETON PATTERN WORKS HERE:
        - First call: _client_instance is None --> creates GeminiClient --> caches it
        - Subsequent calls: _client_instance already set --> returns cached instance

    Returns:
        GeminiClient: The initialized, cached Gemini client instance.

    Raises:
        ValueError: If GOOGLE_API_KEY is missing or invalid.
    """
    global _client_instance

    if _client_instance is None:
        logger.info("Initializing GeminiClient (first use)...")
        _client_instance = GeminiClient()

    return _client_instance


def reset_client() -> None:
    """
    Resets the singleton client, forcing re-initialization on the next call.

    WHY THIS EXISTS:
        Useful in testing scenarios where we need to reinitialize the client
        with different settings, or in cases where the API key changes at runtime.

    Note:
        This is primarily a testing/debugging utility. In normal operation,
        the client is never reset.
    """
    global _client_instance
    _client_instance = None
    logger.info("GeminiClient reset. Will reinitialize on next use.")
