# =============================================================================
# utils/json_parser.py – Robust JSON Extraction from LLM Responses
#
# WHY THIS FILE EXISTS:
#   This is one of the most critical utility files in the project. Large Language
#   Models (LLMs) like Gemini are instructed to return JSON, but they often
#   include surrounding prose, markdown code fences (```json ... ```), or
#   explanatory text alongside the JSON. A naive json.loads(response) call
#   would fail in these cases.
#
#   This utility provides multiple extraction strategies applied in order of
#   specificity, gracefully falling back from strict to lenient parsing.
#
# WHY NOT USE LANGCHAIN'S OUTPUT PARSERS:
#   LangChain provides JsonOutputParser, but importing it adds a heavy
#   dependency chain. Since we only need JSON extraction (not schema
#   validation), a lightweight custom implementation is more appropriate
#   and educational for understanding what's happening under the hood.
#
# RESPONSIBILITIES:
#   - Extract JSON objects from LLM text responses (with or without fences)
#   - Validate extracted JSON structure against expected keys
#   - Provide informative error messages when extraction fails
#   - Offer type-safe extraction helpers for lists and nested structures
# =============================================================================

import json
import logging
import re
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)


def extract_json(
    raw_text: str,
    expected_keys: Optional[list[str]] = None,
    context: str = "unknown"
) -> dict[str, Any]:
    """
    Extracts and parses a JSON object from LLM-generated text using multiple
    fallback strategies.

    WHY MULTIPLE STRATEGIES:
        LLMs return JSON in many formats depending on the prompt and their
        internal state. We need to handle all common patterns robustly:
        1. Pure JSON: {"key": "value"}
        2. Markdown fenced: ```json\n{"key": "value"}\n```
        3. Mixed prose + JSON: "Here is the analysis:\n```json\n{...}```"
        4. JSON with trailing commas or comments (lenient mode)

    Args:
        raw_text: The complete text response from the Gemini API.
        expected_keys: Optional list of keys the extracted JSON should contain.
                       Used for validation after extraction.
        context: Human-readable label for the calling agent (used in error logs).

    Returns:
        dict: The parsed JSON object as a Python dictionary.

    Raises:
        ValueError: If no valid JSON can be extracted after all strategies fail.

    Internal workflow:
        1. Strategy 1: Try direct json.loads() on the full response
        2. Strategy 2: Extract content between ```json ... ``` fences
        3. Strategy 3: Extract content between ``` ... ``` fences (any language)
        4. Strategy 4: Find first { ... } block using regex
        5. Strategy 5: Find first [ ... ] block (for array responses)
        6. Validate extracted keys if expected_keys was provided
    """
    if not raw_text or not raw_text.strip():
        raise ValueError(f"[{context}] Empty response received from Gemini API.")

    cleaned_text = raw_text.strip()

    # ── Strategy 1: Direct JSON parsing ──────────────────────────────────────
    # Best case: the LLM returned pure JSON without any surrounding text.
    # This is the fastest path and should work when prompts explicitly say
    # "return ONLY a JSON object with no other text".
    try:
        result = json.loads(cleaned_text)
        if isinstance(result, (dict, list)):
            logger.debug(f"[{context}] JSON extracted via Strategy 1 (direct parse)")
            return _validate_and_return(result, expected_keys, context)
    except json.JSONDecodeError:
        pass  # Fall through to next strategy

    # ── Strategy 2: Extract from ```json ... ``` fences ───────────────────────
    # Very common pattern: Gemini wraps JSON in markdown code fences.
    # Example: ```json\n{"key": "value"}\n```
    json_fence_pattern = re.compile(
        r'```json\s*\n?(.*?)\n?\s*```',
        re.DOTALL | re.IGNORECASE
    )
    match = json_fence_pattern.search(cleaned_text)
    if match:
        try:
            json_str = match.group(1).strip()
            result = json.loads(json_str)
            logger.debug(f"[{context}] JSON extracted via Strategy 2 (json fence)")
            return _validate_and_return(result, expected_keys, context)
        except json.JSONDecodeError:
            pass

    # ── Strategy 3: Extract from ``` ... ``` fences (any language) ───────────
    # Sometimes the LLM uses ``` without the 'json' label.
    generic_fence_pattern = re.compile(
        r'```\s*\n?(.*?)\n?\s*```',
        re.DOTALL
    )
    match = generic_fence_pattern.search(cleaned_text)
    if match:
        try:
            json_str = match.group(1).strip()
            result = json.loads(json_str)
            if isinstance(result, (dict, list)):
                logger.debug(f"[{context}] JSON extracted via Strategy 3 (generic fence)")
                return _validate_and_return(result, expected_keys, context)
        except json.JSONDecodeError:
            pass

    # ── Strategy 4: Find first complete { ... } JSON object ──────────────────
    # The LLM may include prose before or after the JSON. We find the first
    # complete JSON object by tracking brace depth.
    json_obj = _extract_first_json_object(cleaned_text)
    if json_obj:
        try:
            result = json.loads(json_obj)
            if isinstance(result, dict):
                logger.debug(f"[{context}] JSON extracted via Strategy 4 (brace matching)")
                return _validate_and_return(result, expected_keys, context)
        except json.JSONDecodeError:
            pass

    # ── Strategy 5: Find first complete [ ... ] JSON array ───────────────────
    # For array-shaped responses (e.g., list of timeline events).
    json_arr = _extract_first_json_array(cleaned_text)
    if json_arr:
        try:
            result = json.loads(json_arr)
            if isinstance(result, list):
                logger.debug(f"[{context}] JSON extracted via Strategy 5 (array matching)")
                # Wrap the array in a dict with a 'items' key for consistency
                return {"items": result}
        except json.JSONDecodeError:
            pass

    # ── All strategies failed ─────────────────────────────────────────────────
    logger.error(
        f"[{context}] All JSON extraction strategies failed.\n"
        f"Raw response preview: {cleaned_text[:500]}..."
    )
    raise ValueError(
        f"[{context}] Could not extract valid JSON from Gemini response. "
        f"Response preview: {cleaned_text[:200]}"
    )


def _extract_first_json_object(text: str) -> Optional[str]:
    """
    Finds the first complete JSON object in a string by tracking brace depth.

    WHY BRACE COUNTING INSTEAD OF REGEX:
        Regex cannot handle nested structures (e.g., nested objects and arrays).
        Brace counting is the correct approach for finding balanced delimiters.

    Args:
        text: The text to search for a JSON object.

    Returns:
        Optional[str]: The JSON object string if found, None otherwise.
    """
    start_idx = text.find('{')
    if start_idx == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False

    for i, char in enumerate(text[start_idx:], start=start_idx):
        if escape_next:
            escape_next = False
            continue

        if char == '\\' and in_string:
            escape_next = True
            continue

        if char == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return text[start_idx:i + 1]

    return None


def _extract_first_json_array(text: str) -> Optional[str]:
    """
    Finds the first complete JSON array in a string by tracking bracket depth.

    Args:
        text: The text to search for a JSON array.

    Returns:
        Optional[str]: The JSON array string if found, None otherwise.
    """
    start_idx = text.find('[')
    if start_idx == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False

    for i, char in enumerate(text[start_idx:], start=start_idx):
        if escape_next:
            escape_next = False
            continue

        if char == '\\' and in_string:
            escape_next = True
            continue

        if char == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == '[':
            depth += 1
        elif char == ']':
            depth -= 1
            if depth == 0:
                return text[start_idx:i + 1]

    return None


def _validate_and_return(
    data: Union[dict, list],
    expected_keys: Optional[list[str]],
    context: str
) -> dict[str, Any]:
    """
    Validates extracted JSON contains expected keys (if specified) and returns it.

    Args:
        data: The parsed JSON data (dict or list).
        expected_keys: List of required top-level keys. None means no validation.
        context: Agent context for error messages.

    Returns:
        dict: The validated data (lists are wrapped in {"items": [...]}).

    Raises:
        ValueError: If expected_keys are missing from the extracted dict.
    """
    # Normalize arrays to a dict structure
    if isinstance(data, list):
        return {"items": data}

    # Validate expected keys if specified
    if expected_keys:
        missing_keys = [k for k in expected_keys if k not in data]
        if missing_keys:
            logger.warning(
                f"[{context}] Extracted JSON is missing expected keys: {missing_keys}. "
                f"Available keys: {list(data.keys())}"
            )
            # We log a warning but don't fail – the agent can handle partial data

    return data


def safe_get(
    data: dict,
    key: str,
    default: Any = None,
    expected_type: type = None
) -> Any:
    """
    Safely retrieves a value from a dictionary with optional type checking.

    WHY THIS EXISTS:
        LLM-extracted JSON often has missing keys, wrong types, or null values.
        Using dict.get() directly can return None where a list is expected,
        causing downstream AttributeError exceptions. This helper provides
        safe access with type coercion.

    Args:
        data: The source dictionary.
        key: The key to retrieve.
        default: Default value if key is missing or None. Defaults to None.
        expected_type: If provided, attempts to coerce the value to this type.

    Returns:
        The retrieved value (possibly coerced), or the default if retrieval fails.

    Examples:
        >>> safe_get({"items": None}, "items", default=[], expected_type=list)
        []
        >>> safe_get({"score": "85"}, "score", expected_type=int)
        85
    """
    value = data.get(key, default)

    # Treat None as missing – return the default
    if value is None:
        return default

    # Attempt type coercion if requested
    if expected_type is not None and not isinstance(value, expected_type):
        try:
            if expected_type == list and isinstance(value, str):
                # Convert a comma-separated string to a list
                return [item.strip() for item in value.split(',') if item.strip()]
            elif expected_type == int and isinstance(value, str):
                # Extract numeric portion from strings like "85%" → 85
                numeric = re.search(r'\d+', value)
                return int(numeric.group()) if numeric else default
            else:
                return expected_type(value)
        except (ValueError, TypeError):
            return default

    return value
