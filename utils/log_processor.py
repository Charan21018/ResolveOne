# =============================================================================
# utils/log_processor.py – Log File Reading and Preprocessing
#
# WHY THIS FILE EXISTS:
#   Real-world incident log files come in many formats, sizes, and encodings.
#   Before feeding log content to AI agents, we need to:
#     1. Read the file safely (handle encoding issues, size limits)
#     2. Validate the content is actually usable log text
#     3. Preprocess it to remove noise that would waste token budget
#     4. Provide metadata about the log (line count, date range, etc.)
#
#   Keeping this logic in a utility means the agents stay focused on AI tasks
#   while preprocessing is handled consistently for all upload paths.
#
# RESPONSIBILITIES:
#   - Read uploaded log files from Streamlit's UploadedFile object
#   - Validate file size, type, and content
#   - Remove truly useless log lines (binary garbage, excessive repetition)
#   - Extract basic metadata from the log content
#   - Prepare a combined input string for agents when both text + log are provided
# =============================================================================

import io
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Maximum number of log lines to send to agents.
# WHY: Gemini has a context window limit. Sending 50,000 lines of logs would
# exceed the token budget and provide diminishing returns. Intelligently
# selecting the most relevant lines is better than truncating blindly.
MAX_LOG_LINES = 2000

# Minimum line length to keep (filter out empty/trivial lines)
MIN_LINE_LENGTH = 10


@dataclass
class LogMetadata:
    """
    Metadata extracted from a parsed log file.

    WHY A DATACLASS:
        This structured object makes it easy to display metadata in the Streamlit
        UI (line count, date range, estimated complexity) without the agents
        needing to re-analyze the raw text.

    Attributes:
        total_lines: Total number of lines in the original file.
        processed_lines: Number of lines after preprocessing.
        estimated_start_time: Earliest timestamp found in the log (if detectable).
        estimated_end_time: Latest timestamp found in the log (if detectable).
        has_errors: Whether any ERROR/CRITICAL lines were detected.
        has_exceptions: Whether stack traces or exception patterns were found.
        file_size_bytes: Original file size in bytes.
        file_name: Name of the uploaded file.
        encoding_used: The character encoding that was used to read the file.
    """
    total_lines: int = 0
    processed_lines: int = 0
    estimated_start_time: Optional[str] = None
    estimated_end_time: Optional[str] = None
    has_errors: bool = False
    has_exceptions: bool = False
    file_size_bytes: int = 0
    file_name: str = ""
    encoding_used: str = "utf-8"


class LogProcessor:
    """
    Handles reading, validation, and preprocessing of incident log files.

    WHY A CLASS (not standalone functions):
        The processor needs to maintain state across multiple methods
        (e.g., the metadata built during validation is used during processing).
        A class makes this clean without threading global variables through
        every function call.

    Usage example:
        processor = LogProcessor()
        result = processor.process_uploaded_file(uploaded_file_object)
        if result.success:
            content = result.content
            metadata = result.metadata
    """

    def __init__(self, max_lines: int = MAX_LOG_LINES) -> None:
        """
        Initializes the LogProcessor with configurable limits.

        Args:
            max_lines: Maximum number of lines to include in the processed output.
                       Lines beyond this limit are dropped to stay within token budget.
        """
        self.max_lines = max_lines

        # Patterns used to identify timestamps in various log formats.
        # WHY MULTIPLE PATTERNS: Real logs use many different timestamp formats.
        self._timestamp_patterns = [
            # ISO 8601: 2024-01-15T14:23:01.123Z
            re.compile(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?'),
            # Common log format: 2024-01-15 14:23:01
            re.compile(r'\d{4}-\d{2}-\d{2}\s\d{2}:\d{2}:\d{2}'),
            # Syslog format: Jan 15 14:23:01
            re.compile(r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}'),
            # Epoch milliseconds: [1705329781123]
            re.compile(r'\[\d{13}\]'),
        ]

        # Patterns for lines that are almost never useful for RCA
        self._noise_patterns = [
            re.compile(r'^\s*#'),                  # Comment lines
            re.compile(r'^\s*$'),                   # Empty/whitespace lines
            re.compile(r'^[-=_*]{10,}$'),           # Separator lines
            re.compile(r'DEBUG.*health.?check', re.IGNORECASE),  # Health check noise
            re.compile(r'GET /health', re.IGNORECASE),           # Health endpoint hits
            re.compile(r'GET /ping', re.IGNORECASE),             # Ping endpoint hits
            re.compile(r'GET /metrics', re.IGNORECASE),          # Metrics scraping
        ]

    def process_uploaded_file(self, uploaded_file) -> "ProcessingResult":
        """
        Processes a Streamlit UploadedFile object and returns cleaned log content.

        WHY STREAMLIT'S UPLOADEDFILE OBJECT:
            Streamlit provides uploaded files as in-memory BytesIO objects.
            We need to read the bytes, decode them, and handle encoding errors
            gracefully because server logs may contain binary garbage.

        Args:
            uploaded_file: A Streamlit UploadedFile object (has .name, .size, .read()).

        Returns:
            ProcessingResult: An object containing success status, content, and metadata.

        Internal workflow:
            1. Validate file extension and size
            2. Try to decode the bytes with UTF-8, fallback to latin-1
            3. Split into lines and preprocess
            4. Extract metadata (timestamps, error counts)
            5. Return cleaned content and metadata
        """
        metadata = LogMetadata(
            file_name=uploaded_file.name,
            file_size_bytes=uploaded_file.size,
        )

        # ── Validation: File extension ────────────────────────────────────────
        if not uploaded_file.name.endswith('.txt'):
            return ProcessingResult(
                success=False,
                error=f"Unsupported file type: '{uploaded_file.name}'. "
                      "Only .txt files are supported for log uploads.",
                metadata=metadata,
            )

        # ── Validation: File size ─────────────────────────────────────────────
        max_bytes = 5 * 1024 * 1024  # 5 MB
        if uploaded_file.size > max_bytes:
            return ProcessingResult(
                success=False,
                error=f"File too large: {uploaded_file.size / 1024 / 1024:.1f} MB. "
                      "Maximum supported size is 5 MB. "
                      "Please upload a smaller log snippet.",
                metadata=metadata,
            )

        # ── Read and decode the file ──────────────────────────────────────────
        # Read all bytes from the Streamlit UploadedFile.
        # WHY .read() THEN SEEK: Some Streamlit versions advance the file pointer
        # on read. We read once and work with the byte string.
        raw_bytes = uploaded_file.read()

        # Try UTF-8 first (most common for modern applications)
        # Fall back to Latin-1 (ISO-8859-1) which can decode any byte sequence
        # WHY LATIN-1 FALLBACK: Older syslog files may contain non-UTF8 bytes.
        #   Latin-1 maps bytes 0-255 directly to unicode, so it never fails.
        content = None
        for encoding in ['utf-8', 'utf-8-sig', 'latin-1']:
            try:
                content = raw_bytes.decode(encoding, errors='replace')
                metadata.encoding_used = encoding
                break
            except Exception:
                continue

        if content is None:
            return ProcessingResult(
                success=False,
                error="Could not decode the log file. "
                      "Please ensure the file is a text file (UTF-8 or Latin-1 encoded).",
                metadata=metadata,
            )

        # ── Process the content ───────────────────────────────────────────────
        processed_content, updated_metadata = self._process_content(content, metadata)

        if not processed_content.strip():
            return ProcessingResult(
                success=False,
                error="The uploaded file appears to be empty or contains only whitespace.",
                metadata=updated_metadata,
            )

        logger.info(
            f"📄 Log file processed: {metadata.file_name} | "
            f"{metadata.total_lines} lines → {metadata.processed_lines} lines"
        )

        return ProcessingResult(
            success=True,
            content=processed_content,
            metadata=updated_metadata,
        )

    def process_text_input(self, text: str) -> "ProcessingResult":
        """
        Processes manually entered incident text (not an uploaded file).

        WHY SEPARATE FROM process_uploaded_file:
            Text input from the Streamlit text area doesn't need file decoding
            or size validation (Streamlit already limits widget input). However,
            we still validate it's non-empty and meaningful.

        Args:
            text: The raw text entered by the user in the Streamlit text area.

        Returns:
            ProcessingResult: Contains the cleaned text and basic metadata.
        """
        if not text or not text.strip():
            return ProcessingResult(
                success=False,
                error="No incident text provided. "
                      "Please enter an incident description or upload a log file.",
            )

        if len(text.strip()) < 50:
            return ProcessingResult(
                success=False,
                error="Incident description too short. "
                      "Please provide at least 50 characters describing the incident.",
            )

        metadata = LogMetadata(
            file_name="text_input",
            file_size_bytes=len(text.encode('utf-8')),
        )
        processed_content, updated_metadata = self._process_content(text, metadata)

        return ProcessingResult(
            success=True,
            content=processed_content,
            metadata=updated_metadata,
        )

    def _process_content(
        self, content: str, metadata: LogMetadata
    ) -> tuple[str, LogMetadata]:
        """
        Core preprocessing logic that cleans and enriches log content.

        WHY PREPROCESSING BEFORE SENDING TO LLM:
            1. Removes noise lines that waste token budget
            2. Extracts metadata the UI needs independently of LLM
            3. Limits line count to stay within context window
            4. Normalizes whitespace for consistent parsing

        Args:
            content: Raw decoded log content.
            metadata: LogMetadata object to populate with extracted information.

        Returns:
            tuple[str, LogMetadata]: Cleaned content string and enriched metadata.

        Internal workflow:
            1. Split into lines and count total
            2. Scan for error/exception patterns and update metadata
            3. Extract timestamp range for metadata
            4. Filter out noise lines
            5. Truncate to max_lines if needed
            6. Join back into a single string
        """
        lines = content.splitlines()
        metadata.total_lines = len(lines)

        timestamps_found = []
        kept_lines = []

        for line in lines:
            # Update error/exception flags by scanning every line
            line_lower = line.lower()
            if any(kw in line_lower for kw in ['error', 'critical', 'fatal', 'exception']):
                metadata.has_errors = True
            if any(kw in line_lower for kw in ['traceback', 'stack trace', 'caused by', 'at line']):
                metadata.has_exceptions = True

            # Extract timestamps for metadata
            for pattern in self._timestamp_patterns:
                match = pattern.search(line)
                if match:
                    timestamps_found.append(match.group())
                    break

            # Skip noise lines (health checks, empty lines, comments)
            if self._is_noise_line(line):
                continue

            # Keep lines that are long enough to contain meaningful information
            if len(line.strip()) >= MIN_LINE_LENGTH:
                kept_lines.append(line)

        # Set timestamp range metadata
        if timestamps_found:
            metadata.estimated_start_time = timestamps_found[0]
            metadata.estimated_end_time = timestamps_found[-1]

        # Intelligent truncation: keep the first 30% and last 70% of lines
        # WHY: The beginning of logs shows pre-incident state, the end shows
        # the incident itself and recovery. Middle "steady-state" logs are
        # usually least relevant. This is better than simple head/tail truncation.
        if len(kept_lines) > self.max_lines:
            first_segment = int(self.max_lines * 0.3)
            last_segment = self.max_lines - first_segment
            kept_lines = (
                kept_lines[:first_segment]
                + [f"\n... [{len(kept_lines) - self.max_lines} lines omitted for brevity] ...\n"]
                + kept_lines[-last_segment:]
            )

        metadata.processed_lines = len(kept_lines)
        processed_content = '\n'.join(kept_lines)

        return processed_content, metadata

    def _is_noise_line(self, line: str) -> bool:
        """
        Determines if a log line should be filtered out as noise.

        Args:
            line: A single log line to evaluate.

        Returns:
            bool: True if the line should be removed, False if it should be kept.
        """
        for pattern in self._noise_patterns:
            if pattern.search(line):
                return True
        return False

    def build_combined_input(
        self,
        incident_text: str,
        log_content: str,
        file_name: str = ""
    ) -> str:
        """
        Combines manually entered incident text with uploaded log content
        into a single structured input string for the agents.

        WHY COMBINE INTO ONE STRING:
            LangGraph passes state as a single TypedDict. Rather than having
            agents handle two separate inputs with different logic, we combine
            them into a well-structured single input that any agent can parse.

        Args:
            incident_text: The incident description text entered by the user.
            log_content: The preprocessed content from the uploaded log file.
            file_name: Name of the uploaded file (for context).

        Returns:
            str: A formatted combined input containing both sources clearly labeled.
        """
        parts = []

        if incident_text and incident_text.strip():
            parts.append(
                "=== INCIDENT DESCRIPTION ===\n"
                f"{incident_text.strip()}\n"
                "=== END INCIDENT DESCRIPTION ==="
            )

        if log_content and log_content.strip():
            source_label = f"File: {file_name}" if file_name else "Uploaded Log"
            parts.append(
                f"=== LOG FILE CONTENT ({source_label}) ===\n"
                f"{log_content.strip()}\n"
                "=== END LOG FILE CONTENT ==="
            )

        if not parts:
            raise ValueError(
                "No incident data provided. "
                "Please enter an incident description or upload a log file."
            )

        return '\n\n'.join(parts)


@dataclass
class ProcessingResult:
    """
    Result object returned by LogProcessor processing methods.

    WHY A RESULT OBJECT (not just returning content):
        Using a result object instead of raising exceptions or returning tuples
        makes the error handling code in app.py much cleaner. The caller can
        check result.success before accessing result.content, rather than
        wrapping every call in a try/except block.

    Attributes:
        success: True if processing completed without errors.
        content: The processed log content (empty string if success=False).
        metadata: Log metadata extracted during processing.
        error: Human-readable error message if success=False.
    """
    success: bool
    content: str = ""
    metadata: LogMetadata = field(default_factory=LogMetadata)
    error: Optional[str] = None
