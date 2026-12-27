import json
import re
from typing import Any

from fastapi import HTTPException, status

try:
    import jsonschema
except ImportError:  # pragma: no cover - fallback only if jsonschema not installed locally
    jsonschema = None

# Ordered so 12-digit Aadhaar is redacted before 10-digit Indian phone numbers.
_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"), "[AADHAAR_REDACTED]"),
    (re.compile(r"(?:\+91[-\s]?)?[6-9]\d{9}"), "[PHONE_REDACTED]"),
    (re.compile(r"[\w\.-]+@[\w\.-]+\.\w+"), "[EMAIL_REDACTED]"),
    (re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"), "[PAN_REDACTED]"),
]


def redact_pii_text(text: str) -> str:
    for pattern, replacement in _PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of messages with PII redacted in string/list content."""
    redacted: list[dict[str, Any]] = []
    for msg in messages:
        new_msg = dict(msg)
        content = new_msg.get("content")
        if isinstance(content, str):
            new_msg["content"] = redact_pii_text(content)
        elif isinstance(content, list):
            new_parts = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    new_parts.append({**part, "text": redact_pii_text(part["text"])})
                else:
                    new_parts.append(part)
            new_msg["content"] = new_parts
        redacted.append(new_msg)
    return redacted


def check_blocked_topics(messages: list[dict[str, Any]], blocked_topics: list[str] | None) -> None:
    if not blocked_topics:
        return
    normalized_topics = [t.strip().lower() for t in blocked_topics if t and t.strip()]
    if not normalized_topics:
        return

    chunks: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            chunks.append(content.lower())
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    chunks.append(part["text"].lower())

    combined = "\n".join(chunks)
    for topic in normalized_topics:
        if re.search(rf"\b{re.escape(topic)}\b", combined) or topic in combined:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": {
                        "message": f"Request blocked by team content policy (topic: '{topic}')",
                        "type": "content_policy_violation",
                        "code": "blocked_topic",
                    }
                },
            )


def _extract_json_schema(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
    if not response_format:
        return None
    if response_format.get("type") == "json_schema":
        js = response_format.get("json_schema") or {}
        return js.get("schema")
    return None


def validate_response_format(
    completion: dict[str, Any],
    response_format: dict[str, Any] | None,
) -> tuple[bool, str | None]:
    """Validate completion content against response_format (json_object or json_schema)."""
    if not response_format:
        return True, None
    fmt_type = response_format.get("type")
    if fmt_type not in ("json_object", "json_schema"):
        return True, None

    choices = completion.get("choices") or []
    if not choices:
        return False, "Missing choices in completion"
    content = (choices[0].get("message") or {}).get("content")
    if not isinstance(content, str):
        return False, "Completion message content is not a string"

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON output: {exc}"

    schema = _extract_json_schema(response_format)
    if schema is not None and jsonschema is not None:
        try:
            jsonschema.validate(instance=parsed, schema=schema)
        except jsonschema.ValidationError as exc:
            return False, f"JSON schema validation failed: {exc.message}"

    return True, None


def build_repair_payload(
    original_payload: dict[str, Any],
    bad_content: str,
    validation_error: str,
) -> dict[str, Any]:
    """Build a 1x auto-repair request payload for malformed structured output."""
    schema = _extract_json_schema(original_payload.get("response_format"))
    schema_hint = f"\nExpected JSON Schema:\n{json.dumps(schema)}" if schema else ""
    repair_messages = list(original_payload.get("messages") or []) + [
        {"role": "assistant", "content": bad_content},
        {
            "role": "user",
            "content": (
                f"Your previous response failed JSON validation ({validation_error}). "
                f"Return ONLY valid JSON matching the required format.{schema_hint}"
            ),
        },
    ]
    return {
        **original_payload,
        "messages": repair_messages,
        "temperature": 0.0,
    }
