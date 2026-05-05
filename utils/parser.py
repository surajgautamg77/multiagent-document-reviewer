"""Safe JSON extractor for LLM responses that may include markdown fences."""

import json
import re
from typing import Any


def extract_json(text: str) -> dict[str, Any]:
    """
    Strip markdown code fences and parse JSON.
    Falls back to an empty-structure dict on failure.
    """
    # Remove ```json ... ``` or ``` ... ```
    cleaned = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to find the first {...} block
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

    return {"score": 0, "issues": [], "suggestions": [], "summary": "Parse error"}
