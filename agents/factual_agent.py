"""
Agent 5 – Factual Consistency & Logic Reviewer
Checks for internal logical consistency and factual coherence.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_client import get_llm
from utils.parser import extract_json
from state import DocumentReviewState


SYSTEM_PROMPT = """You are a critical thinking expert and fact-checker.
Analyse the provided document for:
- Internal logical consistency (claims that contradict each other)
- Unsupported assertions or missing evidence
- Logical fallacies or reasoning gaps
- Data or statistics presented without sources
- Claims that appear factually dubious or internally inconsistent

Note: You are checking INTERNAL consistency, not external fact verification.

Return ONLY a JSON object (no markdown, no explanation):
{
  "score": <integer 0-100, where 100 = fully coherent and well-supported>,
  "issues": [<list of consistency/logic issues>],
  "suggestions": [<actionable improvements for evidence and logic>],
  "summary": "<two-sentence summary of factual consistency>"
}"""


def factual_agent(state: DocumentReviewState) -> DocumentReviewState:
    """LangGraph node: factual consistency & logic review."""
    print("🔬  Factual Agent running...")

    try:
        llm = get_llm(temperature=0.1, max_tokens=500)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Document to review:\n\n{state['document_text']}"),
        ]
        response = llm.invoke(messages)
        parsed = extract_json(response.content)

        return {
            **state,
            "factual_review": {
                "score":       int(parsed.get("score", 0)),
                "issues":      parsed.get("issues", []),
                "suggestions": parsed.get("suggestions", []),
                "summary":     parsed.get("summary", ""),
            },
            "current_agent": "factual",
        }

    except Exception as exc:
        errors = list(state.get("errors") or [])
        errors.append(f"Factual agent error: {exc}")
        return {**state, "errors": errors, "current_agent": "factual"}
