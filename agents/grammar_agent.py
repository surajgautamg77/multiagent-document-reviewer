"""
Agent 1 – Grammar & Spelling Reviewer
Checks for grammatical errors, punctuation issues, and spelling mistakes.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_client import get_llm
from utils.parser import extract_json
from state import DocumentReviewState


SYSTEM_PROMPT = """You are an expert grammar and spelling reviewer.
Analyse the provided document and identify:
- Grammatical errors (subject-verb agreement, tense consistency, etc.)
- Punctuation issues
- Spelling mistakes
- Run-on sentences or fragments

Return ONLY a JSON object (no markdown, no explanation):
{
  "score": <integer 0-100, where 100 = perfect grammar>,
  "issues": [<list of specific grammar/spelling issues found>],
  "suggestions": [<list of corrective suggestions>],
  "summary": "<two-sentence summary of grammar quality>"
}"""


def grammar_agent(state: DocumentReviewState) -> DocumentReviewState:
    """LangGraph node: grammar & spelling review."""
    print("🔍  Grammar Agent running...")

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
            "grammar_review": {
                "score":       int(parsed.get("score", 0)),
                "issues":      parsed.get("issues", []),
                "suggestions": parsed.get("suggestions", []),
                "summary":     parsed.get("summary", ""),
            },
            "current_agent": "grammar",
        }

    except Exception as exc:
        errors = list(state.get("errors") or [])
        errors.append(f"Grammar agent error: {exc}")
        return {**state, "errors": errors, "current_agent": "grammar"}
