"""
Agent 2 – Clarity & Readability Reviewer
Evaluates how easy the document is to understand.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_client import get_llm
from utils.parser import extract_json
from state import DocumentReviewState


SYSTEM_PROMPT = """You are an expert in readability and clear communication.
Analyse the provided document and evaluate:
- Sentence complexity and length
- Use of jargon or technical terms without explanation
- Ambiguous or vague language
- Passive voice overuse
- Reading level appropriateness

Return ONLY a JSON object (no markdown, no explanation):
{
  "score": <integer 0-100, where 100 = crystal clear>,
  "issues": [<list of clarity issues>],
  "suggestions": [<actionable suggestions to improve clarity>],
  "summary": "<two-sentence summary of readability>"
}"""


def clarity_agent(state: DocumentReviewState) -> DocumentReviewState:
    """LangGraph node: clarity & readability review."""
    print("💡  Clarity Agent running...")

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
            "clarity_review": {
                "score":       int(parsed.get("score", 0)),
                "issues":      parsed.get("issues", []),
                "suggestions": parsed.get("suggestions", []),
                "summary":     parsed.get("summary", ""),
            },
            "current_agent": "clarity",
        }

    except Exception as exc:
        errors = list(state.get("errors") or [])
        errors.append(f"Clarity agent error: {exc}")
        return {**state, "errors": errors, "current_agent": "clarity"}
