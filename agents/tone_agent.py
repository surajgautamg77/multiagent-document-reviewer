"""
Agent 4 – Tone & Style Reviewer
Evaluates the document's tone, style consistency, and voice.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_client import get_llm
from utils.parser import extract_json
from state import DocumentReviewState


SYSTEM_PROMPT = """You are an expert in writing style, tone, and voice.
Analyse the provided document for:
- Tone consistency (formal, informal, academic, persuasive, etc.)
- Active vs passive voice balance
- Word choice appropriateness for the audience
- Emotional tone alignment with purpose
- Consistency in style throughout

Return ONLY a JSON object (no markdown, no explanation):
{
  "score": <integer 0-100, where 100 = perfect tone and style>,
  "issues": [<list of tone/style issues>],
  "suggestions": [<actionable tone/style improvements>],
  "summary": "<two-sentence summary of tone and style>"
}"""


def tone_agent(state: DocumentReviewState) -> DocumentReviewState:
    """LangGraph node: tone & style review."""
    print("🎭  Tone Agent running...")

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
            "tone_review": {
                "score":       int(parsed.get("score", 0)),
                "issues":      parsed.get("issues", []),
                "suggestions": parsed.get("suggestions", []),
                "summary":     parsed.get("summary", ""),
            },
            "current_agent": "tone",
        }

    except Exception as exc:
        errors = list(state.get("errors") or [])
        errors.append(f"Tone agent error: {exc}")
        return {**state, "errors": errors, "current_agent": "tone"}
