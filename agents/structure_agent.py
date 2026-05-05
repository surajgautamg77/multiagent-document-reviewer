"""
Agent 3 – Structure & Organisation Reviewer
Assesses logical flow, headings, and document organisation.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_client import get_llm
from utils.parser import extract_json
from state import DocumentReviewState


SYSTEM_PROMPT = """You are an expert document architect and editor.
Analyse the provided document's structure and organisation:
- Logical flow and coherence between sections
- Use of headings and subheadings
- Introduction, body, and conclusion completeness
- Paragraph transitions and cohesion
- Information hierarchy

Return ONLY a JSON object (no markdown, no explanation):
{
  "score": <integer 0-100, where 100 = perfectly structured>,
  "issues": [<list of structural issues>],
  "suggestions": [<actionable structural improvements>],
  "summary": "<two-sentence summary of document structure>"
}"""


def structure_agent(state: DocumentReviewState) -> DocumentReviewState:
    """LangGraph node: structure & organisation review."""
    print("🏗️   Structure Agent running...")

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
            "structure_review": {
                "score":       int(parsed.get("score", 0)),
                "issues":      parsed.get("issues", []),
                "suggestions": parsed.get("suggestions", []),
                "summary":     parsed.get("summary", ""),
            },
            "current_agent": "structure",
        }

    except Exception as exc:
        errors = list(state.get("errors") or [])
        errors.append(f"Structure agent error: {exc}")
        return {**state, "errors": errors, "current_agent": "structure"}
