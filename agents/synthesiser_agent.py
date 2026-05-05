"""
Agent 6 – Synthesiser (Orchestrator)
Collects all agent results, computes overall score, and writes the final report.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_client import get_llm
from state import DocumentReviewState


SYSTEM_PROMPT = """You are a senior editorial director synthesising a full document review.
You have received specialised reviews from five expert agents.
Write a concise, actionable executive summary and a comprehensive final report.

The final report must include:
1. Executive Summary (3–4 sentences)
2. Score Dashboard (just list each dimension and its score)
3. Top 5 Priority Issues (across all dimensions)
4. Top 5 Recommended Actions
5. Conclusion

Be direct, specific, and constructive. Do NOT repeat all individual issues verbatim.
Format the report in plain text with clear section headers using === markers."""


def synthesiser_agent(state: DocumentReviewState) -> DocumentReviewState:
    """LangGraph node: synthesises all reviews into a final report."""
    print("📝  Synthesiser Agent running...")

    # Gather scores
    reviews = {
        "Grammar":   state.get("grammar_review"),
        "Clarity":   state.get("clarity_review"),
        "Structure": state.get("structure_review"),
        "Tone":      state.get("tone_review"),
        "Factual":   state.get("factual_review"),
    }

    scores = [r["score"] for r in reviews.values() if r and "score" in r]
    overall = round(sum(scores) / len(scores)) if scores else 0

    # Build context for the LLM
    review_context = f"Document Title: {state.get('document_title', 'Untitled')}\n\n"
    for name, review in reviews.items():
        if review:
            review_context += f"--- {name} Review (Score: {review['score']}/100) ---\n"
            review_context += f"Summary: {review['summary']}\n"
            if review["issues"]:
                review_context += "Issues:\n" + "\n".join(f"  • {i}" for i in review["issues"]) + "\n"
            if review["suggestions"]:
                review_context += "Suggestions:\n" + "\n".join(f"  • {s}" for s in review["suggestions"]) + "\n"
            review_context += "\n"

    review_context += f"Overall Score (average): {overall}/100\n"

    try:
        llm = get_llm(temperature=0.3)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=review_context),
        ]
        response = llm.invoke(messages)
        final_report = response.content

        # Extract executive summary (first paragraph)
        lines = [l for l in final_report.split("\n") if l.strip()]
        exec_summary = next(
            (l for l in lines if not l.startswith("=") and len(l) > 40), ""
        )

        return {
            **state,
            "overall_score":     overall,
            "executive_summary": exec_summary,
            "final_report":      final_report,
            "current_agent":     "synthesiser",
        }

    except Exception as exc:
        errors = list(state.get("errors") or [])
        errors.append(f"Synthesiser agent error: {exc}")
        return {
            **state,
            "overall_score": overall,
            "errors": errors,
            "current_agent": "synthesiser",
        }
