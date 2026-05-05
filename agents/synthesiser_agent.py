"""
Agent 6 – Synthesiser (Orchestrator)
Collects all agent results, computes overall score, and writes the final report.
Optimized for speed: deterministic report generation (no LLM call for report building).
"""

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_client import get_llm
from state import DocumentReviewState


EXEC_SUMMARY_PROMPT = """Summarise these document review findings in 2-3 concise sentences:
{review_summary}

Summary:"""


def build_deterministic_report(state: DocumentReviewState, overall: int) -> tuple[str, str]:
    """
    Build a structured report directly from agent outputs (no LLM call).
    This is much faster than using LLM for report generation.
    Returns: (executive_summary, final_report)
    """
    reviews = {
        "Grammar":   state.get("grammar_review"),
        "Clarity":   state.get("clarity_review"),
        "Structure": state.get("structure_review"),
        "Tone":      state.get("tone_review"),
        "Factual":   state.get("factual_review"),
    }

    # Collect all issues and suggestions
    all_issues = []
    all_suggestions = []
    score_dashboard = []

    for name, review in reviews.items():
        if review:
            score_dashboard.append(f"  • {name}: {review['score']}/100")
            if review.get("issues"):
                all_issues.extend([(name, issue) for issue in review["issues"][:2]])  # Top 2 per agent
            if review.get("suggestions"):
                all_suggestions.extend([(name, suggestion) for suggestion in review["suggestions"][:2]])

    # Sort and get top priority items
    top_issues = all_issues[:5]
    top_suggestions = all_suggestions[:5]

    # Build final report deterministically
    report_lines = [
        "═" * 70,
        "COMPREHENSIVE DOCUMENT REVIEW REPORT",
        "═" * 70,
        "",
        f"Document: {state.get('document_title', 'Untitled Document')}",
        f"Review Date: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "═" * 70,
        "EXECUTIVE SUMMARY",
        "═" * 70,
        f"Overall Document Score: {overall}/100",
        "Status: Review complete. Document quality assessed across 5 dimensions.",
        "",
        "═" * 70,
        "SCORE DASHBOARD",
        "═" * 70,
    ]
    report_lines.extend(score_dashboard)
    report_lines.extend([
        "",
        "═" * 70,
        "TOP PRIORITY ISSUES",
        "═" * 70,
    ])
    for agent_name, issue in top_issues:
        report_lines.append(f"  • [{agent_name}] {issue}")

    report_lines.extend([
        "",
        "═" * 70,
        "RECOMMENDED ACTIONS",
        "═" * 70,
    ])
    for agent_name, suggestion in top_suggestions:
        report_lines.append(f"  • [{agent_name}] {suggestion}")

    report_lines.extend([
        "",
        "═" * 70,
        "CONCLUSION",
        "═" * 70,
        f"This document scores {overall}/100 overall. Review the priority issues above",
        "and implement the recommended actions to improve document quality.",
        "═" * 70,
    ])

    final_report = "\n".join(report_lines)
    
    # Extract executive summary (first meaningful paragraph)
    exec_summary = f"Overall Score: {overall}/100. Document quality assessed across Grammar, Clarity, Structure, Tone, and Factual Accuracy."
    
    return exec_summary, final_report


def synthesiser_agent(state: DocumentReviewState) -> DocumentReviewState:
    """LangGraph node: synthesises all reviews into a final report."""
    print("📝  Synthesiser Agent running (optimized)...")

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

    try:
        # Generate report deterministically (FAST - no LLM call)
        exec_summary, final_report = build_deterministic_report(state, overall)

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
