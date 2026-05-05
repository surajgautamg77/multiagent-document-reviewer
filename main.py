#!/usr/bin/env python3
"""
Multi-Agent Document Review System
===================================
Entry point for the LangGraph document review pipeline.

Usage:
    python main.py                          # Review the built-in sample document
    python main.py --file path/to/doc.txt   # Review a custom text file
    python main.py --text "Your text here"  # Review inline text
"""

import sys
import os
import argparse
import textwrap

# Ensure local imports resolve correctly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.graph import review_graph
from state import DocumentReviewState


BANNER = """
╔══════════════════════════════════════════════════════════╗
║       Multi-Agent Document Review System                 ║
║       Powered by LangGraph + OpenAI                      ║
╚══════════════════════════════════════════════════════════╝
"""

SCORE_BAR_WIDTH = 30


def score_bar(score: int) -> str:
    filled = int(score / 100 * SCORE_BAR_WIDTH)
    bar = "█" * filled + "░" * (SCORE_BAR_WIDTH - filled)
    emoji = "🟢" if score >= 75 else "🟡" if score >= 50 else "🔴"
    return f"{emoji} [{bar}] {score}/100"


def print_section_review(name: str, review: dict | None) -> None:
    if not review:
        print(f"  {name}: ⚠️  Not completed")
        return

    print(f"\n  {'─'*52}")
    print(f"  {name.upper()} REVIEW")
    print(f"  Score: {score_bar(review['score'])}")
    print(f"  {review.get('summary', '')}")

    if review.get("issues"):
        print(f"\n  Issues found ({len(review['issues'])}):")
        for issue in review["issues"][:5]:
            wrapped = textwrap.fill(issue, width=70, initial_indent="    ⚠ ",
                                    subsequent_indent="      ")
            print(wrapped)

    if review.get("suggestions"):
        print(f"\n  Suggestions ({len(review['suggestions'])}):")
        for suggestion in review["suggestions"][:4]:
            wrapped = textwrap.fill(suggestion, width=70, initial_indent="    ✓ ",
                                    subsequent_indent="      ")
            print(wrapped)


def run_review(document_text: str, document_title: str = "Untitled Document") -> None:
    print(BANNER)
    print(f"  Document: {document_title}")
    print(f"  Length  : {len(document_text.split())} words\n")
    print("  Starting review pipeline...\n")

    initial_state: DocumentReviewState = {
        "document_text":    document_text,
        "document_title":   document_title,
        "grammar_review":   None,
        "clarity_review":   None,
        "structure_review": None,
        "tone_review":      None,
        "factual_review":   None,
        "overall_score":    None,
        "executive_summary": None,
        "final_report":     None,
        "current_agent":    None,
        "errors":           [],
        "messages":         [],
    }

    # Run the LangGraph pipeline
    final_state = review_graph.invoke(initial_state)

    # ── Print Results ──────────────────────────────────────
    print("\n" + "═" * 60)
    print("  REVIEW COMPLETE")
    print("═" * 60)

    overall = final_state.get("overall_score", 0)
    print(f"\n  OVERALL SCORE: {score_bar(overall)}")

    # Individual agent results
    print("\n  ── INDIVIDUAL AGENT SCORES ──")
    sections = [
        ("Grammar",   "grammar_review"),
        ("Clarity",   "clarity_review"),
        ("Structure", "structure_review"),
        ("Tone",      "tone_review"),
        ("Factual",   "factual_review"),
    ]
    for label, key in sections:
        review = final_state.get(key)
        if review:
            score = review["score"]
            print(f"    {label:<12} {score_bar(score)}")

    # Detailed per-agent breakdown
    print("\n\n  ── DETAILED REVIEWS ──")
    for label, key in sections:
        print_section_review(label, final_state.get(key))

    # Final report from synthesiser
    if final_state.get("final_report"):
        print("\n\n" + "═" * 60)
        print("  SYNTHESISER FINAL REPORT")
        print("═" * 60)
        for line in final_state["final_report"].split("\n"):
            print(f"  {line}")

    # Errors
    errors = final_state.get("errors") or []
    if errors:
        print("\n\n  ⚠️  PIPELINE ERRORS:")
        for e in errors:
            print(f"    • {e}")

    print("\n" + "═" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Document Reviewer")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--file", type=str, help="Path to a .txt file to review")
    group.add_argument("--text", type=str, help="Inline text to review")
    parser.add_argument("--title", type=str, default="", help="Document title")
    args = parser.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
        title = args.title or os.path.basename(args.file)

    elif args.text:
        text  = args.text
        title = args.title or "Inline Document"

    else:
        # Default: review the built-in sample document
        sample_path = os.path.join(
            os.path.dirname(__file__), "sample_docs", "sample_document.txt"
        )
        with open(sample_path, "r", encoding="utf-8") as f:
            text = f.read()
        title = "Remote Work Impact Report (Sample)"

    run_review(text, title)


if __name__ == "__main__":
    main()
