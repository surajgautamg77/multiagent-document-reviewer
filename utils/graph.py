"""
LangGraph multi-agent document review pipeline.

Graph topology (optimized for maximum parallelism):

            ┌──────────────┐
            │ document_text│
            └──────┬───────┘
                   │
        ┌──────────┼──────────┬─────────┬──────────┐
        │          │          │         │          │
   Grammar     Clarity     Tone    Structure   Factual  (ALL in parallel)
        │          │          │         │          │
        └──────────┴──────────┴─────────┴──────────┘
                   │
                   ▼
            Synthesiser Agent (Summary & Scoring)
                   │
                   ▼
                  END
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langgraph.graph import StateGraph, END
from state import DocumentReviewState
from agents.grammar_agent   import grammar_agent
from agents.clarity_agent   import clarity_agent
from agents.structure_agent import structure_agent
from agents.tone_agent      import tone_agent
from agents.factual_agent   import factual_agent
from agents.synthesiser_agent import synthesiser_agent


def build_review_graph() -> StateGraph:
    """Construct and compile the LangGraph review pipeline with maximum parallelism."""

    graph = StateGraph(DocumentReviewState)

    # ── Register nodes ─────────────────────────────────────
    graph.add_node("grammar_agent",    grammar_agent)
    graph.add_node("clarity_agent",    clarity_agent)
    graph.add_node("tone_agent",       tone_agent)
    graph.add_node("structure_agent",  structure_agent)
    graph.add_node("factual_agent",    factual_agent)
    graph.add_node("synthesiser_agent", synthesiser_agent)

    # ── Define Entry Point ─────────────────────────────────
    graph.set_entry_point("start_review")

    # ── Add a dummy 'start_review' node for fan-out ─────────────────
    graph.add_node("start_review", lambda state: {})

    # ── Parallel Execution: All 5 agents run in parallel ──────────────
    # From 'start_review', all agents start simultaneously
    graph.add_edge("start_review", "grammar_agent")
    graph.add_edge("start_review", "clarity_agent")
    graph.add_edge("start_review", "tone_agent")
    graph.add_edge("start_review", "structure_agent")
    graph.add_edge("start_review", "factual_agent")

    # ── All agents transition to Synthesiser ────────────────────────
    # The Synthesiser waits for all 5 agents to complete before running
    graph.add_edge("grammar_agent", "synthesiser_agent")
    graph.add_edge("clarity_agent", "synthesiser_agent")
    graph.add_edge("tone_agent", "synthesiser_agent")
    graph.add_edge("structure_agent", "synthesiser_agent")
    graph.add_edge("factual_agent", "synthesiser_agent")

    # ── Synthesiser Agent (Summary & Scoring) ───────────────────────
    # From Synthesiser to END
    graph.add_edge("synthesiser_agent", END)

    return graph.compile()


# Singleton
review_graph = build_review_graph()
