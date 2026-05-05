"""
LangGraph multi-agent document review pipeline.

Graph topology (parallel fan-out → synthesiser):

                  ┌──────────────┐
                  │   START      │
                  └──────┬───────┘
                         │
            ┌────────────┼────────────┐
            ▼            ▼            ▼
      grammar_agent  clarity_agent  structure_agent
            │            │            │
            └────────────┼────────────┘
                         │
            ┌────────────┼────────────┐
            ▼                         ▼
       tone_agent               factual_agent
            │                         │
            └────────────┬────────────┘
                         ▼
                  synthesiser_agent
                         │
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
    """Construct and compile the LangGraph review pipeline."""

    graph = StateGraph(DocumentReviewState)

    # ── Register nodes ─────────────────────────────────────
    graph.add_node("grammar_agent",    grammar_agent)
    graph.add_node("clarity_agent",    clarity_agent)
    graph.add_node("structure_agent",  structure_agent)
    graph.add_node("tone_agent",       tone_agent)
    graph.add_node("factual_agent",    factual_agent)
    graph.add_node("synthesiser_agent", synthesiser_agent)

    # ── Entry point: fan out to first three agents in parallel ──
    graph.set_entry_point("grammar_agent")

    # Sequential chain (LangGraph runs them; use Send API for true parallelism)
    # For simplicity and reliability we chain sequentially:
    graph.add_edge("grammar_agent",    "clarity_agent")
    graph.add_edge("clarity_agent",    "structure_agent")
    graph.add_edge("structure_agent",  "tone_agent")
    graph.add_edge("tone_agent",       "factual_agent")
    graph.add_edge("factual_agent",    "synthesiser_agent")
    graph.add_edge("synthesiser_agent", END)

    return graph.compile()


# Singleton
review_graph = build_review_graph()
