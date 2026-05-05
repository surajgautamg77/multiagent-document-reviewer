"""
LangGraph multi-agent document review pipeline.

Graph topology (user requested flow):

            ┌──────────────┐
            │ document_text│
            └──────┬───────┘
                   │
        ┌──────────┼──────────┐
        │          │          │
   Grammar     Clarity     Tone  (parallel group 1)
        │          │          │
        └──────────┴──────────┘
                   │
                   ▼
                   │
        ┌──────────┼──────────┐
        │          │          │
   Structure   Factual   (parallel group 2)
        │          │          │
        └──────────┴──────────┘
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
    """Construct and compile the LangGraph review pipeline with the new flow."""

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

    # ── Parallel Group 1: Grammar, Clarity, Tone ────────────────────
    # From 'start_review', transition to the first set of parallel agents
    graph.add_edge("start_review", "grammar_agent")
    graph.add_edge("start_review", "clarity_agent")
    graph.add_edge("start_review", "tone_agent")

    # Create a join node for the first parallel group
    # This node doesn't perform any action but waits for all incoming edges
    # before transitioning to the next stage.
    graph.add_node("join_group1", lambda state: {}) # Dummy node for merging

    # All agents from Parallel Group 1 transition to 'join_group1'
    graph.add_edge("grammar_agent", "join_group1")
    graph.add_edge("clarity_agent", "join_group1")
    graph.add_edge("tone_agent", "join_group1")

    # ── Parallel Group 2: Structure, Factual ────────────────────────
    # From 'join_group1', transition to the second set of parallel agents
    graph.add_edge("join_group1", "structure_agent")
    graph.add_edge("join_group1", "factual_agent")

    # All agents from Parallel Group 2 transition to the Synthesiser
    # The Synthesiser node acts as the join point for this group
    graph.add_edge("structure_agent", "synthesiser_agent")
    graph.add_edge("factual_agent", "synthesiser_agent")

    # ── Synthesiser Agent (Summary & Scoring) ───────────────────────
    # From Synthesiser to END
    graph.add_edge("synthesiser_agent", END)

    return graph.compile()


# Singleton
review_graph = build_review_graph()
