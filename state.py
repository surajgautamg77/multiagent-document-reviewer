"""
Shared state schema for the multi-agent document review pipeline.
Every agent reads from and writes to this TypedDict via LangGraph's state graph.
"""

import operator
from typing import Annotated, TypedDict, Optional, Any
from langgraph.graph.message import add_messages

# Define a merge function for immutable strings in parallel branches
def merge_immutable_string(left: str, right: str) -> str:
    # For keys that are expected to be immutable across parallel branches,
    # we can simply return one of them, as they should always be the same.
    # If they are not the same, it indicates an unexpected modification.
    # For safety, we could add an assertion here: assert left == right
    return left

# Define a merge function for optional values (like ReviewSection or ints/strings)
def merge_optional_value(left: Optional[Any], right: Optional[Any]) -> Optional[Any]:
    # In a parallel setup, only one agent should update a specific key.
    # If one value is None, return the other (which should be the updated one).
    # If both are None, return None.
    # If both are not None, it implies an unexpected conflict (two agents updated the same key),
    # in which case we prioritize 'left' for simplicity, though this should ideally not happen.
    if left is None:
        return right
    if right is None:
        return left
    return left # Both non-None, return one (e.g., left)

# Define a merge function for error lists in parallel execution
def merge_error_lists(left: list[str], right: list[str]) -> list[str]:
    """
    Merge error lists from parallel agent executions.
    Safely combines errors from all agents without losing any messages.
    """
    return (left or []) + (right or [])

class ReviewSection(TypedDict):
    score: int          # 0–100
    issues: list[str]
    suggestions: list[str]
    summary: str


class DocumentReviewState(TypedDict):
    # ── Input ──────────────────────────────────────────────
    # Using Annotated with a custom merge function to handle potential
    # implicit "updates" to document_text from parallel branches.
    # This tells LangGraph to always pick the original value.
    document_text: Annotated[str, merge_immutable_string]
    document_title: Annotated[str, merge_immutable_string] # Applied to document_title as well

    # ── Agent outputs (populated progressively) ────────────
    # Applying the custom merge function to all review sections for parallel updates
    grammar_review:     Annotated[Optional[ReviewSection], merge_optional_value]
    clarity_review:     Annotated[Optional[ReviewSection], merge_optional_value]
    structure_review:   Annotated[Optional[ReviewSection], merge_optional_value]
    tone_review:        Annotated[Optional[ReviewSection], merge_optional_value]
    factual_review:     Annotated[Optional[ReviewSection], merge_optional_value]

    # ── Orchestrator / meta ────────────────────────────────
    # Applying the generic merge_optional_value for these fields
    overall_score:      Annotated[Optional[int], merge_optional_value]
    executive_summary:  Annotated[Optional[str], merge_optional_value]
    final_report:       Annotated[Optional[str], merge_optional_value]

    # ── Control flow ───────────────────────────────────────
    current_agent:      Annotated[Optional[str], merge_optional_value] # Apply merge strategy
    errors:             Annotated[list[str], merge_error_lists]        # Merge errors from parallel agents
    messages:           Annotated[list, add_messages]
