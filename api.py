# api.py
import sys
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

# Adjust the path to import from sibling directories
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'utils')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from graph import review_graph
from state import DocumentReviewState, ReviewSection

app = FastAPI(
    title="Multi-Agent Document Review API",
    description="API for reviewing documents using a multi-agent LangGraph pipeline.",
    version="1.0.0",
)

class DocumentReviewRequest(BaseModel):
    document_text: str
    document_title: Optional[str] = "Untitled Document"

class DocumentReviewResponse(BaseModel):
    overall_score: Optional[int]
    executive_summary: Optional[str]
    final_report: Optional[str]
    grammar_review: Optional[ReviewSection]
    clarity_review: Optional[ReviewSection]
    structure_review: Optional[ReviewSection]
    tone_review: Optional[ReviewSection]
    factual_review: Optional[ReviewSection]
    errors: List[str]

@app.post("/review_document", response_model=DocumentReviewResponse)
async def review_document(request: DocumentReviewRequest):
    """
    Submits a document for review by the multi-agent system.
    """
    initial_state: DocumentReviewState = {
        "document_text":    request.document_text,
        "document_title":   request.document_title,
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

    try:
        final_state = review_graph.invoke(initial_state)

        response_data = {
            "overall_score": final_state.get("overall_score"),
            "executive_summary": final_state.get("executive_summary"),
            "final_report": final_state.get("final_report"),
            "grammar_review": final_state.get("grammar_review"),
            "clarity_review": final_state.get("clarity_review"),
            "structure_review": final_state.get("structure_review"),
            "tone_review": final_state.get("tone_review"),
            "factual_review": final_state.get("factual_review"),
            "errors": final_state.get("errors", []),
        }
        return DocumentReviewResponse(**response_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Review pipeline failed: {str(e)}")
