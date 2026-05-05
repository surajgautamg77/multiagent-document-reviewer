# api.py
import sys
import os
import io
import pytesseract
from PIL import Image
from pdf2image import convert_from_path
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uuid
import tempfile
import traceback # Import traceback module
import hashlib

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

# ── Document Cache ────────────────────────────────────────
# Store extracted text and review results by document hash to avoid
# redundant OCR and API calls for identical documents
document_cache: Dict[str, Dict[str, Any]] = {}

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


def compute_document_hash(content: bytes) -> str:
    """Compute SHA256 hash of document content for caching."""
    return hashlib.sha256(content).hexdigest()

@app.post("/review_document", response_model=DocumentReviewResponse)
async def review_document(file: UploadFile = File(...), document_title: Optional[str] = None):
    """
    Submits a PDF document for review by the multi-agent system.
    The document will be converted to text using OCR (pytesseract) before review.
    Results are cached by document content hash to avoid redundant processing.
    """
    print(f"DEBUG: Received request for file: {file.filename}, content_type: {file.content_type}")
    if file.content_type != "application/pdf":
        print(f"DEBUG: Invalid file type received: {file.content_type}")
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    temp_file_path = None

    try:
        # Read the uploaded PDF content
        await file.seek(0)
        content = await file.read()
        doc_hash = compute_document_hash(content)
        print(f"DEBUG: Document hash: {doc_hash}")

        # ── Check cache first ──────────────────────────────────
        if doc_hash in document_cache:
            print(f"DEBUG: Cache HIT for document hash {doc_hash}. Returning cached result.")
            cached_result = document_cache[doc_hash]
            response_data = {
                "overall_score": cached_result["overall_score"],
                "executive_summary": cached_result["executive_summary"],
                "final_report": cached_result["final_report"],
                "grammar_review": cached_result["grammar_review"],
                "clarity_review": cached_result["clarity_review"],
                "structure_review": cached_result["structure_review"],
                "tone_review": cached_result["tone_review"],
                "factual_review": cached_result["factual_review"],
                "errors": cached_result["errors"],
            }
            return DocumentReviewResponse(**response_data)

        print(f"DEBUG: Cache MISS for document hash {doc_hash}. Processing document...")
        document_text = ""

        # Save the uploaded PDF to a temporary file for OCR processing
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            temp_file_path = tmp.name
        print(f"DEBUG: Saved temporary PDF to: {temp_file_path}")

        # Convert PDF to images
        print("DEBUG: Converting PDF to images...")
        images = convert_from_path(temp_file_path)
        print(f"DEBUG: Converted {len(images)} pages to images.")

        # Extract text from each image using Tesseract OCR (ONLY ONCE)
        print("DEBUG: Extracting text from images using Tesseract OCR...")
        for i, image in enumerate(images):
            text = pytesseract.image_to_string(image)
            document_text += text + "\n"
        print(f"DEBUG: Extracted text length: {len(document_text)} characters.")

        if not document_text.strip():
            print("DEBUG: No text extracted from PDF.")
            raise HTTPException(status_code=400, detail="Could not extract text from the PDF. Ensure it's not an image-only PDF without embedded text, or that Tesseract is properly configured.")

        # Determine document title
        if document_title is None:
            document_title = os.path.splitext(file.filename)[0] if file.filename else "Untitled Document"
        print(f"DEBUG: Document title set to: {document_title}")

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
        print(f"DEBUG: Initial state prepared. Keys: {initial_state.keys()}")
        print(f"DEBUG: Calling review_graph.invoke with initial state...")

        # Pass the SAME extracted document_text to all agents via state
        final_state = review_graph.invoke(initial_state)
        print("DEBUG: review_graph.invoke completed.")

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
        print("DEBUG: Response data prepared.")

        # ── Store in cache ────────────────────────────────────
        document_cache[doc_hash] = response_data
        print(f"DEBUG: Stored result in cache for hash {doc_hash}")

        return DocumentReviewResponse(**response_data)
    except HTTPException:
        print("DEBUG: Re-raising HTTPException.")
        raise # Re-raise FastAPI HTTPExceptions
    except Exception as e:
        print(f"ERROR: Review pipeline failed with an unexpected exception: {e}")
        traceback.print_exc() # Print full traceback to console
        raise HTTPException(status_code=500, detail=f"Review pipeline failed: {str(e)}")
    finally:
        # Clean up the temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            print(f"DEBUG: Cleaned up temporary file: {temp_file_path}")
