# Multi-Agent Document Review System
### Powered by LangGraph + OpenAI

A production-ready multi-agent orchestration system that routes a document through **6 specialised AI agents** in a LangGraph pipeline, then synthesises a comprehensive review report.

---

## Architecture

```
START
  │
  ├─► Grammar Agent      – spelling, punctuation, grammatical errors
  ├─► Clarity Agent      – readability, jargon, sentence complexity
  ├─► Structure Agent    – logical flow, headings, transitions
  ├─► Tone Agent         – style consistency, voice, word choice
  ├─► Factual Agent      – internal consistency, logic, evidence
  │
  └─► Synthesiser Agent  – aggregates all reviews → final report
        │
       END
```

Each agent is an independent LangGraph **node** with its own system prompt and scoring rubric. The **Synthesiser** acts as an orchestrator, computing an overall weighted score and producing a prioritised action plan.

---

## Project Structure

```
doc_review_agent/
├── main.py                    # CLI entry point
├── graph.py                   # LangGraph pipeline definition
├── state.py                   # Shared TypedDict state schema
├── requirements.txt
├── .env.example               # Copy to .env and add your key
│
├── agents/
│   ├── grammar_agent.py       # Agent 1: Grammar & Spelling
│   ├── clarity_agent.py       # Agent 2: Clarity & Readability
│   ├── structure_agent.py     # Agent 3: Structure & Organisation
│   ├── tone_agent.py          # Agent 4: Tone & Style
│   ├── factual_agent.py       # Agent 5: Factual Consistency
│   └── synthesiser_agent.py   # Agent 6: Orchestrator / Report Writer
│
├── utils/
│   ├── llm_client.py          # Shared ChatOpenAI client
│   └── parser.py              # Safe JSON extractor
│
└── sample_docs/
    └── sample_document.txt    # Built-in test document
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure your API key
```bash
cp .env.example .env
# Edit .env and replace sk-your-openai-api-key-here with your real key
```

### 3. Run the review
```bash
# Review the built-in sample document
python main.py

# Review your own file
python main.py --file path/to/your/document.txt --title "My Report"

# Review inline text
python main.py --text "Your document content here" --title "Quick Check"
```

---

## How It Works

### State Management
All agents share a `DocumentReviewState` TypedDict. Each agent reads `document_text` and writes its own `*_review` key without overwriting other agents' outputs.

### Agent Contract
Every specialist agent returns a `ReviewSection`:
```python
{
    "score":       int,        # 0–100
    "issues":      list[str],  # Problems found
    "suggestions": list[str],  # How to fix them
    "summary":     str         # Two-sentence overview
}
```

### Scoring
- Each agent scores 0–100 for its dimension
- Overall score = arithmetic mean of all five agent scores
- Colour coding: 🟢 75+ | 🟡 50–74 | 🔴 0–49

### LangGraph Pipeline
The graph is a `StateGraph[DocumentReviewState]` with a sequential chain:
```
grammar → clarity → structure → tone → factual → synthesiser → END
```

---

## Extending the System

### Add a new agent
1. Create `agents/my_agent.py` following the same pattern
2. Add a new key to `DocumentReviewState` in `state.py`
3. Register the node and edge in `graph.py`

### Switch to parallel execution
Replace `add_edge` calls with LangGraph's `Send` API for true fan-out parallelism.

### Add human-in-the-loop
Use LangGraph's `interrupt_before` to pause before the synthesiser and let a human edit individual reviews.

---

## Requirements
- Python 3.10+
- OpenAI API key (gpt-4o-mini recommended for cost efficiency)
