"""Centralised LLM client so every agent shares the same config."""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

def get_llm(temperature: float = 0.2, max_tokens: int = 800) -> ChatOpenAI:
    """
    Get a configured LLM instance optimized for speed.
    
    Args:
        temperature: Lower = faster, more deterministic
        max_tokens: Token limit reduces generation time significantly
    """
    api_key = os.getenv("OPENAI_API_KEY", "")
    model   = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    if not api_key or api_key.startswith("sk-your"):
        raise ValueError(
            "Set OPENAI_API_KEY in your .env file before running.\n"
            "Copy .env.example → .env and paste your real key."
        )

    return ChatOpenAI(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=30,  # Prevent hanging requests
        openai_api_key=api_key,
    )
