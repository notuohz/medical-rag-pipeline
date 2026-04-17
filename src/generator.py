"""
generator.py

Takes a user query and retrieved context chunks, builds a grounded prompt,
and calls an LLM to generate a cited answer.

Priority:
  1. Groq  (free, fast, recommended — requires GROQ_API_KEY in .env)
  2. OpenAI gpt-3.5-turbo (requires OPENAI_API_KEY in .env)
  3. HuggingFace google/flan-t5-base (free, runs locally, weakest quality)

Usage (standalone test):
    python src/generator.py
"""

import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY: Optional[str] = os.getenv("GROQ_API_KEY")
OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
HF_MODEL_NAME = "google/flan-t5-base"
GROQ_MODEL_NAME = "llama-3.1-8b-instant"

_hf_pipeline = None


def _build_prompt(query: str, context_chunks: list[dict]) -> str:
    """
    Build a context-grounded prompt that instructs the LLM to answer only
    from the provided sources and to cite them by number.

    Args:
        query: The user's natural language question.
        context_chunks: Retrieved chunks from retriever.retrieve().

    Returns:
        Formatted prompt string.
    """
    sources_block = ""
    for i, chunk in enumerate(context_chunks, 1):
        sources_block += (
            f"[{i}] Title: {chunk['source_title']} "
            f"(PMID: {chunk['pmid']}, {chunk['year']})\n"
            f"{chunk['text']}\n\n"
        )

    prompt = (
        "You are a medical research assistant. Answer the question below using ONLY "
        "the provided source excerpts. Do not use any outside knowledge.\n\n"
        f"There are exactly {len(context_chunks)} sources numbered [1] to [{len(context_chunks)}]. "
        "For each claim in your answer, cite only these source numbers in square brackets. "
        "Do not reference any source number higher than the total number of sources provided. "
        "If the sources do not contain enough information to answer the question, say: "
        "'The provided sources do not contain sufficient information to answer this question.'\n\n"
        f"Sources:\n{sources_block}"
        f"Question: {query}\n\n"
        "Answer:"
    )
    return prompt


def _generate_groq(prompt: str) -> str:
    """
    Generate an answer using Groq's free API (LLaMA 3.1 8B).

    Groq is the recommended free backend — it runs full-sized open-source
    models on custom hardware and is significantly faster than local inference.

    Args:
        prompt: Fully formatted prompt string.

    Returns:
        Generated answer string.

    Raises:
        RuntimeError: On API errors (auth, rate limit, network).
    """
    try:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
        response = client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise medical research assistant. "
                        "Answer only from the provided context. Cite sources by number."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        raise RuntimeError(f"Groq API error: {e}") from e


def _generate_openai(prompt: str) -> str:
    """
    Generate an answer using OpenAI gpt-3.5-turbo.

    Args:
        prompt: Fully formatted prompt string.

    Returns:
        Generated answer string.

    Raises:
        RuntimeError: On API errors (auth, rate limit, network).
    """
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise medical research assistant. "
                        "Answer only from the provided context. Cite sources by number."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        raise RuntimeError(f"OpenAI API error: {e}") from e


def _generate_huggingface(prompt: str) -> str:
    """
    Generate an answer using HuggingFace flan-t5-base as a last-resort fallback.

    Note: flan-t5-base is very small and produces poor answers for complex
    medical questions. Use Groq or OpenAI for production-quality output.

    Args:
        prompt: Fully formatted prompt string.

    Returns:
        Generated answer string.
    """
    global _hf_pipeline
    if _hf_pipeline is None:
        print(f"[Generator] Loading HuggingFace model '{HF_MODEL_NAME}' (first run may take a minute)...")
        from transformers import pipeline
        _hf_pipeline = pipeline(
            "text2text-generation",
            model=HF_MODEL_NAME,
            max_new_tokens=256,
            device=-1,
        )

    truncated_prompt = prompt[:1800]
    result = _hf_pipeline(truncated_prompt)
    return result[0]["generated_text"].strip()


def _fix_citations(answer: str, num_chunks: int) -> str:
    import re
    print(f"[Debug] _fix_citations called with num_chunks={num_chunks}")  # add this
    valid = set(str(i) for i in range(1, num_chunks + 1))

    def replace(match):
        raw = match.group(1)
        nums = [n.strip() for n in re.split(r'[,\s]+', raw) if n.strip()]
        good = [n for n in nums if n in valid]
        return f"[{', '.join(good)}]" if good else ""

    return re.sub(r'\[([0-9,\s]+)\]', replace, answer)

def generate_answer(query: str, context_chunks: list[dict]) -> str:
    """
    Build a grounded prompt and generate an answer via Groq, OpenAI, or HuggingFace.

    Backend selection priority:
      1. Groq  — if GROQ_API_KEY is set (free, recommended)
      2. OpenAI — if OPENAI_API_KEY is set (paid, highest quality)
      3. flan-t5-base — local fallback (free, weakest quality)

    Args:
        query: The user's natural language question.
        context_chunks: List of retrieved chunk dicts from retriever.retrieve().
                        Each dict must have: text, source_title, pmid, year.

    Returns:
        Generated answer string with inline source citations.

    Raises:
        ValueError: If context_chunks is empty.
    """
    if not context_chunks:
        raise ValueError(
            "context_chunks is empty. Ensure retriever.retrieve() returned results."
        )

    prompt = _build_prompt(query, context_chunks)

    if GROQ_API_KEY:
        print(f"[Generator] Using Groq ({GROQ_MODEL_NAME})...")
        answer = _generate_groq(prompt)
        return _fix_citations(answer, len(context_chunks))
    elif OPENAI_API_KEY:
        print("[Generator] Using OpenAI gpt-3.5-turbo...")
        answer = _generate_openai(prompt)
        return _fix_citations(answer, len(context_chunks))
    else:
        print(f"[Generator] No API key found — using HuggingFace {HF_MODEL_NAME}...")
        answer = _generate_huggingface(prompt)
        return _fix_citations(answer, len(context_chunks))


def main() -> None:
    """Standalone test with a hardcoded query and mock context chunks."""
    test_query = "What imaging techniques are used to detect pleural effusion?"
    mock_chunks = [
        {
            "text": (
                "Chest radiography remains the primary imaging modality for detecting "
                "pleural effusion. Ultrasound-guided thoracentesis has improved diagnostic "
                "accuracy in ambiguous cases."
            ),
            "source_title": "Imaging of Pleural Disease",
            "pmid": "12345678",
            "year": "2020",
            "score": 0.91,
        },
        {
            "text": (
                "CT scanning provides superior characterization of pleural fluid and "
                "associated parenchymal abnormalities compared to plain radiography."
            ),
            "source_title": "CT vs X-ray in Thoracic Diagnosis",
            "pmid": "87654321",
            "year": "2019",
            "score": 0.87,
        },
    ]

    print(f"[Test] Query: {test_query}\n")
    answer = generate_answer(test_query, mock_chunks)
    print(f"Answer:\n{answer}")


if __name__ == "__main__":
    main()