"""
pipeline.py

Ties the retriever and generator together into a single run_rag() function.
This is the core of the RAG system — all callers (main.py, evaluate.py, app.py)
go through this module.

Usage (standalone test):
    python src/pipeline.py "What causes pneumothorax?"
"""

import sys
from pathlib import Path

# Ensure src/ is on the path when run directly
sys.path.insert(0, str(Path(__file__).resolve().parent))

from retriever import retrieve
from generator import generate_answer


def run_rag(query: str, top_k: int = 5) -> dict:
    """
    Execute the full RAG pipeline for a given query.

    Steps:
      1. Retrieve top-k semantically similar chunks from ChromaDB.
      2. Pass query + chunks to the LLM to generate a grounded answer.
      3. Return the answer and deduplicated source list for display.

    Args:
        query: Natural language question from the user.
        top_k: Number of chunks to retrieve (default 5).

    Returns:
        Dict with keys:
            - answer (str): LLM-generated answer with inline citations.
            - sources (list[dict]): Deduplicated sources, each with:
                  title (str), pmid (str), year (str), score (float).

    Raises:
        ValueError: If query is empty.
        RuntimeError: If retrieval or generation fails.
    """
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    # Step 1: Retrieve relevant chunks
    print(f"\n[Pipeline] Retrieving top-{top_k} chunks for query: '{query}'")
    chunks = retrieve(query, top_k=top_k)
    print(f"[Pipeline] Retrieved {len(chunks)} chunks.")

    # Step 2: Generate grounded answer
    answer = generate_answer(query, chunks)

    # Step 3: Deduplicate sources by PMID for the citation list
    # Multiple chunks may come from the same abstract; show each source once.
    seen_pmids: set[str] = set()
    sources: list[dict] = []
    for i, chunk in enumerate(chunks, 1):
        pmid = chunk["pmid"]
        if pmid not in seen_pmids:
            seen_pmids.add(pmid)
            sources.append({
                "title": chunk["source_title"],
                "pmid": pmid,
                "year": chunk["year"],
                "score": chunk["score"],
                "chunk_indices": [i],
            })
        else:
            for src in sources:
                if src["pmid"] == pmid:
                    src["chunk_indices"].append(i)
                    break
    return {"answer": answer, "sources": sources}            

def main() -> None:
    """Standalone test: run a query from the command line and pretty-print results."""
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "How is lung cancer detected on chest X-ray?"

    try:
        result = run_rag(query)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"[Error] {e}")
        sys.exit(1)

    print(f"\nAnswer:\n{result['answer']}\n")
    print("Sources:")
    for i, src in enumerate(result["sources"], 1):
        print(f'  [{i}] "{src["title"]}" (PMID: {src["pmid"]}, {src["year"]}) — score: {src["score"]}')


if __name__ == "__main__":
    main()
