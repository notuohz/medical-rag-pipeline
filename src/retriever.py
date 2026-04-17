"""
retriever.py

Handles semantic similarity search against the ChromaDB collection.
Embeds a user query with the same SentenceTransformer model used during
ingestion, then returns the top-k most relevant chunks with metadata.

Usage (standalone test):
    python src/retriever.py "What are the symptoms of pleural effusion?"
"""

import sys
from pathlib import Path
from typing import Optional

import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

COLLECTION_NAME = "medical_abstracts"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Module-level singletons — loaded once and reused across calls
_model: Optional[SentenceTransformer] = None
_collection: Optional[chromadb.Collection] = None


def _get_model() -> SentenceTransformer:
    """Load and cache the SentenceTransformer model."""
    global _model
    if _model is None:
        print(f"[Retriever] Loading embedding model '{EMBEDDING_MODEL}'...")
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def _get_collection() -> chromadb.Collection:
    """
    Connect to and cache the ChromaDB collection.

    Raises:
        FileNotFoundError: If the chroma_db directory does not exist.
        ValueError: If the collection has not been created yet.
    """
    global _collection
    if _collection is None:
        if not CHROMA_DIR.exists():
            raise FileNotFoundError(
                f"ChromaDB store not found at {CHROMA_DIR}.\n"
                "Run `python src/ingest.py` first to build the vector index."
            )
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        existing = [c.name for c in client.list_collections()]
        if COLLECTION_NAME not in existing:
            raise ValueError(
                f"Collection '{COLLECTION_NAME}' not found in ChromaDB.\n"
                "Run `python src/ingest.py` to create it."
            )
        _collection = client.get_collection(COLLECTION_NAME)
        print(f"[Retriever] Connected to collection '{COLLECTION_NAME}' "
              f"({_collection.count()} chunks).")
    return _collection


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    """
    Embed a query and retrieve the top-k most similar chunks from ChromaDB.

    Each result includes the chunk text, source metadata, and a similarity
    score (0–1, higher = more similar with cosine distance).

    Args:
        query: Natural language question from the user.
        top_k: Number of results to return.

    Returns:
        List of dicts with keys:
            - text (str): The chunk content.
            - source_title (str): Title of the source abstract.
            - pmid (str): PubMed ID.
            - year (str): Publication year.
            - score (float): Cosine similarity score (1 - cosine_distance).

    Raises:
        ValueError: If the query string is empty.
        RuntimeError: If ChromaDB returns no results.
    """
    if not query.strip():
        raise ValueError("Query string cannot be empty.")

    model = _get_model()
    collection = _get_collection()

    # Embed the query using the same model as ingestion
    query_vector = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    if not results["documents"] or not results["documents"][0]:
        raise RuntimeError(
            "ChromaDB returned no results. "
            "The collection may be empty — re-run ingest.py."
        )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    # ChromaDB returns cosine *distance* (0 = identical, 2 = opposite).
    # Convert to similarity score in [0, 1]: similarity = 1 - distance/2
    distances = results["distances"][0]

    retrieved = []
    for doc, meta, dist in zip(docs, metas, distances):
        retrieved.append({
            "text": doc,
            "source_title": meta.get("title", "Unknown"),
            "pmid": meta.get("pmid", "Unknown"),
            "year": meta.get("year", "Unknown"),
            "score": round(1 - dist / 2, 4),
        })

    return retrieved


def main() -> None:
    """Standalone test: run a query from the command line and print results."""
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "chest X-ray diagnosis"
    print(f"\n[Test] Query: '{query}'\n")

    try:
        results = retrieve(query, top_k=5)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"[Error] {e}")
        sys.exit(1)

    for i, r in enumerate(results, 1):
        print(f"--- Result {i} (score: {r['score']}) ---")
        print(f"Title : {r['source_title']}")
        print(f"PMID  : {r['pmid']}  |  Year: {r['year']}")
        print(f"Text  : {r['text'][:300]}...")
        print()


if __name__ == "__main__":
    main()
