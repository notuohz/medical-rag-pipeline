"""
ingest.py

Loads PubMed abstracts from data/abstracts.json, chunks them using LangChain's
RecursiveCharacterTextSplitter, embeds each chunk with SentenceTransformers, and
stores everything in a persistent ChromaDB collection.

Usage:
    python src/ingest.py
"""

import json
import os
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ABSTRACTS_PATH = PROJECT_ROOT / "data" / "abstracts.json"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# ChromaDB collection name
COLLECTION_NAME = "medical_abstracts"

# Chunking configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Embedding model — runs fully locally, no API key needed
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def load_abstracts(path: Path) -> list[dict]:
    """
    Load abstracts from a JSON file.

    Args:
        path: Path to abstracts.json.

    Returns:
        List of abstract dicts with keys: pmid, title, abstract, authors, year.

    Raises:
        FileNotFoundError: If abstracts.json does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"abstracts.json not found at {path}.\n"
            "Run `python src/fetch_data.py` first to download PubMed abstracts."
        )
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[Load] Loaded {len(data)} abstracts from {path}")
    return data


def build_documents(abstracts: list[dict]) -> list[Document]:
    """
    Convert raw abstract dicts into LangChain Document objects.

    The page_content combines title and abstract so both are semantically
    searchable. Metadata is stored separately for citation display.

    Args:
        abstracts: List of abstract dicts.

    Returns:
        List of LangChain Document objects.
    """
    docs = []
    for item in abstracts:
        title = item.get("title", "").strip()
        abstract = item.get("abstract", "").strip()

        # Skip records that ended up with no usable text
        if not abstract:
            continue

        page_content = f"{title}\n\n{abstract}" if title else abstract

        # Serialize authors list to a comma-separated string for ChromaDB
        # (ChromaDB metadata values must be str, int, float, or bool)
        authors = item.get("authors", [])
        authors_str = ", ".join(authors) if authors else "Unknown"

        docs.append(Document(
            page_content=page_content,
            metadata={
                "pmid": str(item.get("pmid", "")),
                "title": title,
                "authors": authors_str,
                "year": str(item.get("year", "Unknown")),
            }
        ))

    print(f"[Build] Created {len(docs)} LangChain Documents.")
    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    """
    Split documents into smaller chunks using RecursiveCharacterTextSplitter.

    chunk_size=500 keeps chunks small enough for the embedding model's 256-token
    context window while retaining enough context for meaningful retrieval.
    chunk_overlap=50 ensures sentences aren't split at boundaries without context.

    Args:
        docs: List of full-length LangChain Documents.

    Returns:
        List of chunked LangChain Documents with inherited metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"[Chunk] Split into {len(chunks)} chunks "
          f"(avg {len(chunks) // max(len(docs), 1)} per document).")
    return chunks


def embed_and_store(chunks: list[Document], chroma_dir: Path) -> int:
    """
    Embed all chunks with SentenceTransformers and store them in ChromaDB.

    Generates a stable chunk ID from PMID + chunk index so re-running ingest
    is idempotent — existing chunks are updated rather than duplicated.

    Args:
        chunks: List of chunked LangChain Documents.
        chroma_dir: Directory for ChromaDB persistent storage.

    Returns:
        Total number of chunks stored.
    """
    chroma_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[Embed] Loading embedding model '{EMBEDDING_MODEL}'...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print(f"[ChromaDB] Connecting to persistent store at {chroma_dir}...")
    client = chromadb.PersistentClient(path=str(chroma_dir))

    # get_or_create so re-runs don't error out
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # cosine similarity for semantic search
    )

    # Build parallel lists for ChromaDB batch upsert
    ids: list[str] = []
    embeddings: list[list[float]] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    # Track per-PMID chunk index to generate stable unique IDs
    pmid_counters: dict[str, int] = {}

    print(f"[Embed] Embedding {len(chunks)} chunks...")
    texts = [chunk.page_content for chunk in chunks]

    # Encode all at once for speed; show progress bar
    vectors = model.encode(texts, batch_size=64, show_progress_bar=True)

    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        pmid = chunk.metadata.get("pmid", f"unknown_{i}")
        count = pmid_counters.get(pmid, 0)
        chunk_id = f"{pmid}_chunk_{count}"
        pmid_counters[pmid] = count + 1

        ids.append(chunk_id)
        embeddings.append(vector.tolist())
        documents.append(chunk.page_content)
        metadatas.append(chunk.metadata)

    # Upsert in batches of 500 to avoid memory pressure on large datasets
    UPSERT_BATCH = 500
    for start in tqdm(range(0, len(ids), UPSERT_BATCH), desc="[ChromaDB] Upserting"):
        end = start + UPSERT_BATCH
        collection.upsert(
            ids=ids[start:end],
            embeddings=embeddings[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    total = collection.count()
    print(f"\n[Done] ChromaDB collection '{COLLECTION_NAME}' now contains {total} chunks.")
    return total


def main() -> None:
    """Main entry point: load, build, chunk, embed, and store abstracts."""
    abstracts = load_abstracts(ABSTRACTS_PATH)
    docs = build_documents(abstracts)
    chunks = chunk_documents(docs)
    embed_and_store(chunks, CHROMA_DIR)


if __name__ == "__main__":
    main()
