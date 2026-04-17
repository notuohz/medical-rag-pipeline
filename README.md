# Medical RAG Pipeline

A retrieval-augmented generation system for querying medical research abstracts using natural language.

---

## Overview

Retrieval-Augmented Generation (RAG) is a technique that grounds LLM responses in a retrieved set of relevant documents, reducing hallucination and enabling answers that cite real sources. Instead of relying solely on a model's parametric knowledge, RAG first retrieves semantically similar passages from a vector database, then passes them as context to the LLM for answer generation.

This project implements a complete RAG pipeline over 200+ PubMed abstracts on **thoracic disease and chest X-ray diagnosis**. Users can ask natural language questions and receive grounded answers with citations linking back to the original research abstracts.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────┐
│  SentenceTransformer    │  Embed query → 384-dim vector
│  all-MiniLM-L6-v2       │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  ChromaDB               │  Cosine similarity search
│  (local vector store)   │  Returns top-k chunks + metadata
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Prompt Builder         │  Formats query + chunks as
│                         │  numbered sources with citation instructions
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  LLM                    │  OpenAI gpt-3.5-turbo (primary)
│                         │  HuggingFace flan-t5-base (fallback)
└────────────┬────────────┘
             │
             ▼
   Answer + Source Citations
```

**Step-by-step:**

1. **Embedding** — The query is encoded into a dense vector using the same model used at ingestion time, ensuring comparable vector space representations.
2. **Retrieval** — ChromaDB performs approximate nearest-neighbor search (HNSW) using cosine similarity, returning the top-k most relevant abstract chunks.
3. **Prompt construction** — Retrieved chunks are formatted as numbered sources with a system instruction to answer only from context and cite by number.
4. **Generation** — The LLM produces a grounded answer. With OpenAI, `temperature=0` ensures deterministic output.
5. **Output** — The answer and deduplicated source list (title, PMID, year) are returned to the user.

---

## Tech Stack

| Library | Version | Purpose |
|---|---|---|
| `langchain` | 0.2.16 | Document abstraction and text splitting |
| `langchain-community` | 0.2.16 | LangChain community integrations |
| `sentence-transformers` | 3.0.1 | Local embedding model (all-MiniLM-L6-v2) |
| `chromadb` | 0.5.5 | Local persistent vector store |
| `openai` | 1.40.0 | GPT-3.5-turbo for answer generation |
| `transformers` | 4.44.2 | HuggingFace flan-t5-base fallback LLM |
| `torch` | 2.4.0 | Backend for HuggingFace transformers |
| `biopython` | 1.84 | Entrez API for PubMed data fetching |
| `python-dotenv` | 1.0.1 | Load API keys from .env file |
| `gradio` | 4.42.0 | Optional browser-based web UI |
| `tqdm` | 4.66.5 | Progress bars during ingestion |
| `numpy` | 1.26.4 | Numerical operations |
| `requests` | 2.32.3 | HTTP utilities |

---

## Setup & Installation

**1. Clone the repository**
```bash
git clone https://github.com/your-username/medical-rag.git
cd medical-rag
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Configure environment variables**
```bash
cp .env.example .env
```

Edit `.env` and fill in:
- `ENTREZ_EMAIL` — required (any valid email, used to identify Entrez API requests)
- `OPENAI_API_KEY` — optional (if omitted, falls back to free local flan-t5-base)
- `ENTREZ_API_KEY` — optional (increases PubMed rate limit from 3 to 10 req/sec)

---

## Usage

**Step 1 — Download PubMed abstracts**
```bash
python src/fetch_data.py
```
Downloads 200+ abstracts on thoracic disease to `data/abstracts.json`. Takes ~2 minutes.

**Step 2 — Build the vector index**
```bash
python src/ingest.py
```
Chunks, embeds, and stores all abstracts in ChromaDB at `chroma_db/`. Takes ~1–3 minutes depending on hardware.

**Step 3 — Ask a question (CLI)**
```bash
# Single query
python main.py "What are the radiological signs of pneumonia?"

# Interactive mode
python main.py
```

**Step 4 — Run evaluation**
```bash
python src/evaluate.py
```
Tests 10 domain-specific questions and prints accuracy + timing report.

**Step 5 — Launch the web UI (optional)**
```bash
python app.py

# With a public shareable link
python app.py --share
```
Opens at `http://localhost:7860`

---

## Sample Output

```
[Query] What are the radiological signs of pneumonia on chest X-ray?

============================================================
Answer:
============================================================
Pneumonia on chest X-ray is characterized by airspace consolidation
and opacity, often with air bronchograms visible within the affected
region [1]. Lobar or segmental distribution is common, and bilateral
infiltrates may indicate atypical or viral pneumonia [2]. Ground-glass
opacities have also been reported in early-stage pneumonia detected
via high-resolution CT [3].

------------------------------------------------------------
Sources:
------------------------------------------------------------
  [1] "Radiographic features of community-acquired pneumonia"
       PMID: 31245678  |  Year: 2021  |  Score: 0.891
  [2] "Chest X-ray patterns in bacterial vs viral pneumonia"
       PMID: 29876543  |  Year: 2020  |  Score: 0.874
  [3] "CT imaging findings in early COVID-19 pneumonia"
       PMID: 32156789  |  Year: 2020  |  Score: 0.861
============================================================
```

---

## Evaluation Results

Run `python src/evaluate.py` to populate this table.

| # | Question | Result | Keywords Matched | Time (s) |
|---|---|---|---|---|
| 1 | What are the radiological findings of pneumonia on chest X-ray? | — | — | — |
| 2 | How is pleural effusion identified on imaging? | — | — | — |
| 3 | What imaging features distinguish malignant from benign pulmonary nodules? | — | — | — |
| 4 | What is the role of CT scan in diagnosing pulmonary embolism? | — | — | — |
| 5 | How does pneumothorax appear on a chest X-ray? | — | — | — |
| 6 | What are the chest X-ray findings in congestive heart failure? | — | — | — |
| 7 | What deep learning approaches are used for automated chest X-ray analysis? | — | — | — |
| 8 | What are the radiographic signs of tuberculosis in the lungs? | — | — | — |
| 9 | How is COPD or emphysema detected on chest imaging? | — | — | — |
| 10 | What is the significance of the air bronchogram sign in chest radiology? | — | — | — |

**Accuracy: — / 10 &nbsp;|&nbsp; Avg time: — s**

---

## What I Learned

- **RAG architecture** — How separating retrieval from generation reduces hallucination compared to pure LLM prompting, and why grounding answers in a document corpus is critical for high-stakes domains like medicine.
- **Vector embeddings and semantic search** — How sentence-transformer models map text into a continuous vector space where semantically similar passages cluster together, enabling similarity search that goes beyond keyword matching.
- **Vector databases** — How ChromaDB uses HNSW (Hierarchical Navigable Small World) graphs for approximate nearest-neighbor search, trading a small accuracy loss for orders-of-magnitude faster retrieval at scale.
- **LLM prompt engineering** — How prompt structure (explicit grounding instructions, numbered sources, citation format) directly affects answer quality and citation consistency in RAG systems.

---

## Future Improvements

- **Reranking with cross-encoders** — Use a cross-encoder model (e.g. `ms-marco-MiniLM`) to rerank the top-k retrieved chunks by relevance before passing to the LLM, improving answer quality.
- **Full paper PDFs** — Extend ingestion to handle full-text PDFs (not just abstracts) using `pypdf` or `unstructured`, enabling longer-context answers.
- **Chunk size experiments** — Systematically evaluate chunk sizes (256, 500, 1000) and overlap values against the evaluation set to find optimal retrieval granularity.
- **Alternative embedding models** — Benchmark domain-specific biomedical embeddings (e.g. `pritamdeka/S-PubMedBert-MS-MARCO`) against `all-MiniLM-L6-v2` for this corpus.
- **Expanded dataset** — Fetch full-text articles via PubMed Central Open Access and include clinical guidelines (e.g. ACR, CHEST) for broader coverage.

---

## Resume Bullets

- Built an end-to-end Retrieval-Augmented Generation (RAG) system to answer natural language queries over 200+ PubMed medical abstracts using Python, ChromaDB, and OpenAI GPT-3.5
- Implemented semantic search using SentenceTransformers embeddings and cosine similarity retrieval, returning top-k cited sources with each generated answer
- Designed a context-grounded prompting strategy to reduce LLM hallucination and evaluated pipeline accuracy across 10 domain-specific question-answer pairs
- Demonstrated end-to-end LLM integration skills including document ingestion, vector indexing, prompt engineering, and answer generation with source attribution

---

## License

MIT
