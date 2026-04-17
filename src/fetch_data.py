"""
fetch_data.py

Downloads PubMed abstracts related to thoracic disease and chest X-ray diagnosis
using the Biopython Entrez API. Saves results to data/abstracts.json.

Usage:
    python src/fetch_data.py
"""

import json
import os
import time
from pathlib import Path
from typing import Optional

from Bio import Entrez
from dotenv import load_dotenv

load_dotenv()

# Entrez requires a valid email to identify your requests
ENTREZ_EMAIL: str = os.getenv("ENTREZ_EMAIL", "")
ENTREZ_API_KEY: Optional[str] = os.getenv("ENTREZ_API_KEY", None)

# Output path relative to project root
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "abstracts.json"

# Search configuration
SEARCH_QUERY = "thoracic disease chest xray diagnosis"
MAX_RECORDS = 250  # fetch slightly more than 200 to account for missing abstracts
BATCH_SIZE = 50    # number of records to fetch per request
RATE_LIMIT_DELAY = 0.34  # ~3 requests/sec without API key; 0.11 with key


def configure_entrez() -> None:
    """Configure Biopython Entrez with email and optional API key."""
    if not ENTREZ_EMAIL:
        raise ValueError(
            "ENTREZ_EMAIL is not set. Add it to your .env file.\n"
            "Example: ENTREZ_EMAIL=yourname@email.com"
        )
    Entrez.email = ENTREZ_EMAIL
    if ENTREZ_API_KEY:
        Entrez.api_key = ENTREZ_API_KEY
        print(f"[Entrez] Using API key — rate limit: 10 req/sec")
    else:
        print(f"[Entrez] No API key — rate limit: 3 req/sec")
    print(f"[Entrez] Email set to: {ENTREZ_EMAIL}")


def search_pubmed(query: str, max_results: int) -> list[str]:
    """
    Search PubMed for a query and return a list of PMIDs.

    Args:
        query: Search string for PubMed.
        max_results: Maximum number of PMIDs to retrieve.

    Returns:
        List of PMID strings.
    """
    print(f"\n[Search] Querying PubMed: '{query}' (max {max_results} results)...")
    handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results)
    record = Entrez.read(handle)
    handle.close()
    pmids = record["IdList"]
    print(f"[Search] Found {len(pmids)} PMIDs.")
    return pmids


def fetch_abstracts_batch(pmids: list[str]) -> list[dict]:
    """
    Fetch full records for a batch of PMIDs using efetch.

    Args:
        pmids: List of PubMed IDs to fetch.

    Returns:
        List of parsed abstract dicts.
    """
    ids_str = ",".join(pmids)
    handle = Entrez.efetch(db="pubmed", id=ids_str, rettype="xml", retmode="xml")
    records = Entrez.read(handle)
    handle.close()

    abstracts = []
    for article in records.get("PubmedArticle", []):
        try:
            medline = article["MedlineCitation"]
            article_data = medline["Article"]

            pmid = str(medline["PMID"])
            title = str(article_data.get("ArticleTitle", "")).strip()

            # Abstract may be structured (multiple sections) or plain text
            abstract_obj = article_data.get("Abstract", {})
            abstract_texts = abstract_obj.get("AbstractText", [])
            if isinstance(abstract_texts, list):
                abstract = " ".join(str(t) for t in abstract_texts).strip()
            else:
                abstract = str(abstract_texts).strip()

            # Skip records with no usable abstract
            if not abstract or abstract.lower() in ("", "n/a", "none"):
                continue

            # Extract authors as "Last FM" format
            author_list = article_data.get("AuthorList", [])
            authors = []
            for author in author_list:
                last = author.get("LastName", "")
                initials = author.get("Initials", "")
                if last:
                    authors.append(f"{last} {initials}".strip())

            # Publication year from Journal > JournalIssue > PubDate
            pub_date = (
                article_data.get("Journal", {})
                .get("JournalIssue", {})
                .get("PubDate", {})
            )
            year = str(pub_date.get("Year", pub_date.get("MedlineDate", "Unknown")))[:4]

            abstracts.append({
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "year": year,
            })

        except (KeyError, IndexError, TypeError) as e:
            # Skip malformed records silently
            continue

    return abstracts


def fetch_all_abstracts(pmids: list[str]) -> list[dict]:
    """
    Fetch abstracts for all PMIDs in batches, with rate limiting and progress reporting.

    Args:
        pmids: Full list of PMIDs to fetch.

    Returns:
        List of abstract dicts.
    """
    all_abstracts = []
    total = len(pmids)
    delay = 0.11 if ENTREZ_API_KEY else RATE_LIMIT_DELAY

    print(f"\n[Fetch] Fetching {total} records in batches of {BATCH_SIZE}...")

    for i in range(0, total, BATCH_SIZE):
        batch = pmids[i: i + BATCH_SIZE]
        batch_num = (i // BATCH_SIZE) + 1

        try:
            batch_results = fetch_abstracts_batch(batch)
            all_abstracts.extend(batch_results)
        except Exception as e:
            print(f"[Fetch] WARNING: Batch {batch_num} failed ({e}). Retrying once...")
            time.sleep(2)
            try:
                batch_results = fetch_abstracts_batch(batch)
                all_abstracts.extend(batch_results)
            except Exception as retry_err:
                print(f"[Fetch] ERROR: Batch {batch_num} retry failed ({retry_err}). Skipping.")

        fetched_so_far = min(i + BATCH_SIZE, total)
        if fetched_so_far % 50 == 0 or fetched_so_far == total:
            print(f"[Fetch] Progress: {fetched_so_far}/{total} PMIDs processed "
                  f"| Abstracts collected: {len(all_abstracts)}")

        # Respect Entrez rate limits between batches
        time.sleep(delay)

    return all_abstracts


def save_abstracts(abstracts: list[dict], output_path: Path) -> None:
    """
    Save the list of abstract dicts to a JSON file.

    Args:
        abstracts: List of parsed abstract dicts.
        output_path: Path to write the JSON file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(abstracts, f, indent=2, ensure_ascii=False)
    print(f"\n[Save] Saved {len(abstracts)} abstracts to {output_path}")


def main() -> None:
    """Main entry point: configure Entrez, search, fetch, and save abstracts."""
    configure_entrez()

    pmids = search_pubmed(SEARCH_QUERY, MAX_RECORDS)
    if not pmids:
        print("[Error] No PMIDs returned. Check your query or network connection.")
        return

    abstracts = fetch_all_abstracts(pmids)

    if len(abstracts) < 200:
        print(f"[Warning] Only {len(abstracts)} abstracts collected (target: 200+). "
              "Some records may have lacked abstracts.")
    else:
        print(f"\n[Done] Successfully collected {len(abstracts)} abstracts.")

    save_abstracts(abstracts, OUTPUT_PATH)


if __name__ == "__main__":
    main()
