"""
main.py

CLI entry point for the Medical RAG Pipeline.
Accepts a query as a command-line argument or prompts the user interactively.

Usage:
    # Single query via argument
    python main.py "What are the radiological signs of pneumonia?"

    # Interactive mode (no argument)
    python main.py
"""

import sys
from pathlib import Path

# Ensure src/ is importable regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pipeline import run_rag


def print_result(result: dict) -> None:
    """
    Pretty-print the RAG answer and source list.

    Args:
        result: Dict returned by run_rag() with keys 'answer' and 'sources'.
    """
    print("\n" + "=" * 60)
    print("Answer:")
    print("=" * 60)
    print(result["answer"])

    print("\n" + "-" * 60)
    print("Sources:")
    print("-" * 60)
    if not result["sources"]:
        print("  (no sources returned)")
    else:
        for src in result["sources"]:
             indices = "".join(f"[{n}]" for n in src["chunk_indices"])
             print(f'  {indices} "{src["title"]}"')
             print(f'       PMID: {src["pmid"]}  |  Year: {src["year"]}  |  Score: {src["score"]}')
    print("=" * 60 + "\n")


def run_interactive() -> None:
    """
    Run the CLI in interactive loop mode.
    User can type queries repeatedly; type 'exit' or 'quit' to stop.
    """
    print("\n=== Medical RAG Pipeline ===")
    print("Ask a question about thoracic diseases and chest X-ray diagnosis.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            query = input("Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Exit] Goodbye.")
            break

        if not query:
            print("[Hint] Please enter a non-empty question.\n")
            continue

        if query.lower() in ("exit", "quit"):
            print("[Exit] Goodbye.")
            break

        try:
            result = run_rag(query)
            print_result(result)
        except (ValueError, RuntimeError, FileNotFoundError) as e:
            print(f"\n[Error] {e}\n")


def run_single(query: str) -> None:
    """
    Run the pipeline for a single query passed as a CLI argument.

    Args:
        query: The question string from sys.argv.
    """
    print(f"\n[Query] {query}")
    try:
        result = run_rag(query)
        print_result(result)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"\n[Error] {e}")
        sys.exit(1)


def main() -> None:
    """Entry point: single-query mode if argument given, else interactive mode."""
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        run_single(query)
    else:
        run_interactive()


if __name__ == "__main__":
    main()
