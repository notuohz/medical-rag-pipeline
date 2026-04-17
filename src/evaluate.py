"""
evaluate.py

Evaluates the RAG pipeline on 10 hand-written question/answer pairs about
thoracic diseases. For each question, runs run_rag() and checks whether
3+ key terms from the expected answer appear in the generated answer.

Prints a results table and summary (accuracy + average time).

Usage:
    python src/evaluate.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import run_rag

# ---------------------------------------------------------------------------
# 10 domain-specific Q&A pairs.
# expected_keywords: terms that should appear in a correct answer.
# A result is counted as matched if 3+ keywords are found (case-insensitive).
# ---------------------------------------------------------------------------
QA_PAIRS: list[dict] = [
    {
        "question": "What are the common radiological findings of pneumonia on chest X-ray?",
        "expected_answer": "Pneumonia typically shows consolidation, airspace opacity, and infiltrates on chest X-ray, often with air bronchograms.",
        "expected_keywords": ["consolidation", "opacity", "infiltrate", "pneumonia", "airspace"],
    },
    {
        "question": "How is pleural effusion identified on imaging?",
        "expected_answer": "Pleural effusion appears as blunting of the costophrenic angle, fluid opacity, and meniscus sign on chest X-ray or ultrasound.",
        "expected_keywords": ["pleural", "effusion", "costophrenic", "fluid", "opacity"],
    },
    {
        "question": "What imaging features distinguish malignant from benign pulmonary nodules?",
        "expected_answer": "Malignant nodules tend to have irregular or spiculated margins, larger size, and growth on follow-up CT, whereas benign nodules are smooth and calcified.",
        "expected_keywords": ["malignant", "nodule", "spiculated", "calcif", "margin"],
    },
    {
        "question": "What is the role of CT scan in diagnosing pulmonary embolism?",
        "expected_answer": "CT pulmonary angiography (CTPA) is the gold standard for diagnosing pulmonary embolism, showing filling defects in pulmonary arteries.",
        "expected_keywords": ["CT", "pulmonary", "embolism", "filling defect", "angiography"],
    },
    {
        "question": "How does pneumothorax appear on a chest X-ray?",
        "expected_answer": "Pneumothorax appears as a visible pleural line with absent lung markings beyond it and possible tracheal deviation in tension pneumothorax.",
        "expected_keywords": ["pneumothorax", "pleural", "lung marking", "tracheal", "tension"],
    },
    {
        "question": "What are the chest X-ray findings in congestive heart failure?",
        "expected_answer": "Congestive heart failure shows cardiomegaly, pulmonary vascular congestion, Kerley B lines, and pleural effusions on chest X-ray.",
        "expected_keywords": ["cardiomegaly", "congestion", "Kerley", "pleural", "heart failure"],
    },
    {
        "question": "What deep learning approaches are used for automated chest X-ray analysis?",
        "expected_answer": "Convolutional neural networks (CNNs) including ResNet and DenseNet architectures are commonly used for automated classification of chest X-ray pathologies.",
        "expected_keywords": ["convolutional", "neural network", "CNN", "ResNet", "classification"],
    },
    {
        "question": "What are the radiographic signs of tuberculosis in the lungs?",
        "expected_answer": "Tuberculosis on chest X-ray shows upper lobe infiltrates, cavitation, nodules, and lymphadenopathy, with miliary pattern in disseminated disease.",
        "expected_keywords": ["tuberculosis", "cavitation", "upper lobe", "infiltrate", "nodule"],
    },
    {
        "question": "How is COPD or emphysema detected on chest imaging?",
        "expected_answer": "COPD and emphysema on chest X-ray show hyperinflation, flattened diaphragm, increased AP diameter, and hyperlucency of lung fields.",
        "expected_keywords": ["COPD", "emphysema", "hyperinflation", "diaphragm", "hyperlucen"],
    },
    {
        "question": "What is the significance of the air bronchogram sign in chest radiology?",
        "expected_answer": "Air bronchograms indicate patent airways surrounded by consolidated or fluid-filled alveoli, commonly seen in pneumonia and pulmonary edema.",
        "expected_keywords": ["air bronchogram", "consolidat", "alveoli", "pneumonia", "edema"],
    },
]

# Number of keywords that must match for a result to be counted as correct
MATCH_THRESHOLD = 3


def keyword_match(generated: str, keywords: list[str], threshold: int = MATCH_THRESHOLD) -> tuple[bool, int]:
    """
    Check how many expected keywords appear in the generated answer.

    Uses case-insensitive substring matching so partial stems like
    "consolidat" match both "consolidation" and "consolidated".

    Args:
        generated: The LLM-generated answer string.
        keywords: List of expected keyword strings.
        threshold: Minimum matches to count as correct.

    Returns:
        Tuple of (matched: bool, match_count: int).
    """
    generated_lower = generated.lower()
    count = sum(1 for kw in keywords if kw.lower() in generated_lower)
    return count >= threshold, count


def run_evaluation() -> None:
    """
    Run all 10 Q&A pairs through the RAG pipeline and print a results table.

    Reports:
        - Per-question: question (truncated), matched (yes/no), keywords hit, time taken
        - Summary: accuracy (X/10) and average retrieval+generation time
    """
    print("\n" + "=" * 80)
    print("  Medical RAG Pipeline — Evaluation Report")
    print("=" * 80)
    print(f"  Evaluating {len(QA_PAIRS)} questions | Match threshold: {MATCH_THRESHOLD}+ keywords\n")

    results = []
    total_time = 0.0

    for i, pair in enumerate(QA_PAIRS, 1):
        question = pair["question"]
        keywords = pair["expected_keywords"]

        print(f"[{i:02d}/{len(QA_PAIRS)}] {question[:70]}...")

        start = time.perf_counter()
        try:
            rag_result = run_rag(question)
            generated = rag_result["answer"]
        except Exception as e:
            print(f"       ERROR: {e}")
            generated = ""
        elapsed = time.perf_counter() - start
        total_time += elapsed

        matched, match_count = keyword_match(generated, keywords)

        results.append({
            "question": question,
            "matched": matched,
            "match_count": match_count,
            "total_keywords": len(keywords),
            "elapsed": elapsed,
        })

        status = "PASS" if matched else "FAIL"
        print(f"       {status} | Keywords: {match_count}/{len(keywords)} | Time: {elapsed:.2f}s\n")

    # Print summary table
    print("\n" + "=" * 80)
    print(f"  {'#':<4} {'Question':<52} {'Result':<6} {'KW':<6} {'Time':>6}")
    print("-" * 80)
    for i, r in enumerate(results, 1):
        q_short = r["question"][:50] + ".." if len(r["question"]) > 50 else r["question"]
        status = "PASS" if r["matched"] else "FAIL"
        kw = f"{r['match_count']}/{r['total_keywords']}"
        print(f"  {i:<4} {q_short:<52} {status:<6} {kw:<6} {r['elapsed']:>5.2f}s")

    # Summary stats
    correct = sum(1 for r in results if r["matched"])
    accuracy = correct / len(results) * 100
    avg_time = total_time / len(results)

    print("=" * 80)
    print(f"  Accuracy    : {correct}/{len(results)} ({accuracy:.0f}%)")
    print(f"  Average time: {avg_time:.2f}s per query")
    print(f"  Total time  : {total_time:.2f}s")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_evaluation()
