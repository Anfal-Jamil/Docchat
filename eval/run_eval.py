"""
Simple retrieval + answer-quality evaluation for DocChat.

This measures two things against a hand-written test set (eval/qa_testset.json):
  1. Retrieval hit-rate: did the top-k retrieved chunks include a chunk from
     the expected source document?
  2. Keyword coverage: does the generated answer mention the expected
     keywords (a cheap proxy for "did it actually answer the question").

Usage:
    python -m eval.run_eval

Requires documents to already be ingested (via the API or a script) and
ANTHROPIC_API_KEY set in .env if you want the keyword-coverage check to run
(retrieval hit-rate alone works without the API key).
"""
import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.vector_store import VectorStore  # noqa: E402

load_dotenv()


def load_testset(path: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    return data["test_cases"]


def evaluate_retrieval(store: VectorStore, test_cases: list[dict], top_k: int = 4) -> dict:
    hits = 0
    details = []

    for case in test_cases:
        matches = store.query(case["question"], top_k=top_k)
        retrieved_sources = {m["source"] for m in matches}
        hit = case["expected_source"] in retrieved_sources
        hits += hit
        details.append({
            "question": case["question"],
            "expected_source": case["expected_source"],
            "retrieved_sources": sorted(retrieved_sources),
            "hit": hit,
        })

    hit_rate = hits / len(test_cases) if test_cases else 0.0
    return {"hit_rate": hit_rate, "hits": hits, "total": len(test_cases), "details": details}


def evaluate_answers(store: VectorStore, test_cases: list[dict]) -> dict:
    from app.rag_pipeline import answer_question

    covered = 0
    details = []

    for case in test_cases:
        result = answer_question(case["question"], store)
        answer_lower = result["answer"].lower()
        keywords = case.get("expected_keywords", [])
        matched = [kw for kw in keywords if kw.lower() in answer_lower]
        full_coverage = len(matched) == len(keywords) if keywords else None
        if full_coverage:
            covered += 1
        details.append({
            "question": case["question"],
            "answer": result["answer"],
            "matched_keywords": matched,
            "expected_keywords": keywords,
        })

    scored = [c for c in test_cases if c.get("expected_keywords")]
    coverage_rate = covered / len(scored) if scored else None
    return {"coverage_rate": coverage_rate, "details": details}


def main():
    parser = argparse.ArgumentParser(description="Evaluate DocChat retrieval + answers")
    parser.add_argument("--testset", default="eval/qa_testset.json")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--skip-generation", action="store_true",
                         help="Only evaluate retrieval, skip LLM answer generation")
    args = parser.parse_args()

    test_cases = load_testset(args.testset)
    store = VectorStore()

    print(f"Running retrieval eval on {len(test_cases)} test cases...\n")
    retrieval_results = evaluate_retrieval(store, test_cases, top_k=args.top_k)
    print(f"Retrieval hit-rate: {retrieval_results['hit_rate']:.0%} "
          f"({retrieval_results['hits']}/{retrieval_results['total']})")
    for d in retrieval_results["details"]:
        status = "✅" if d["hit"] else "❌"
        print(f"  {status} {d['question']}")
        print(f"     expected: {d['expected_source']} | retrieved: {d['retrieved_sources']}")

    if not args.skip_generation:
        print("\nRunning answer-quality eval (calls the LLM)...\n")
        answer_results = evaluate_answers(store, test_cases)
        if answer_results["coverage_rate"] is not None:
            print(f"Keyword coverage rate: {answer_results['coverage_rate']:.0%}")
        for d in answer_results["details"]:
            print(f"  Q: {d['question']}")
            print(f"  A: {d['answer'][:200]}{'...' if len(d['answer']) > 200 else ''}")
            print(f"  matched keywords: {d['matched_keywords']} / {d['expected_keywords']}\n")


if __name__ == "__main__":
    main()
