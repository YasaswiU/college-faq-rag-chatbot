"""
Run the evaluation questions through the REAL pipeline and write a filled-in test report.

Needs: GROQ_API_KEY in .env, internet (first run downloads the embedding model).
Usage (from the project root):
    python tests/run_evaluation.py
Output:
    tests/TEST_REPORT_GENERATED.md   <- open it, review each row, fill in the last column
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import rag_engine as rag  # noqa: E402

QUESTIONS_CSV = ROOT / "tests" / "eval_questions.csv"
OUTPUT_MD = ROOT / "tests" / "TEST_REPORT_GENERATED.md"


def _cell(text: str) -> str:
    """Make text safe for a Markdown table cell."""
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def evaluate(engine: rag.RAGEngine, questions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for q in questions.itertuples(index=False):
        try:
            resp = engine.answer(q.question)
            actual, grounded, top = resp.answer, resp.grounded, resp.sources[0] if resp.sources else None
        except rag.RAGError as exc:
            actual, grounded, top = f"ERROR: {exc}", None, None
        expected_grounded = str(q.expected_grounded).strip().lower() == "yes"
        auto = "ERROR" if grounded is None else ("PASS" if grounded == expected_grounded else "CHECK")
        rows.append({
            "no": q.no, "type": q.type, "question": q.question, "expected": q.expected_answer,
            "actual": actual, "top_source": f"#{top.id} ({top.score:.2f})" if top else "-", "auto": auto,
        })
    return pd.DataFrame(rows)


def to_markdown(results: pd.DataFrame, model: str) -> str:
    passed = int((results["auto"] == "PASS").sum())
    lines = [
        "# Test Report (generated)", "",
        f"- Date: {datetime.now():%Y-%m-%d %H:%M}",
        f"- LLM: Groq `{model}` | Embeddings: `{rag.DEFAULT_EMBEDDING_MODEL}` | Top-k: {rag.TOP_K}",
        f"- Automatic check: {passed}/{len(results)} rows behaved as expected "
        "(answered vs. refused). **Automatic = refusal behaviour only; you must still read each "
        "actual answer and compare it with the expected answer.**", "",
        "| # | Type | Question | Expected answer | Actual answer | Top source (score) | Auto check | Correct & grounded? (you) |",
        "|---|------|----------|-----------------|---------------|--------------------|------------|---------------------------|",
    ]
    for r in results.itertuples(index=False):
        lines.append(f"| {r.no} | {r.type} | {_cell(r.question)} | {_cell(r.expected)} | "
                     f"{_cell(r.actual)} | {r.top_source} | {r.auto} |  |")
    return "\n".join(lines) + "\n"


def main() -> int:
    rag.load_env()
    questions = pd.read_csv(QUESTIONS_CSV)
    print("Loading dataset and embedding model (first run downloads ~90 MB)...")
    engine = rag.build_engine()
    try:
        llm = rag.create_llm(rag.os.getenv("GROQ_MODEL", rag.DEFAULT_GROQ_MODEL))
    except rag.RAGError as exc:
        print(f"ERROR: {exc}")
        return 1
    engine.set_llm(llm)
    results = evaluate(engine, questions)
    OUTPUT_MD.write_text(to_markdown(results, llm.model), encoding="utf-8")
    print(results[["no", "type", "auto"]].to_string(index=False))
    print(f"\nReport written to {OUTPUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
