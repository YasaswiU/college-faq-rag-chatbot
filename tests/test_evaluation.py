"""Checks the evaluation question set and the report generator (offline)."""
import pandas as pd

import rag_engine as rag
from tests.conftest import FakeLLM, HashingEmbedder
from tests.run_evaluation import evaluate, to_markdown

QUESTIONS = rag.PROJECT_ROOT / "tests" / "eval_questions.csv"


def test_question_set_covers_all_three_types():
    q = pd.read_csv(QUESTIONS)
    assert len(q) >= 10
    assert {"factual", "paraphrased", "out-of-dataset"} <= set(q["type"])


def test_report_generation_offline(dataset):
    engine = rag.RAGEngine(dataset, HashingEmbedder(), llm=FakeLLM("Some answer."), min_similarity=0.2)
    results = evaluate(engine, pd.read_csv(QUESTIONS))
    md = to_markdown(results, "fake-model")
    assert len(results) == 14 and md.count("\n| ") >= 14
    # the clearly unrelated question must be refused
    row = results[results["question"] == "What is the capital of France?"].iloc[0]
    assert row["actual"] == rag.NOT_FOUND_MESSAGE and row["auto"] == "PASS"
