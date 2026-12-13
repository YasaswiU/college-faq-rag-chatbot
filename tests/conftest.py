"""Shared test helpers: an offline embedder and a fake LLM (no downloads, no API calls)."""
from __future__ import annotations

import re
import zlib

import numpy as np
import pytest

import rag_engine as rag

STOPWORDS = {
    "the", "a", "an", "is", "are", "of", "to", "do", "does", "i", "my", "me", "you", "for", "in",
    "on", "at", "and", "or", "what", "how", "can", "it", "be", "by", "with", "there", "have", "has",
    "question", "answer",
}


class HashingEmbedder:
    """Deterministic bag-of-words embedder used ONLY for tests.

    It is NOT semantic; it just lets us exercise the retrieval pipeline offline.
    """
    DIM = 1024

    @staticmethod
    def _tokens(text: str):
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            if w in STOPWORDS:
                continue
            yield w[:-1] if len(w) > 3 and w.endswith("s") else w

    def encode(self, texts):
        out = np.zeros((len(texts), self.DIM), dtype="float32")
        for i, t in enumerate(texts):
            for tok in self._tokens(t):
                out[i, zlib.crc32(tok.encode()) % self.DIM] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class FakeLLM:
    """Records the prompts it receives and returns a canned reply."""
    def __init__(self, reply="Fake grounded answer."):
        self.reply = reply
        self.calls = []

    def generate(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return self.reply


@pytest.fixture(scope="session")
def dataset():
    return rag.load_dataset(rag.DEFAULT_DATASET_PATH)


@pytest.fixture()
def engine(dataset):
    return rag.RAGEngine(dataset, HashingEmbedder(), llm=FakeLLM(), min_similarity=0.2)
