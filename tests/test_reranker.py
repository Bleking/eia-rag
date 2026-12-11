"""리랭커 제공자 선택과 Cohere 응답 처리 (네트워크·모델 다운로드 없음)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from src.retrieval.reranker import CohereReranker, RerankerConfigError, build_reranker
from src.utils.config import load_config
from tests.conftest import ROOT


class FakeCohereClient:
    """점수 표를 받아 Cohere v2 rerank 응답 모양(점수 내림차순, 원래 index)을 흉내낸다."""

    def __init__(self, scores: dict[str, float]):
        self.scores = scores
        self.calls: list[dict] = []

    def rerank(self, *, model, query, documents, top_n, max_tokens_per_doc):
        self.calls.append({"model": model, "query": query, "documents": list(documents), "top_n": top_n,
                           "max_tokens_per_doc": max_tokens_per_doc})
        ranked = sorted(range(len(documents)), key=lambda i: self.scores[documents[i]], reverse=True)[:top_n]
        return SimpleNamespace(results=[SimpleNamespace(index=i, relevance_score=self.scores[documents[i]])
                                        for i in ranked])


DOCS = [Document(page_content=t) for t in ("가", "나", "다")]
SCORES = {"가": 0.1, "나": 0.9, "다": 0.5}


def test_cohere_rerank_orders_and_truncates():
    client = FakeCohereClient(SCORES)
    rr = CohereReranker("rerank-v3.5", client=client)
    out = rr.rerank("질문", DOCS, 2)
    assert [(d.page_content, s) for d, s in out] == [("나", 0.9), ("다", 0.5)]
    assert client.calls[0]["top_n"] == 2 and client.calls[0]["model"] == "rerank-v3.5"
    assert client.calls[0]["max_tokens_per_doc"] == 4096


def test_cohere_score_keeps_input_order():
    rr = CohereReranker("rerank-v3.5", client=FakeCohereClient(SCORES))
    assert rr.score("질문", DOCS) == [0.1, 0.9, 0.5]


def test_cohere_empty_docs_no_call():
    client = FakeCohereClient(SCORES)
    rr = CohereReranker("rerank-v3.5", client=client)
    assert rr.rerank("질문", [], 4) == [] and rr.score("질문", []) == []
    assert client.calls == []


def test_cohere_top_n_capped_to_doc_count():
    client = FakeCohereClient(SCORES)
    CohereReranker("rerank-v3.5", client=client).rerank("질문", DOCS, 10)
    assert client.calls[0]["top_n"] == 3


def test_default_config_builds_cohere(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    rr = build_reranker(load_config(ROOT / "config.yaml"))
    assert isinstance(rr, CohereReranker) and rr.model_name == "rerank-v3.5"


def test_cohere_requires_api_key(monkeypatch):
    cfg = load_config(ROOT / "config.yaml")  # .env를 읽으므로 먼저 로드한 뒤 키를 지운다
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    with pytest.raises(RerankerConfigError, match="COHERE_API_KEY"):
        build_reranker(cfg)


@pytest.mark.parametrize("name", ["config.bge-reranker.yaml", "config.koe5.yaml", "tests/config.test.yaml"])
def test_bge_configs_select_huggingface(name):
    r = load_config(ROOT / name)["reranker"]
    assert r["provider"] == "huggingface" and r["model"] == "BAAI/bge-reranker-v2-m3"


def test_unknown_provider_rejected():
    with pytest.raises(RerankerConfigError, match="지원하지 않는"):
        build_reranker({"reranker": {"enabled": True, "provider": "foo", "model": "x"}})


def test_disabled_returns_none():
    assert build_reranker({"reranker": {"enabled": False, "provider": "cohere", "model": "rerank-v3.5"}}) is None
