"""임베딩 제공자 선택과 인덱스 지문 (네트워크·모델 다운로드 없음)."""
from __future__ import annotations

import copy

import pytest

from src.embeddings.embedder import EmbeddingConfigError, build_embedder
from src.utils.config import load_config
from src.vectordb.vector_store import collection_name, index_fingerprint
from tests.conftest import ROOT


@pytest.fixture
def openai_cfg():
    return load_config(ROOT / "config.openai-embed.yaml")


def test_openai_provider_builds_openai_embeddings(openai_cfg, monkeypatch):
    from langchain_openai import OpenAIEmbeddings

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    emb = build_embedder(openai_cfg)
    assert isinstance(emb, OpenAIEmbeddings)
    assert emb.model == "text-embedding-3-small"
    assert emb.dimensions is None


def test_openai_dimensions_passed(openai_cfg, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    openai_cfg["embedding"]["dimensions"] = 512
    assert build_embedder(openai_cfg).dimensions == 512


def test_openai_requires_api_key(openai_cfg, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(EmbeddingConfigError, match="OPENAI_API_KEY"):
        build_embedder(openai_cfg)


def test_unknown_provider_rejected(openai_cfg):
    openai_cfg["embedding"]["provider"] = "nope"
    with pytest.raises(EmbeddingConfigError):
        build_embedder(openai_cfg)


def test_openai_uses_separate_collection(openai_cfg):
    base = load_config(ROOT / "config.yaml")
    assert collection_name(openai_cfg) != collection_name(base)


def test_dimensions_only_in_fingerprint_when_set(openai_cfg):
    assert "dimensions" not in index_fingerprint(openai_cfg)["embedding"]  # 기존 컬렉션 이름 유지

    reduced = copy.deepcopy(openai_cfg)
    reduced["embedding"]["dimensions"] = 512
    assert index_fingerprint(reduced)["embedding"]["dimensions"] == 512
    assert collection_name(reduced) != collection_name(openai_cfg)
