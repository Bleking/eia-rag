"""검색 후보 재정렬.

제공자는 config.yaml의 reranker.provider 로 고른다.
- cohere:      Cohere Rerank API (환경 변수 COHERE_API_KEY, 예: rerank-v3.5)
- huggingface: 로컬 CrossEncoder (예: BAAI/bge-reranker-v2-m3)

두 구현 모두 0~1 점수를 돌려주지만 분포가 달라서 reranker.min_score는 제공자마다 따로 맞춰야 한다.
"""
from __future__ import annotations
import logging
import os
from typing import Protocol
from langchain_core.documents import Document
from src.utils.config import resolve_device

logger = logging.getLogger(__name__)


class RerankerConfigError(RuntimeError):
    """리랭커 설정 오류 (알 수 없는 제공자, API 키 없음 등)."""


class Reranker(Protocol):
    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[tuple[Document, float]]: ...

# CrossEncoder 리랭커 사용
class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "auto", max_length: int = 512, batch_size: int = 8):
        from sentence_transformers import CrossEncoder

        self.device = resolve_device(device)
        self.batch_size = batch_size
        kwargs = {"torch_dtype": "float16"} if self.device == "cuda" else {}
        logger.info("리랭커 로드: %s (device=%s, max_length=%d)", model_name, self.device, max_length)
        self.model = CrossEncoder(model_name, device=self.device, max_length=max_length, model_kwargs=kwargs)

    def score(self, query: str, docs: list[Document]) -> list[float]:
        if not docs:
            return []
        import torch

        scores = self.model.predict(
            [(query, d.page_content) for d in docs], activation_fn=torch.nn.Sigmoid(),
            batch_size=self.batch_size, show_progress_bar=False,
        )
        return [float(s) for s in scores]

    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[tuple[Document, float]]:
        ranked = sorted(zip(docs, self.score(query, docs)), key=lambda x: x[1], reverse=True)
        return ranked[:top_n]

# Cohere 계열 리랭커 사용 (API)
class CohereReranker:
    """
    - 질문마다 rerank 요청 1건(+ 참조 조문 확장 시 1건)을 보낸다.
    - 문서 하나당 max_tokens_per_doc(기본 4,096)까지 본다. 고용보험법 최장 조문은 약 1,350토큰이라 잘리지 않는다.
    - 요청 실패(네트워크, 요청 한도)는 SDK가 max_retries만큼 다시 시도한 뒤에도 실패하면 예외를 그대로 올린다.
      검색 순서로 몰래 대체하면 min_score 근거 부족 판정이 엉뚱하게 동작하기 때문이다.
    """
    def __init__(self, model_name: str, max_tokens_per_doc: int = 4096, timeout: float = 30.0,
                 max_retries: int = 3, client=None):
        if client is None:
            api_key = os.environ.get("COHERE_API_KEY")
            if not api_key:
                raise RerankerConfigError("COHERE_API_KEY 환경 변수가 없습니다. .env.example을 참고해 .env에 설정하세요.")
            import cohere

            client = cohere.ClientV2(api_key=api_key, timeout=timeout, max_retries=max_retries)
        self.client = client
        self.model_name = model_name
        self.max_tokens_per_doc = max_tokens_per_doc
        logger.info("리랭커: cohere/%s (max_tokens_per_doc=%d)", model_name, max_tokens_per_doc)

    def _ranked(self, query: str, docs: list[Document], top_n: int) -> list[tuple[int, float]]:
        resp = self.client.rerank(
            model=self.model_name, query=query, documents=[d.page_content for d in docs],
            top_n=top_n, max_tokens_per_doc=self.max_tokens_per_doc,
        )
        return [(r.index, float(r.relevance_score)) for r in resp.results]  # 점수 내림차순

    def score(self, query: str, docs: list[Document]) -> list[float]:
        """docs와 같은 순서의 점수 (참조 조문 확장에서 사용)."""
        if not docs:
            return []
        scores = [0.0] * len(docs)
        for i, s in self._ranked(query, docs, len(docs)):
            scores[i] = s
        return scores

    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[tuple[Document, float]]:
        if not docs:
            return []
        return [(docs[i], s) for i, s in self._ranked(query, docs, min(top_n, len(docs)))]


def build_reranker(cfg: dict) -> Reranker | None:
    r = cfg.get("reranker") or {}
    if not r.get("enabled") or not r.get("model") or str(r.get("model")).upper() == "NONE":
        return None
    provider = r.get("provider", "huggingface")

    if provider == "cohere":
        return CohereReranker(r["model"], max_tokens_per_doc=int(r.get("max_tokens_per_doc", 4096)),
                              timeout=float(r.get("timeout", 30)), max_retries=int(r.get("max_retries", 3)))

    if provider != "huggingface":
        raise RerankerConfigError(f"지원하지 않는 리랭커 제공자: {provider} (cohere | huggingface)")

    return CrossEncoderReranker(r["model"], device=r.get("device", "auto"), max_length=int(r.get("max_length", 512)),
                                batch_size=int(r.get("batch_size", 8)))
