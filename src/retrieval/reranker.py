"""검색 후보 재정렬 (BAAI/bge-reranker-v2-m3, CrossEncoder)."""
from __future__ import annotations
import logging
from typing import Protocol
from langchain_core.documents import Document
from src.utils.config import resolve_device

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[tuple[Document, float]]: ...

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

def build_reranker(cfg: dict) -> Reranker | None:
    r = cfg.get("reranker") or {}
    if not r.get("enabled") or not r.get("model") or str(r.get("model")).upper() == "NONE":
        return None
    return CrossEncoderReranker(r["model"], device=r.get("device", "auto"), max_length=int(r.get("max_length", 512)),
                                batch_size=int(r.get("batch_size", 8)))
