"""검색 방식(vector | bm25 | hybrid), 후보 수, 메타데이터 필터 적용.

- vector: Chroma 코사인 유사도 (KoE5 질의 임베딩)
- bm25:   langchain_teddynote KiwiBM25Retriever (Kiwi 형태소 분석 + BM25). 컬렉션의 청크로 메모리에 생성
- hybrid: 두 결과를 RRF(Reciprocal Rank Fusion)로 결합

반환: (Document, scores) 목록. scores에는 백엔드가 준 점수(vector_score, bm25_score, rrf_score)를 담는다.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from langchain_core.documents import Document
from src.vectordb.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class Hit:
    doc: Document
    scores: dict = field(default_factory=dict)
    ref_from: str | None = None  # 참조 조문 확장으로 덧붙인 경우, 이 조문을 참조한 조문 (예: "제40조")

    @property
    def chunk_id(self) -> str:
        return self.doc.metadata["chunk_id"]


def _matches(meta: dict, where: dict | None) -> bool:
    return not where or all(meta.get(k) == v for k, v in where.items())

def _to_chroma_where(where: dict | None) -> dict | None:
    if not where:
        return None
    if len(where) == 1:
        return dict(where)
    return {"$and": [{k: v} for k, v in where.items()]}


class Retriever:
    def __init__(self, cfg: dict, store: VectorStore):
        r = cfg["retrieval"]
        self.mode = r.get("mode", "hybrid")
        if self.mode not in ("vector", "bm25", "hybrid"):
            raise ValueError(f"retrieval.mode 값 오류: {self.mode}")
        self.rrf_k = int(r.get("rrf_k", 60))
        self.default_filter = r.get("filter")
        self.store = store
        self._bm25 = None
        self._bm25_count = -1

    def _bm25_retriever(self):
        count = self.store.count()
        if self._bm25 is None or count != self._bm25_count:  # 재색인 후 다시 만든다
            from langchain_teddynote.retrievers import KiwiBM25Retriever

            docs = self.store.all_documents()
            self._bm25 = KiwiBM25Retriever.from_documents(docs)
            self._bm25_count = count
            logger.info("KiwiBM25 인덱스 생성: 청크 %d개", len(docs))
        return self._bm25

    def corpus(self) -> list[Document]:
        """컬렉션의 전체 청크 (BM25 인덱스와 같은 목록을 재사용)."""
        if self.mode != "vector":
            return self._bm25_retriever().docs
        count = self.store.count()
        if getattr(self, "_corpus_count", None) != count:
            self._corpus, self._corpus_count = self.store.all_documents(), count
        return self._corpus

    def _bm25_search(self, query: str, k: int, where: dict | None) -> list[Hit]:
        bm25 = self._bm25_retriever()
        # search_with_score()는 softmax로 정규화한 점수를 주므로, 원래 BM25 점수를 직접 계산한다.
        # 점수 0(질의 형태소와 겹치는 토큰 없음)은 후보에서 뺀다.
        scores = bm25.vectorizer.get_scores(bm25.preprocess_func(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits = []
        for i in order:
            if scores[i] <= 0 or len(hits) >= k:
                break
            doc = bm25.docs[i]
            if not _matches(doc.metadata, where):
                continue
            hits.append(Hit(Document(page_content=doc.page_content, metadata=dict(doc.metadata)),
                            {"bm25_score": float(scores[i])}))
        return hits

    def _vector_search(self, query: str, k: int, where: dict | None) -> list[Hit]:
        return [Hit(doc, {"vector_score": score})
                for doc, score in self.store.similarity_search(query, k, where=_to_chroma_where(where))]

    def retrieve(self, query: str, k: int, where: dict | None = None) -> list[Hit]:
        where = where if where is not None else self.default_filter
        if self.mode == "vector":
            hits = self._vector_search(query, k, where)
        elif self.mode == "bm25":
            hits = self._bm25_search(query, k, where)
        else:
            hits = self._fuse(self._vector_search(query, k, where), self._bm25_search(query, k, where), k=k)
        logger.info("검색(%s): 후보 %d개 %s", self.mode, len(hits), [h.chunk_id for h in hits])
        return hits

    def _fuse(self, *ranked_lists: list[Hit], k: int) -> list[Hit]:
        merged: dict[str, Hit] = {}
        for hits in ranked_lists:
            for rank, hit in enumerate(hits, 1):
                cur = merged.setdefault(hit.chunk_id, Hit(hit.doc, {"rrf_score": 0.0}))
                cur.scores.update(hit.scores)
                cur.scores["rrf_score"] += 1.0 / (self.rrf_k + rank)
        fused = sorted(merged.values(), key=lambda h: h.scores["rrf_score"], reverse=True)
        return fused[:k]
