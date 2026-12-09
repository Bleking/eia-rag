"""
Chroma 벡터 저장소: 청크 저장·갱신·삭제와 벡터 검색.

인덱스 호환성
- 임베딩 모델·접두어·정규화, 청킹 전략·크기·겹침으로 "인덱스 지문"을 만들고 컬렉션 이름에 붙인다.
  설정이 바뀌면 다른 컬렉션을 쓰게 되므로 기존 인덱스를 덮어쓰지 않는다.
- 이전 컬렉션은 자동 삭제하지 않는다. `python main.py index list` / `index drop <이름>`으로 직접 정리한다.

갱신 규칙 (sync)
- 청크 ID는 본문 해시를 포함하므로 같은 자료는 같은 ID로 upsert 된다(중복 없음).
- 현재 색인 대상 파일의 새 ID 집합에 없는 기존 청크(바뀐 조문, 삭제된 파일)는 삭제한다.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

FINGERPRINT_KEYS = {
    "embedding": ("provider", "model", "query_prefix", "passage_prefix", "normalize"),
    "chunking": ("strategy", "unit", "chunk_size", "chunk_overlap"),
}


def index_fingerprint(cfg: dict) -> dict:
    return {sec: {k: cfg[sec].get(k) for k in keys} for sec, keys in FINGERPRINT_KEYS.items()}

def collection_name(cfg: dict) -> str:
    fp = json.dumps(index_fingerprint(cfg), sort_keys=True, ensure_ascii=False)
    return f"{cfg['vectordb'].get('collection_prefix', 'rag')}_{hashlib.sha1(fp.encode()).hexdigest()[:8]}"

def _sanitize(meta: dict) -> dict:
    """Chroma 메타데이터는 str/int/float/bool만 허용한다."""
    return {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))}


class VectorStore:
    def __init__(self, cfg: dict, embeddings: Embeddings | None = None):
        import chromadb

        self.cfg = cfg
        self.persist_dir = Path(cfg["vectordb"]["persist_directory"])
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.name = collection_name(cfg)
        self.embeddings = embeddings

    # --------------------------------------------------------------- collection
    def exists(self) -> bool:
        return self.name in [c.name if hasattr(c, "name") else c for c in self.client.list_collections()]

    def _collection(self, create: bool = False):
        if create:
            fp = json.dumps(index_fingerprint(self.cfg), ensure_ascii=False, sort_keys=True)
            return self.client.get_or_create_collection(
                self.name, metadata={"hnsw:space": "cosine", "fingerprint": fp},
            )
        return self.client.get_collection(self.name)

    def count(self) -> int:
        return self._collection().count() if self.exists() else 0

    def list_indexes(self) -> list[dict]:
        out = []
        for c in self.client.list_collections():
            col = self.client.get_collection(c.name if hasattr(c, "name") else c)
            out.append({"name": col.name, "count": col.count(), "active": col.name == self.name,
                        "fingerprint": (col.metadata or {}).get("fingerprint")})
        return out

    def drop(self, name: str) -> None:
        self.client.delete_collection(name)

    # -------------------------------------------------------------------- write
    def sync(self, chunks: list[Document], sources: list[str], batch_size: int = 64) -> dict:
        """chunks를 upsert하고 sources 범위에서 더 이상 존재하지 않는 청크를 지운다.

        sources: 이번 색인에서 읽은 파일 목록. 컬렉션에 있지만 sources에 없는 파일의 청크도 삭제한다
        (문서 폴더에서 지워진 파일).
        """
        if self.embeddings is None:
            raise RuntimeError("색인에는 임베딩 모델이 필요합니다")
        col = self._collection(create=True)
        existing = col.get(include=["metadatas"])
        existing_ids = set(existing["ids"])
        new_ids = [c.metadata["chunk_id"] for c in chunks]
        if len(set(new_ids)) != len(new_ids):
            raise ValueError("청크 ID 중복이 있습니다 (chunker 버그)")

        to_add = [c for c in chunks if c.metadata["chunk_id"] not in existing_ids]
        stale = sorted(existing_ids - set(new_ids))

        for i in range(0, len(to_add), batch_size):
            batch = to_add[i:i + batch_size]
            vectors = self.embeddings.embed_documents([c.page_content for c in batch])
            col.upsert(
                ids=[c.metadata["chunk_id"] for c in batch],
                documents=[c.page_content for c in batch],
                metadatas=[_sanitize(c.metadata) for c in batch],
                embeddings=vectors,
            )
            logger.info("임베딩·저장 %d/%d", min(i + batch_size, len(to_add)), len(to_add))
        if stale:
            for i in range(0, len(stale), 500):
                col.delete(ids=stale[i:i + 500])
            logger.info("이전 청크 삭제 %d개: %s%s", len(stale), stale[:5], " ..." if len(stale) > 5 else "")

        stats = {"collection": self.name, "chunks": len(chunks), "added": len(to_add),
                 "unchanged": len(chunks) - len(to_add), "deleted": len(stale), "total": col.count(),
                 "sources": len(sources)}
        logger.info("색인 결과: %s", stats)
        return stats

    # --------------------------------------------------------------------- read
    def all_documents(self, where: dict | None = None) -> list[Document]:
        res = self._collection().get(where=where, include=["documents", "metadatas"])
        return [Document(page_content=d, metadata=m, id=i)
                for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]

    def similarity_search(self, query: str, k: int, where: dict | None = None) -> list[tuple[Document, float]]:
        """코사인 유사도(1 - 거리)와 함께 반환."""
        if self.embeddings is None:
            raise RuntimeError("벡터 검색에는 임베딩 모델이 필요합니다")
        col = self._collection()
        n = col.count()
        if n == 0:
            return []
        res = col.query(query_embeddings=[self.embeddings.embed_query(query)], n_results=min(k, n),
                        where=where, include=["documents", "metadatas", "distances"])
        return [(Document(page_content=d, metadata=m, id=i), 1.0 - float(dist))
                for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]
