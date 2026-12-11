"""
Chroma 벡터 저장소: 청크 저장·갱신·삭제와 벡터 검색.

LangChain의 Chroma 래퍼 대신 chromadb 클라이언트를 직접 쓴다.
- 바뀐 청크만 직접 임베딩해 벡터째 upsert 하는 증분 색인, 설정별 컬렉션 관리(목록·삭제)를 하려면
  어차피 클라이언트를 직접 다뤄야 하기 때문이다.
- 입출력은 LangChain 형식(Document, Embeddings)을 유지해 retriever·pipeline과 호환된다.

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

# 인덱스 지문에 들어가는 설정 키. 이 값들이 바뀌면 저장된 벡터를 재사용할 수 없으므로 새 컬렉션을 쓴다.
# - embedding: 모델·접두어·정규화가 다르면 벡터 공간(차원·분포) 자체가 달라진다.
# - chunking: 분할 방식이 다르면 청크 경계와 ID가 달라진다.
FINGERPRINT_KEYS = {
    "embedding": ("provider", "model", "query_prefix", "passage_prefix", "normalize"),
    "chunking": ("strategy", "unit", "chunk_size", "chunk_overlap"),
}


# 값이 있을 때만 지문에 넣는 키. 나중에 추가한 키라서, 값을 안 쓰는 기존 설정의 컬렉션 이름이 바뀌지 않게 한다.
# - embedding.dimensions: OpenAI text-embedding-3 계열의 출력 차원 축소
OPTIONAL_FINGERPRINT_KEYS = {
    "embedding": ("dimensions",),
}


def index_fingerprint(cfg: dict) -> dict:
    """설정에서 FINGERPRINT_KEYS에 해당하는 값만 뽑아 {섹션: {키: 값}} 형태로 반환한다."""
    fp = {sec: {k: cfg[sec].get(k) for k in keys} for sec, keys in FINGERPRINT_KEYS.items()}
    for sec, keys in OPTIONAL_FINGERPRINT_KEYS.items():
        fp[sec].update({k: cfg[sec][k] for k in keys if cfg[sec].get(k) is not None})
    return fp

def collection_name(cfg: dict) -> str:
    """지문의 SHA-1 해시 앞 8자리를 붙인 컬렉션 이름을 만든다. 예: rag_1a2b3c4d

    sort_keys=True로 직렬화해 키 순서가 달라도 같은 설정이면 같은 이름이 나온다.
    """
    fp = json.dumps(index_fingerprint(cfg), sort_keys=True, ensure_ascii=False)
    return f"{cfg['vectordb'].get('collection_prefix', 'rag')}_{hashlib.sha1(fp.encode()).hexdigest()[:8]}"

def _sanitize(meta: dict) -> dict:
    """Chroma 메타데이터는 str/int/float/bool만 허용한다.

    list·dict·None 값은 경고 없이 버려지므로, 검색 후 필요한 메타데이터는 스칼라 값으로 넣어야 한다.
    """
    return {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))}


class VectorStore:
    """설정 지문별 Chroma 컬렉션 하나를 다루는 저장소.

    - 쓰기: sync()로 증분 색인(바뀐 청크만 임베딩, 사라진 청크 삭제)
    - 읽기: similarity_search()로 벡터 검색, all_documents()로 전체 조회(BM25 코퍼스 등)
    - 관리: list_indexes(), drop()으로 디스크에 남은 컬렉션 정리
    """

    def __init__(self, cfg: dict, embeddings: Embeddings | None = None):
        # chromadb는 무거우므로 실제로 저장소를 만들 때만 불러온다.
        import chromadb

        self.cfg = cfg
        self.persist_dir = Path(cfg["vectordb"]["persist_directory"])
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        # 디스크에 영구 저장되는 클라이언트. 프로세스를 다시 띄워도 색인이 유지된다.
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        # 현재 설정에 대응하는 컬렉션 이름(활성 인덱스)
        self.name = collection_name(cfg)
        # 색인·검색에 쓰는 임베딩 모델. 목록 조회·삭제만 할 때는 None이어도 된다.
        self.embeddings = embeddings

    # --------------------------------------------------------------- collection
    def exists(self) -> bool:
        """현재 설정의 컬렉션이 이미 만들어져 있는지 확인한다.

        chromadb 버전에 따라 list_collections()가 객체 또는 이름 문자열을 돌려주므로 둘 다 처리한다.
        """
        return self.name in [c.name if hasattr(c, "name") else c for c in self.client.list_collections()]

    def _collection(self, create: bool = False):
        """현재 설정의 컬렉션을 가져온다.

        create=True(색인할 때)면 없을 경우 새로 만든다. 이때
        - hnsw:space=cosine: 코사인 거리로 검색하도록 지정 (생성 후에는 바꿀 수 없음)
        - fingerprint: 어떤 설정으로 만든 인덱스인지 list_indexes()에서 보여주기 위해 기록
        create=False(검색할 때)면 컬렉션이 없을 때 chromadb가 예외를 낸다.
        """
        if create:
            fp = json.dumps(index_fingerprint(self.cfg), ensure_ascii=False, sort_keys=True)
            return self.client.get_or_create_collection(
                self.name, metadata={"hnsw:space": "cosine", "fingerprint": fp},
            )
        return self.client.get_collection(self.name)

    def count(self) -> int:
        """현재 컬렉션의 청크 수. 아직 색인하지 않았으면 0."""
        return self._collection().count() if self.exists() else 0

    def list_indexes(self) -> list[dict]:
        """디스크에 있는 모든 컬렉션의 이름·청크 수·활성 여부·지문을 반환한다 (`index list` 명령용)."""
        out = []
        for c in self.client.list_collections():
            col = self.client.get_collection(c.name if hasattr(c, "name") else c)
            out.append({"name": col.name, "count": col.count(), "active": col.name == self.name,
                        "fingerprint": (col.metadata or {}).get("fingerprint")})
        return out

    def drop(self, name: str) -> None:
        """이름으로 컬렉션을 통째로 삭제한다 (`index drop` 명령용). 되돌릴 수 없다."""
        self.client.delete_collection(name)

    # -------------------------------------------------------------------- write
    def sync(self, chunks: list[Document], sources: list[str], batch_size: int = 64) -> dict:
        """컬렉션 내용을 이번 청크 목록과 같게 맞춘다 (증분 색인).

        1. 기존 ID와 비교해 새로 생긴 청크만 임베딩·저장한다. 내용이 같은 청크는 ID가 같으므로 건너뛴다.
        2. 이번 청크 목록에 없는 기존 청크(바뀐 조문의 옛 버전, 지워진 파일)를 삭제한다.

        주의: 삭제는 출처(source)와 관계없이 "이번 chunks에 없는 모든 ID"가 대상이다.
        따라서 chunks에는 항상 전체 문서의 청크를 넘겨야 하며, 일부 파일만 넘기면 나머지 파일의 청크가 지워진다.
        sources는 결과 통계의 파일 수로만 쓰인다.

        반환: 컬렉션 이름, 추가·유지·삭제 개수 등 색인 결과 통계
        """
        if self.embeddings is None:
            raise RuntimeError("색인에는 임베딩 모델이 필요합니다")
        col = self._collection(create=True)
        # 기존에 저장된 청크 ID 전체 (본문은 필요 없으므로 메타데이터만 요청)
        existing = col.get(include=["metadatas"])
        existing_ids = set(existing["ids"])
        new_ids = [c.metadata["chunk_id"] for c in chunks]
        # ID가 겹치면 upsert 시 한 청크가 다른 청크를 덮어쓰므로 미리 막는다.
        if len(set(new_ids)) != len(new_ids):
            raise ValueError("청크 ID 중복이 있습니다 (chunker 버그)")

        to_add = [c for c in chunks if c.metadata["chunk_id"] not in existing_ids]  # 새로 임베딩할 청크
        stale = sorted(existing_ids - set(new_ids))  # 더 이상 존재하지 않는 청크

        # 임베딩은 Chroma 내장 함수가 아니라 프로젝트 임베딩 모델로 직접 계산해 벡터째 넣는다.
        # 메모리와 모델 호출 부담을 줄이기 위해 batch_size 단위로 나눠 처리한다.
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
        # 삭제는 임베딩이 필요 없으므로 더 큰 단위(500개)로 나눠 지운다.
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
        """컬렉션의 청크를 벡터 없이 모두 Document로 반환한다.

        where: Chroma 메타데이터 필터 (예: {"source": "법.md"}). None이면 전체.
        BM25 같은 키워드 검색의 코퍼스를 만들거나 평가 스크립트에서 전체 청크를 볼 때 쓴다.
        """
        res = self._collection().get(where=where, include=["documents", "metadatas"])
        return [Document(page_content=d, metadata=m, id=i)
                for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]

    def similarity_search(self, query: str, k: int, where: dict | None = None) -> list[tuple[Document, float]]:
        """질의와 가까운 청크 k개를 (Document, 코사인 유사도) 목록으로 반환한다. 유사도 높은 순.

        - 질의는 embed_query()로 임베딩한다 (모델에 따라 질의용 접두어가 붙음).
        - Chroma는 코사인 "거리"(0=같음)를 주므로 1 - 거리로 바꿔 "유사도"(1=같음)로 반환한다.
        - k가 저장된 청크 수보다 크면 Chroma가 경고를 내므로 min(k, n)으로 줄인다.
        """
        if self.embeddings is None:
            raise RuntimeError("벡터 검색에는 임베딩 모델이 필요합니다")
        col = self._collection()
        n = col.count()
        if n == 0:
            return []
        res = col.query(query_embeddings=[self.embeddings.embed_query(query)], n_results=min(k, n),
                        where=where, include=["documents", "metadatas", "distances"])
        # query()는 질의 여러 개를 받을 수 있어 결과가 [질의별 목록] 형태이므로 [0]으로 첫 질의 결과를 꺼낸다.
        return [(Document(page_content=d, metadata=m, id=i), 1.0 - float(dist))
                for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]
