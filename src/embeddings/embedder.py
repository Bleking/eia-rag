"""
문서·질의 임베딩.

KoE5(nlpai-lab/KoE5)는 E5 계열이라 문서에는 "passage: ", 질의에는 "query: " 접두어를 붙여야 한다.
`embed_documents`와 `embed_query`가 각각 다른 접두어를 적용하므로 색인과 검색에 같은 객체를 쓰면 된다.
"""

from __future__ import annotations
import logging
from langchain_core.embeddings import Embeddings
from src.utils.config import resolve_device

logger = logging.getLogger(__name__)


class LoadEmbeddingModel(Embeddings):
    # 임베딩 모델 불러오기
    def __init__(self, model_name: str, query_prefix: str = "", passage_prefix: str = "", device: str = "auto", batch_size: int = 16, normalize: bool = True):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name  # 임베딩 모델 명
        self.batch_size = batch_size  # 배치 크기
        self.normalize = normalize  # 정규화 할지 말지 (벡터 길이를 1로 맞출지 말지)
        self.device = resolve_device(device)

        # E5 계열(KoE5 등) 임베딩 모델용 #
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        # E5 계열(KoE5 등) 임베딩 모델용 #

        kwargs = {"torch_dtype": "float16"} if self.device == "cuda" else {}
        logger.info("임베딩 모델 로드: %s (device=%s)", model_name, self.device)

        self.model = SentenceTransformer(model_name, device=self.device, model_kwargs=kwargs)

    @property
    def dimension(self) -> int:  # 임베딩 차원 (벡터 길이)
        # FAISS(IndexFlatIP(dim)), Qdrant, Milvus, pgvector 등 인덱스나 컬렉션을 만들 때 차원 지정이 필요한 Vector DB에 필요
        logger.info("임베딩 차원=%d, 최대 시퀀스 길이=%d", self.dimension, self.model.max_seq_length)
        return int(self.model.get_sentence_embedding_dimension())

    def _encode(self, texts: list[str]) -> list[list[float]]:  # 임베딩 모델 실행
        vectors = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=self.normalize,
            show_progress_bar=len(texts) > 64, convert_to_numpy=True,
        )
        return vectors.astype("float32").tolist()

    # 문서와 질의 구분하기 (E5 계열 임베딩 모델용) #
    def embed_documents(self, texts: list[str]) -> list[list[float]]:  # 각 텍스트 앞에 passage_prefix를 붙여 인코딩
        return self._encode([self.passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:  #  질의 앞에 query_prefix를 붙여 인코딩하고 첫 벡터를 반환
        return self._encode([self.query_prefix + text])[0]
    # 문서와 질의 구분하기 (E5 계열 임베딩 모델용) #


def build_embedder(cfg: dict) -> Embeddings:
    e = cfg["embedding"]
    if e.get("provider", "huggingface") != "huggingface":
        raise ValueError(f"지원하지 않는 임베딩 제공자: {e.get('provider')}")
    
    return LoadEmbeddingModel(
        model_name=e["model"], 
        query_prefix=e.get("query_prefix", ""), passage_prefix=e.get("passage_prefix", ""),  # E5 계열 임베딩 모델용
        device=e.get("device", "auto"), batch_size=int(e.get("batch_size", 16)), normalize=e.get("normalize", True),
    )
