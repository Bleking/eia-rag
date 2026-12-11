"""
문서·질의 임베딩.

제공자는 config.yaml의 embedding.provider 로 고른다.
- huggingface: sentence-transformers로 로컬 모델 실행 (예: BAAI/bge-m3, nlpai-lab/KoE5)
- openai:      langchain-openai `OpenAIEmbeddings` (환경 변수 OPENAI_API_KEY, 예: text-embedding-3-small)

E5 계열(KoE5 등)은 문서에 "passage: ", 질의에 "query: " 접두어를 붙여야 한다.
`embed_documents`와 `embed_query`가 각각 다른 접두어를 적용하므로 색인과 검색에 같은 객체를 쓰면 된다.
"""

from __future__ import annotations
import logging
import os
from langchain_core.embeddings import Embeddings
from src.utils.config import resolve_device

logger = logging.getLogger(__name__)


class EmbeddingConfigError(RuntimeError):
    pass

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
        logger.info("임베딩 차원=%d, 최대 시퀀스 길이=%d", self.dimension, self.model.max_seq_length)

    @property
    def dimension(self) -> int:  # 임베딩 차원 (벡터 길이)
        # FAISS(IndexFlatIP(dim)), Qdrant, Milvus, pgvector 등 인덱스나 컬렉션을 만들 때 차원 지정이 필요한 Vector DB에 필요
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


def _build_openai(e: dict) -> Embeddings:  # OpenAI 임베딩 API.
    """
    - 반환 벡터는 이미 길이 1로 정규화되어 있어 normalize 설정은 쓰지 않는다.
    - 접두어 없이 학습된 모델이라 query_prefix/passage_prefix는 쓰지 않는다.
    - device, batch_size(로컬 GPU용)도 쓰지 않는다. 요청당 묶는 개수는 request_batch_size로 정한다.
    - 입력 한도는 8,191토큰. 넘는 텍스트는 langchain-openai가 나눠 임베딩한 뒤 평균을 낸다.
    """
    if not os.environ.get("OPENAI_API_KEY"):
        raise EmbeddingConfigError("OPENAI_API_KEY 환경 변수가 없습니다. .env.example을 참고해 .env에 설정하세요.")
    if e.get("query_prefix") or e.get("passage_prefix"):
        logger.warning("openai 임베딩은 접두어를 쓰지 않습니다. query_prefix/passage_prefix를 비워 두세요.")

    from langchain_openai import OpenAIEmbeddings

    kwargs = {}
    if e.get("dimensions"):  # text-embedding-3 계열만 지원 (줄이면 저장 공간↓, 정확도 약간↓)
        kwargs["dimensions"] = int(e["dimensions"])
    if e.get("request_batch_size"):
        kwargs["chunk_size"] = int(e["request_batch_size"])

    logger.info("임베딩: openai/%s%s", e["model"], f" (dimensions={kwargs['dimensions']})" if "dimensions" in kwargs else "")
    return OpenAIEmbeddings(model=e["model"], max_retries=int(e.get("max_retries", 3)), **kwargs)


def build_embedder(cfg: dict) -> Embeddings:
    e = cfg["embedding"]
    provider = e.get("provider", "huggingface")

    if provider == "openai":
        return _build_openai(e)

    if provider != "huggingface":
        raise EmbeddingConfigError(f"지원하지 않는 임베딩 제공자: {provider} (huggingface | openai)")

    return LoadEmbeddingModel(
        model_name=e["model"],
        query_prefix=e.get("query_prefix", ""), passage_prefix=e.get("passage_prefix", ""),  # E5 계열 임베딩 모델용
        device=e.get("device", "auto"), batch_size=int(e.get("batch_size", 16)), normalize=e.get("normalize", True),
    )
