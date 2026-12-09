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


class PrefixedSentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str, query_prefix: str = "", passage_prefix: str = "",
                 device: str = "auto", batch_size: int = 16, normalize: bool = True):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = batch_size
        self.normalize = normalize
        self.device = resolve_device(device)

        kwargs = {"torch_dtype": "float16"} if self.device == "cuda" else {}
        logger.info("임베딩 모델 로드: %s (device=%s)", model_name, self.device)

        self.model = SentenceTransformer(model_name, device=self.device, model_kwargs=kwargs)

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=self.normalize,
            show_progress_bar=len(texts) > 64, convert_to_numpy=True,
        )
        return vectors.astype("float32").tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode([self.passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self.query_prefix + text])[0]


def build_embedder(cfg: dict) -> Embeddings:
    e = cfg["embedding"]
    if e.get("provider", "huggingface") != "huggingface":
        raise ValueError(f"지원하지 않는 임베딩 제공자: {e.get('provider')}")
    
    return PrefixedSentenceTransformerEmbeddings(
        model_name=e["model"], query_prefix=e.get("query_prefix", ""), passage_prefix=e.get("passage_prefix", ""),
        device=e.get("device", "auto"), batch_size=int(e.get("batch_size", 16)), normalize=e.get("normalize", True),
    )
