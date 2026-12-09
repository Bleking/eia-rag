"""테스트 전용 대역. 실제 모델 호출 성공과 구별하기 위해 테스트에서만 사용한다."""
from __future__ import annotations

import hashlib
import math

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import Field


class HashEmbeddings(Embeddings):
    """문자 bigram 해싱 임베딩 (결정적, 모델 다운로드 불필요)."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.calls = 0

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        t = "".join(text.split())
        for i in range(len(t) - 1):
            h = int(hashlib.md5(t[i:i + 2].encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        self.calls += len(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class RecordingChatModel(FakeListChatModel):
    """정해진 응답을 돌려주고 받은 프롬프트를 기록한다."""

    received: list = Field(default_factory=list)

    def invoke(self, input, config=None, **kwargs):  # noqa: A002
        self.received.append(input)
        return super().invoke(input, config, **kwargs)


class ExplodingChatModel(FakeListChatModel):
    """호출되면 안 되는 상황 검증용."""

    def invoke(self, input, config=None, **kwargs):  # noqa: A002
        raise AssertionError("LLM이 호출되면 안 됩니다")
