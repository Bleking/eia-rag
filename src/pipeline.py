"""모듈 조립: 색인(ingest) · 검색(retrieve) · 질의응답(ask).

모델(임베딩·리랭커·LLM)은 처음 필요할 때 로드한다. 테스트에서는 생성자 인자로 대역을 주입할 수 있다.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from src.chunking.chunker import Chunker
from src.embeddings.embedder import build_embedder
from src.ingestion.loader import DocumentLoader
from src.llm.llm_client import build_llm, response_text
from src.prompts.prompt_templates import (
    INSUFFICIENT_EVIDENCE, QUERY_REWRITE_PROMPT, build_prompt, detect_language, format_context, source_label,
)
from src.retrieval.ref_expander import RefExpander, article_key
from src.retrieval.reranker import Reranker, build_reranker
from src.retrieval.retriever import Hit, Retriever
from src.vectordb.vector_store import VectorStore

logger = logging.getLogger(__name__)

_UNSET = object()


def _short(text: str, limit: int = 80) -> str:
    """로그용으로 한 줄로 줄인 질문."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def _last_question(history: str) -> str:
    """이전 대화(JSONL, 시간순)에서 직전 질문을 꺼낸다."""
    for line in reversed(history.splitlines()):
        try:
            return str(json.loads(line).get("question") or "")
        except (ValueError, AttributeError):
            continue
    return ""


class IndexNotReadyError(RuntimeError):
    pass


@dataclass
class RetrievalResult:
    query: str
    hits: list[Hit]
    reranked: bool
    insufficient: bool = False
    reason: str = ""


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[dict]
    insufficient: bool
    llm_called: bool
    retrieval: RetrievalResult | None = field(default=None, repr=False)


def hit_to_source(index: int, hit: Hit, cited: bool | None = None) -> dict:
    m = hit.doc.metadata
    out = {
        "index": index, "label": source_label(m), "source": m.get("source"), "chunk_id": m.get("chunk_id"),
        "page": m.get("page"), "page_end": m.get("page_end"), "chapter": m.get("chapter") or None,
        "section": m.get("section") or None, "article": m.get("article") or None,
        "scores": {k: round(v, 6) for k, v in hit.scores.items()},
    }
    if hit.ref_from:
        out["ref_from"] = hit.ref_from
    if cited is not None:
        out["cited"] = cited
    return out


class RAGPipeline:
    def __init__(self, cfg: dict, embedder: Embeddings | None = None, reranker: Reranker | None | object = _UNSET,
                 llm: BaseChatModel | None = None):
        self.cfg = cfg
        self._embedder = embedder
        self._reranker = reranker
        self._llm = llm
        self.store = VectorStore(cfg, embeddings=embedder)
        self.retriever = Retriever(cfg, self.store)
        self.ref_expander = RefExpander(cfg)
        self.prompt = build_prompt()

    # ------------------------------------------------------------ lazy models
    @property
    def embedder(self) -> Embeddings:
        if self._embedder is None:
            self._embedder = build_embedder(self.cfg)
        self.store.embeddings = self._embedder
        return self._embedder

    @property
    def reranker(self) -> Reranker | None:
        if self._reranker is _UNSET:
            self._reranker = build_reranker(self.cfg)
        return self._reranker

    @property
    def llm(self) -> BaseChatModel:
        if self._llm is None:
            self._llm = build_llm(self.cfg)
        return self._llm

    # ------------------------------------------------------------------ ingest
    def ingest(self) -> dict:
        load = DocumentLoader(self.cfg).load()
        if not load.documents and not load.skipped:
            logger.warning("색인할 문서가 없습니다: %s", self.cfg["documents"]["path"])
        chunks = Chunker(self.cfg).split(load.documents)
        self.embedder  # noqa: B018 - 모델 로드
        stats = self.store.sync(chunks, sources=load.loaded_files)
        stats["loaded_files"] = load.loaded_files
        stats["skipped_files"] = [{"file": f, "reason": r} for f, r in load.skipped]
        return stats

    # ---------------------------------------------------------------- retrieve
    def _ensure_index(self) -> None:
        if self.store.count() == 0:
            raise IndexNotReadyError(
                f"인덱스가 없거나 비어 있습니다 (컬렉션 {self.store.name}). 먼저 `python main.py ingest`를 실행하세요."
            )

    def retrieve(self, query: str, where: dict | None = None) -> RetrievalResult:
        self._ensure_index()
        r = self.cfg["retrieval"]
        final_k = int(r.get("final_k", 4))
        if self.retriever.mode != "bm25":
            self.embedder  # noqa: B018
        reranker = self.reranker
        candidate_k = int(r.get("candidate_k", 12)) if reranker else final_k
        hits = self.retriever.retrieve(query, candidate_k, where=where)
        if not hits:
            return RetrievalResult(query, [], bool(reranker), True, "검색 결과 없음")

        if reranker is None:
            return RetrievalResult(query, self._expand_refs(query, hits[:final_k], where, None), False)

        ranked = reranker.rerank(query, [h.doc for h in hits], final_k)
        by_id = {h.chunk_id: h for h in hits}
        final = []
        for doc, score in ranked:
            hit = by_id[doc.metadata["chunk_id"]]
            hit.scores["rerank_score"] = score
            final.append(hit)
        logger.info("재정렬: %d → %d %s", len(hits), len(final),
                    [(h.chunk_id, round(h.scores["rerank_score"], 4)) for h in final])
        min_score = float(self.cfg.get("reranker", {}).get("min_score") or 0)
        if min_score and final[0].scores["rerank_score"] < min_score:
            return RetrievalResult(query, final, True, True,
                                   f"최고 재정렬 점수 {final[0].scores['rerank_score']:.4f} < {min_score}")
        return RetrievalResult(query, self._expand_refs(query, final, where, reranker), True)

    def _expand_refs(self, query: str, hits: list[Hit], where: dict | None, reranker: Reranker | None) -> list[Hit]:
        """최종 결과 조문이 참조하는 같은 법 조문을 덧붙인다 (retrieval.ref_expansion).

        참조 조문은 맨 뒤가 아니라 그 조문을 참조한 조문 바로 뒤에 놓는다. LLM이 둘을 함께 읽도록 하기 위함이다.
        """
        if not self.ref_expander.enabled or not hits:
            return hits
        where = where if where is not None else self.retriever.default_filter
        corpus = [d for d in self.retriever.corpus() if not where or all(d.metadata.get(k) == v for k, v in where.items())]
        score_fn = getattr(reranker, "score", None)
        added = self.ref_expander.expand(query, [h.doc for h in hits], corpus, score_fn)
        children: dict[str, list[Hit]] = {}
        for docs, ref_from, score in added:  # added는 점수 순
            scores = {"rerank_score": score} if score is not None else {}
            children.setdefault(ref_from, []).extend(Hit(d, dict(scores), ref_from=ref_from) for d in docs)
        last = {article_key(h.doc.metadata): i for i, h in enumerate(hits)}  # 여러 조각이면 마지막 조각 뒤
        out: list[Hit] = []
        for i, h in enumerate(hits):
            out.append(h)
            key = article_key(h.doc.metadata)
            if key in children and last[key] == i:
                out.extend(children.pop(key))
        for rest in children.values():  # 참조한 조문을 찾지 못한 경우 (예상 밖) 맨 뒤
            out.extend(rest)
        return out

    # --------------------------------------------------------------------- ask
    def ask(self, question: str, where: dict | None = None, *, history: str = "") -> Answer:
        search_query = question
        if history:
            self._ensure_index()
            rewrite_messages = QUERY_REWRITE_PROMPT.format_messages(history=history, question=question)
            search_query = response_text(self.llm.invoke(rewrite_messages)) or question
            rewritten = (f"'{_short(search_query)}'" if search_query.strip() != question.strip()
                         else "(재작성 없음: 현재 질문 그대로)")
            logger.info("후속 질문: '%s' → '%s' | 검색 질의: %s",
                        _short(_last_question(history)), _short(question), rewritten)
        result = self.retrieve(search_query, where=where)
        lang = detect_language(question)
        if result.insufficient:
            logger.info("근거 부족으로 LLM 호출 생략: %s", result.reason)
            return Answer(question, INSUFFICIENT_EVIDENCE[lang], [], True, False, result)

        docs = [h.doc for h in result.hits]
        context = format_context(docs, [h.ref_from for h in result.hits])
        messages = self.prompt.format_messages(
            context=context, question=question,
            conversation_context=f"이전 대화(JSONL):\n{history}\n\n" if history else "",
        )
        text = response_text(self.llm.invoke(messages))
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
        sources = [hit_to_source(i, h, cited=i in cited) for i, h in enumerate(result.hits, 1)]
        insufficient = any(msg in text for msg in INSUFFICIENT_EVIDENCE.values()) and not cited
        invalid = sorted(n for n in cited if n < 1 or n > len(docs))
        if invalid:
            logger.warning("답변에 존재하지 않는 출처 번호: %s", invalid)
        logger.info("답변 생성 완료: 인용 %s, 근거부족=%s", sorted(cited), insufficient)
        return Answer(question, text, sources, insufficient, True, result)
