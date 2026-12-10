"""참조 조문 확장.

법령 조문은 정의·조건·예외를 다른 조문에 맡기는 경우가 많다 (예: 제40조 "제41조에 따른 피보험 단위기간",
"제58조에 따른 수급자격의 제한 사유"). 이런 조문은 질문과 표현이 달라 유사도 검색·재정렬에서 밀리기 쉽다.
최종 검색 결과 조문 본문에서 같은 법의 "제N조" 참조를 찾아, 참조된 조문을 문맥에 덧붙인다.

- 다른 법률 참조(「형법」 제N조 등)와 부칙 조문은 대상에서 뺀다.
- 이미 결과에 있는 조문, 자기 자신은 덧붙이지 않는다.
- 참조 조문이 많으면 리랭커 점수 순으로 max_refs개까지만 넣는다 (리랭커가 없으면 등장 순서).
- 조문이 여러 조각(law_article 전략)이면 고른 조문의 조각을 모두 넣는다.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

REF_RE = re.compile(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
# 「법률명」 뒤에 이어지는 조문 번호 나열(제2조제1항 및 제3조 …)은 다른 법률 참조로 본다
_EXTERNAL_GAP_RE = re.compile(r"[\s제조의항호목및또는ㆍ·,\d부터까지]*")
_ARTICLE_KEY_RE = re.compile(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")


def _key(num: str, sub: str | None) -> str:
    return f"제{int(num)}조" + (f"의{int(sub)}" if sub else "")


def article_key(meta: dict) -> str | None:
    """메타데이터의 article("제40조(구직급여의수급요건)")에서 "제40조"를 뽑는다. 부칙 조문은 None."""
    if str(meta.get("chapter") or "").startswith("부칙"):
        return None
    m = _ARTICLE_KEY_RE.match(str(meta.get("article") or ""))
    return _key(m.group(1), m.group(2)) if m else None


def extract_refs(text: str) -> list[str]:
    """본문에서 같은 법의 조문 참조를 등장 순서대로 (중복 없이) 돌려준다."""
    refs: list[str] = []
    for m in REF_RE.finditer(text):
        close = text.rfind("」", 0, m.start())
        if close != -1 and _EXTERNAL_GAP_RE.fullmatch(text[close + 1:m.start()]):
            continue  # 「근로기준법」 제2조 …
        key = _key(m.group(1), m.group(2))
        if key not in refs:
            refs.append(key)
    return refs


ScoreFn = Callable[[str, list[Document]], list[float]]


class RefExpander:
    def __init__(self, cfg: dict):
        c = (cfg.get("retrieval") or {}).get("ref_expansion") or {}
        self.enabled = bool(c.get("enabled", False))
        self.max_refs = int(c.get("max_refs", 3))
        self.min_score = float(c.get("min_score") or 0)

    def expand(self, query: str, hits_docs: list[Document], corpus: list[Document],
               score_fn: ScoreFn | None) -> list[tuple[list[Document], str, float | None]]:
        """덧붙일 조문 목록: [(조문의 조각들, 참조한 조문 키, 점수)]."""
        if not self.enabled or self.max_refs <= 0 or not hits_docs:
            return []
        by_article: dict[tuple[str, str], list[Document]] = {}
        for d in corpus:
            k = article_key(d.metadata)
            if k:
                by_article.setdefault((d.metadata.get("source"), k), []).append(d)

        present = {(d.metadata.get("source"), article_key(d.metadata)) for d in hits_docs}
        wanted: dict[tuple[str, str], str] = {}  # (source, 조) -> 참조한 조문
        for d in hits_docs:
            src, own = d.metadata.get("source"), article_key(d.metadata)
            body = d.page_content.split("\n", 1)[1] if d.page_content.startswith("[") else d.page_content
            for ref in extract_refs(body):
                key = (src, ref)
                if ref == own or key in present or key in wanted or key not in by_article:
                    continue
                wanted[key] = own or "?"
        if not wanted:
            return []

        groups = [sorted(by_article[k], key=lambda d: d.metadata.get("part", 1)) for k in wanted]
        if score_fn is not None:
            flat = [d for g in groups for d in g]
            scores = iter(score_fn(query, flat))
            group_scores = [max(next(scores) for _ in g) for g in groups]
        else:
            group_scores = [None] * len(groups)
        order = list(range(len(groups)))
        if score_fn is not None:
            order.sort(key=lambda i: group_scores[i], reverse=True)

        out = []
        for i in order:
            s = group_scores[i]
            if s is not None and s < self.min_score:
                continue
            out.append((groups[i], list(wanted.values())[i], s))
            if len(out) >= self.max_refs:
                break
        logger.info("참조 조문 확장: 후보 %s → 추가 %s",
                    [k[1] for k in wanted],
                    [(article_key(g[0].metadata), f, round(s, 4) if s is not None else None) for g, f, s in out])
        return out
