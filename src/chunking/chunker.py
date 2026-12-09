"""
청킹과 청크 ID 생성.

입력: loader가 만든 페이지/문서 단위 `Document` 목록
출력: 청크 `Document` 목록. 원본 메타데이터(source, file_hash, doc_type)를 보존하고 다음을 추가한다.
    chunk_id     고정 ID (source + 위치 키 + 본문 해시) → 같은 자료는 같은 ID, 바뀐 조문은 새 ID
    chunk_index  파일 안에서의 순번
    page, page_end   청크가 걸친 페이지 (PDF)
    chapter, section, article   법령 구조 (장·절·조), 일반 문서는 section(제목)

전략
- law_article: "제N조(제목)" 줄을 경계로 조문 단위로 나눈다. 장·절 제목은 메타데이터와
  본문 머리(breadcrumb)로 붙인다. chunk_size를 넘는 조문만 항(①②…)·줄바꿈 우선 재귀 분할한다.
- law_article_full: law_article과 같되 조문을 길이 때문에 나누지 않는다 (조 하나 = 청크 하나).
  긴 입력을 받는 임베딩 모델(BGE-M3 등)용. chunk_size/chunk_overlap은 법령 외 문서에만 적용된다.
- recursive: 제목 → 문단 → 줄바꿈 → 문장 순서의 재귀 분할. Markdown은 제목 구조를 section으로 보존.
"""
from __future__ import annotations

import hashlib
import logging
import re
from collections import defaultdict

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

ARTICLE_RE = re.compile(r"^제\d+조(?:의\d+)?\s*(?:\(|삭제)")
CHAPTER_RE = re.compile(r"^(?:제\d+장(?:의\d+)?\s+[가-힣A-Za-z]|부\s*칙)")
SECTION_RE = re.compile(r"^제\d+절(?:의\d+)?\s+[가-힣A-Za-z]")
ARTICLE_TITLE_RE = re.compile(r"^(제\d+조(?:의\d+)?(?:\s*\([^)]*\))?)")

LAW_SEPARATORS = ["\n\n", "\n(?=[①-⑳])", "\n(?=\\d+\\. )", "\n", "(?<=다\\.) ", " ", ""]
TEXT_SEPARATORS = ["\n\n", "\n", "(?<=[.!?。다])\\s", " ", ""]


def make_chunk_id(source: str, key: str, text: str) -> str:
    digest = hashlib.sha1(f"{source}\x1f{key}\x1f{text}".encode("utf-8")).hexdigest()[:16]
    return f"{source}::{key}::{digest}"


class Chunker:
    def __init__(self, cfg: dict):
        c = cfg["chunking"]
        self.strategy = c.get("strategy", "law_article")
        self.chunk_size = int(c.get("chunk_size", 800))
        self.chunk_overlap = int(c.get("chunk_overlap", 120))
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap,
            separators=TEXT_SEPARATORS, is_separator_regex=True, keep_separator="start",
        )

    # ------------------------------------------------------------------ public
    def split(self, documents: list[Document]) -> list[Document]:
        by_source: dict[str, list[Document]] = defaultdict(list)
        for doc in documents:
            by_source[doc.metadata["source"]].append(doc)

        chunks: list[Document] = []
        for source, docs in by_source.items():
            docs.sort(key=lambda d: d.metadata.get("page", 0))
            text, page_starts = self._join_pages(docs)
            use_law = self.strategy in ("law_article", "law_article_full") and self._count_articles(text) >= 2
            if use_law:
                file_chunks = self._split_law(text, page_starts, docs[0].metadata)
            elif docs[0].metadata.get("doc_type") == "markdown":
                file_chunks = self._split_markdown(text, docs[0].metadata)
            else:
                file_chunks = self._split_recursive(text, page_starts, docs[0].metadata)
            self._assign_ids(source, file_chunks)
            logger.info("청킹: %s → %d개 (%s)", source, len(file_chunks), self.strategy if use_law else "recursive")
            chunks.extend(file_chunks)
        return chunks

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _join_pages(docs: list[Document]) -> tuple[str, list[tuple[int, int | None]]]:
        parts, starts, offset = [], [], 0
        for d in docs:
            starts.append((offset, d.metadata.get("page")))
            parts.append(d.page_content)
            offset += len(d.page_content) + 1
        return "\n".join(parts), starts

    @staticmethod
    def _page_at(page_starts: list[tuple[int, int | None]], offset: int) -> int | None:
        page = None
        for start, p in page_starts:
            if start > offset:
                break
            page = p
        return page

    @staticmethod
    def _count_articles(text: str) -> int:
        return sum(1 for line in text.splitlines() if ARTICLE_RE.match(line))

    @staticmethod
    def _base_meta(meta: dict) -> dict:
        return {k: meta[k] for k in ("source", "file_hash", "doc_type", "total_pages") if k in meta}

    def _split_law(self, text: str, page_starts, meta: dict) -> list[Document]:
        # 경계 줄 찾기: (offset, kind, line)
        boundaries = []
        offset = 0
        for line in text.split("\n"):
            if ARTICLE_RE.match(line):
                boundaries.append((offset, "article", line))
            elif CHAPTER_RE.match(line):
                boundaries.append((offset, "chapter", line))
            elif SECTION_RE.match(line):
                boundaries.append((offset, "section", line))
            offset += len(line) + 1

        chunks: list[Document] = []
        chapter = section = ""
        # 첫 경계 이전(법령명, 시행일 등)은 머리말 청크로 둔다
        first = boundaries[0][0] if boundaries else len(text)
        preamble = text[:first].strip()
        if preamble:
            chunks.extend(self._law_chunks(preamble, "머리말", "", "", "", 0, first, page_starts, meta))

        for i, (start, kind, line) in enumerate(boundaries):
            end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
            if kind == "chapter":
                chapter, section = line.strip(), ""
                continue
            if kind == "section":
                section = line.strip()
                continue
            body = text[start:end].strip()
            m = ARTICLE_TITLE_RE.match(body)
            article = re.sub(r"\s+", "", m.group(1)) if m else line.strip()[:20]
            chunks.extend(self._law_chunks(body, article, article, chapter, section, start, end, page_starts, meta))
        return chunks

    def _law_chunks(self, body, key, article, chapter, section, start, end, page_starts, meta) -> list[Document]:
        breadcrumb = " > ".join(x for x in (chapter, section) if x)
        header_len = (len(breadcrumb) + 3 if breadcrumb else 0) + (len(article) + 6 if article else 0)
        whole_article = self.strategy == "law_article_full"  # 조 하나 = 청크 하나 (길어도 나누지 않음)
        if whole_article or len(body) + header_len - (len(article) + 6 if article else 0) <= self.chunk_size:
            pieces = [body]
        else:  # 머리(breadcrumb, "(계속)")를 붙여도 chunk_size를 넘지 않도록 본문 예산을 줄여 분할
            budget = max(self.chunk_size - header_len, self.chunk_size // 2)
            pieces = RecursiveCharacterTextSplitter(
                chunk_size=budget, chunk_overlap=min(self.chunk_overlap, budget // 4),
                separators=LAW_SEPARATORS, is_separator_regex=True, keep_separator="start",
            ).split_text(body)
        docs = []
        for n, piece in enumerate(pieces):
            piece = piece.strip()
            if n > 0 and article:  # 분할된 뒷부분에도 조문 제목을 붙여 검색·인용이 가능하게 한다
                piece = f"{article} (계속)\n{piece}"
            content = f"[{breadcrumb}]\n{piece}" if breadcrumb else piece
            md = self._base_meta(meta) | {
                "chapter": chapter, "section": section, "article": article,
                "part": n + 1, "parts": len(pieces), "_key": key if len(pieces) == 1 else f"{key}#{n + 1}",
            }
            p0, p1 = self._page_at(page_starts, start), self._page_at(page_starts, max(start, end - 2))
            if p0 is not None:
                md["page"], md["page_end"] = p0, p1
            docs.append(Document(page_content=content, metadata=md))
        return docs

    def _split_recursive(self, text: str, page_starts, meta: dict) -> list[Document]:
        docs, search_from = [], 0
        for n, piece in enumerate(self.text_splitter.split_text(text)):
            pos = text.find(piece[:50], search_from)
            pos = pos if pos >= 0 else search_from
            search_from = pos + 1
            md = self._base_meta(meta) | {"section": "", "_key": f"c{n:04d}"}
            page = self._page_at(page_starts, pos)
            if page is not None:
                md["page"] = page
                md["page_end"] = self._page_at(page_starts, pos + len(piece) - 1)
            docs.append(Document(page_content=piece.strip(), metadata=md))
        return docs

    def _split_markdown(self, text: str, meta: dict) -> list[Document]:
        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False,
        )
        docs, n = [], 0
        for section_doc in header_splitter.split_text(text):
            section = " > ".join(section_doc.metadata[h] for h in ("h1", "h2", "h3") if h in section_doc.metadata)
            for piece in self.text_splitter.split_text(section_doc.page_content):
                md = self._base_meta(meta) | {"section": section, "_key": f"c{n:04d}"}
                docs.append(Document(page_content=piece.strip(), metadata=md))
                n += 1
        return docs

    @staticmethod
    def _assign_ids(source: str, chunks: list[Document]) -> None:
        seen: dict[str, int] = defaultdict(int)
        for idx, doc in enumerate(chunks):
            key = doc.metadata.pop("_key")
            seen[key] += 1
            if seen[key] > 1:  # 같은 조문 번호가 두 번 나오는 경우(부칙 등) 구분
                key = f"{key}~{seen[key]}"
            doc.metadata["chunk_index"] = idx
            doc.metadata["chunk_id"] = make_chunk_id(source, key, doc.page_content)
