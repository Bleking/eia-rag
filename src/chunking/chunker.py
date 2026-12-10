"""
청킹과 청크 ID 생성.

입력: loader가 만든 페이지/문서 단위 `Document` 목록
출력: 청크 `Document` 목록. 원본 메타데이터(source, file_hash, doc_type)를 보존하고 다음을 추가한다.
    chunk_id: 고정 ID (source + 위치 키 + 본문 해시) → 같은 자료는 같은 ID, 바뀐 조문은 새 ID
    chunk_index: 파일 안에서의 순번
    page, page_end: 청크가 걸친 페이지 (PDF)
    chapter, section, article: 법령 구조 (장·절·조), 일반 문서는 section(제목)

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

# 법령 구조를 알아보는 정규식. 모두 줄 맨 앞(^)에서만 맞춰 본다.
# 조문 시작 줄: "제12조(목적)", "제3조의2 (정의)", "제7조 삭제" 처럼 조 번호 뒤에 괄호 제목이나 "삭제"가 오는 줄.
# 본문 속 "제12조에 따라" 같은 인용은 괄호/삭제가 바로 뒤따르지 않으므로 경계로 잡히지 않는다.
ARTICLE_RE = re.compile(r"^제\d+조(?:의\d+)?\s*(?:\(|삭제)")
# 장 제목 줄: "제2장 환경영향평가" 또는 "부칙". 부칙도 장처럼 취급해 그 아래 조문을 묶는다.
CHAPTER_RE = re.compile(r"^(?:제\d+장(?:의\d+)?\s+[가-힣A-Za-z]|부\s*칙)")
# 절 제목 줄: "제1절 총칙"
SECTION_RE = re.compile(r"^제\d+절(?:의\d+)?\s+[가-힣A-Za-z]")
# 조문 본문 맨 앞에서 "제12조(목적)" 부분만 떼어 내 article 메타데이터·청크 키로 쓴다.
ARTICLE_TITLE_RE = re.compile(r"^(제\d+조(?:의\d+)?(?:\s*\([^)]*\))?)")

# 긴 조문을 나눌 때 자르는 위치의 우선순위: 빈 줄 → 항(①②…) 앞 → 호(1. 2. …) 앞 → 줄바꿈 → "~다." 문장 끝 → 공백 → 글자.
LAW_SEPARATORS = ["\n\n", "\n(?=[①-⑳])", "\n(?=\\d+\\. )", "\n", "(?<=다\\.) ", " ", ""]
# 일반 문서용 우선순위: 문단 → 줄바꿈 → 문장 끝 → 공백 → 글자.
TEXT_SEPARATORS = ["\n\n", "\n", "(?<=[.!?。다])\\s", " ", ""]


# 청크의 고정 ID를 만든다: "파일명::위치키::본문 SHA-1 앞 16자리".
# 같은 파일·같은 조문·같은 본문이면 다시 색인해도 ID가 같고, 조문 내용이 바뀌면 해시가 달라져 새 ID가 된다(증분 색인에 사용).
def make_chunk_id(source: str, key: str, text: str) -> str:
    digest = hashlib.sha1(f"{source}\x1f{key}\x1f{text}".encode("utf-8")).hexdigest()[:16]
    return f"{source}::{key}::{digest}"


# config.yaml의 chunking 설정에 따라 loader의 Document 목록을 청크 목록으로 나누는 청커.
class Chunker:
    # 설정 읽기: 전략(law_article | law_article_full | recursive), 청크 크기, 겹침 길이.
    # 일반 문서용 분할기는 매번 만들 필요가 없으므로 여기서 한 번 만들어 둔다.
    def __init__(self, cfg: dict):
        c = cfg["chunking"]
        self.strategy = c.get("strategy", "law_article")  # 청크 분할 전략
        self.chunk_size = int(c.get("chunk_size", 800))  # 청크 최대 글자 수
        self.chunk_overlap = int(c.get("chunk_overlap", 120))  # 이웃 청크끼리 겹치는 글자 수 (문맥이 끊기지 않게)
        self.text_splitter = RecursiveCharacterTextSplitter(  # 텍스트 분할기 정의
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap,
            separators=TEXT_SEPARATORS, is_separator_regex=True, keep_separator="start",
        )

    # ------------------------------------------------------------------ public
    # 전체 실행: 페이지 단위 Document를 파일별로 모아 하나의 텍스트로 이은 뒤, 문서 종류에 맞는 방식으로 나누고 ID를 붙인다.
    # 페이지를 먼저 잇는 이유: 조문이 페이지 경계에 걸쳐 있어도 잘리지 않고 한 청크로 들어가게 하기 위해.
    def split(self, documents: list[Document]) -> list[Document]:
        by_source: dict[str, list[Document]] = defaultdict(list)
        for doc in documents:  # 파일(source)별로 페이지를 묶는다
            by_source[doc.metadata["source"]].append(doc)

        chunks: list[Document] = []
        for source, docs in by_source.items():
            docs.sort(key=lambda d: d.metadata.get("page", 0))  # 페이지 순서대로 정렬
            text, page_starts = self._join_pages(docs)  # 파일 전체 텍스트 + 페이지별 시작 위치

            # 법령 전략이면서 실제로 조문이 2개 이상 보이는 파일만 법령으로 취급한다 (FAQ 등 일반 문서는 제외)
            use_law = self.strategy in ("law_article", "law_article_full") and self._count_articles(text) >= 2
            if use_law:  # 법령: 조문 단위
                file_chunks = self._split_law(text, page_starts, docs[0].metadata)
            elif docs[0].metadata.get("doc_type") == "markdown":  # Markdown: 제목 구조 단위
                file_chunks = self._split_markdown(text, docs[0].metadata)
            else:  # 그 밖의 문서: 길이 기준 재귀 분할
                file_chunks = self._split_recursive(text, page_starts, docs[0].metadata)
            
            self._assign_ids(source, file_chunks)  # chunk_index, chunk_id 부여
            logger.info("청킹: %s → %d개 (%s)", source, len(file_chunks), self.strategy if use_law else "recursive")
            chunks.extend(file_chunks)
        
        return chunks

    # ----------------------------------------------------------------- helpers
    # 한 파일의 페이지들을 줄바꿈 하나로 이어 붙인 전체 텍스트와, 각 페이지가 그 텍스트의 몇 번째 글자에서 시작하는지 [(시작 위치, 페이지 번호), ...] 목록을 돌려준다.
    # 나중에 청크 위치 → 페이지 번호를 거꾸로 찾을 때 쓴다.
    @staticmethod
    def _join_pages(docs: list[Document]) -> tuple[str, list[tuple[int, int | None]]]:
        parts, starts, offset = [], [], 0
        for d in docs:
            starts.append((offset, d.metadata.get("page")))
            parts.append(d.page_content)
            offset += len(d.page_content) + 1  # +1은 페이지 사이에 넣는 "\n"
        return "\n".join(parts), starts

    # 전체 텍스트의 글자 위치(offset)가 속한 페이지 번호를 찾는다. 시작 위치가 offset 이하인 마지막 페이지가 답.
    # 텍스트/Markdown 파일처럼 페이지가 없으면 None.
    @staticmethod
    def _page_at(page_starts: list[tuple[int, int | None]], offset: int) -> int | None:
        page = None
        for start, p in page_starts:
            if start > offset:
                break
            page = p
        return page

    # 조문 시작 줄("제N조(…)")이 몇 개인지 센다. 법령 문서인지 판단하는 데 쓴다.
    @staticmethod
    def _count_articles(text: str) -> int:
        return sum(1 for line in text.splitlines() if ARTICLE_RE.match(line))

    # 원본 Document 메타데이터 중 청크에도 물려줄 공통 항목만 골라 복사한다 (page 등 페이지 단위 값은 청크가 새로 계산).
    @staticmethod
    def _base_meta(meta: dict) -> dict:
        return {k: meta[k] for k in ("source", "file_hash", "doc_type", "total_pages") if k in meta}

    # 법령 분할: 텍스트를 한 줄씩 보며 조·장·절 제목 줄을 경계로 찾고, 경계와 경계 사이를 조문 하나로 자른다.
    # 장·절 제목 줄은 청크로 만들지 않고 "현재 장/절" 상태만 갱신해 뒤따르는 조문의 메타데이터·머리말에 붙인다.
    def _split_law(self, text: str, page_starts, meta: dict) -> list[Document]:
        # 경계 줄 찾기: (offset, kind, line)
        boundaries = []
        offset = 0
        for line in text.split("\n"):
            if ARTICLE_RE.match(line):  # 조문 시작
                boundaries.append((offset, "article", line))
            elif CHAPTER_RE.match(line):  # 장 제목 (또는 부칙)
                boundaries.append((offset, "chapter", line))
            elif SECTION_RE.match(line):  # 절 제목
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
            end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)  # 다음 경계 직전까지가 이 조문
            if kind == "chapter":  # 새 장: 장을 바꾸고 절은 초기화
                chapter, section = line.strip(), ""
                continue
            if kind == "section":  # 새 절
                section = line.strip()
                continue
            body = text[start:end].strip()  # 조문 전체 본문 (페이지를 넘어가도 이어져 있음)
            m = ARTICLE_TITLE_RE.match(body)
            # "제 12 조 (목적)" 처럼 띄어쓰기가 흔들려도 같은 키가 되도록 공백을 모두 지운다
            article = re.sub(r"\s+", "", m.group(1)) if m else line.strip()[:20]
            chunks.extend(self._law_chunks(body, article, article, chapter, section, start, end, page_starts, meta))
        return chunks

    # 조문 하나(또는 머리말)를 청크 Document로 만든다.
    # - law_article_full 이거나 조문이 chunk_size 안에 들어가면: 조문 전체를 청크 하나로.
    # - 아니면(law_article + 긴 조문): 항(①②…)·호·줄바꿈 우선으로 나누고, 뒷조각에 "제N조(…) (계속)"을 붙인다.
    # 모든 조각 맨 앞에 "[장 > 절]" 머리말(breadcrumb)을 붙여, 조각만 검색돼도 어느 장·절인지 알 수 있게 한다.
    # 메타데이터에는 장·절·조, 몇 번째 조각인지(part/parts), 시작·끝 페이지를 기록한다.
    def _law_chunks(self, body, key, article, chapter, section, start, end, page_starts, meta) -> list[Document]:
        breadcrumb = " > ".join(x for x in (chapter, section) if x)  # 예: "제2장 환경영향평가 > 제1절 총칙"
        # 본문에 덧붙는 머리 길이: "[breadcrumb]\n"(+3) 과 "제N조(…) (계속)\n"(+6)
        header_len = (len(breadcrumb) + 3 if breadcrumb else 0) + (len(article) + 6 if article else 0)
        whole_article = self.strategy == "law_article_full"  # 조 하나 = 청크 하나 (길어도 나누지 않음)
        # 나누지 않아도 되는 경우: 전체 조문 전략이거나, 본문 + breadcrumb 이 chunk_size 이하
        # (첫 조각에는 "(계속)" 머리가 붙지 않으므로 그 길이는 빼고 비교)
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
                # part/parts: 조문이 몇 조각 중 몇 번째인지. 검색 후 같은 조문의 나머지 조각을 모으는 데 쓸 수 있다.
                # _key: ID용 위치 키 (나뉜 조문은 "제12조(목적)#2" 처럼 조각 번호를 붙임). _assign_ids에서 지워진다.
                "part": n + 1, "parts": len(pieces), "_key": key if len(pieces) == 1 else f"{key}#{n + 1}",
            }
            # 조문 전체가 걸친 시작·끝 페이지 (end-2: 끝의 줄바꿈 때문에 다음 페이지로 넘어가 잡히는 것을 막음)
            p0, p1 = self._page_at(page_starts, start), self._page_at(page_starts, max(start, end - 2))
            if p0 is not None:
                md["page"], md["page_end"] = p0, p1
            docs.append(Document(page_content=content, metadata=md))
        
        return docs

    # 일반 문서(텍스트·법령이 아닌 PDF) 분할: 문단 → 줄바꿈 → 문장 순서로 chunk_size에 맞춰 나눈다.
    # 분할기는 원문 위치를 알려 주지 않으므로, 각 조각의 앞 50자를 원문에서 앞쪽부터 차례로 찾아 위치→페이지를 계산한다.
    def _split_recursive(self, text: str, page_starts, meta: dict) -> list[Document]:
        docs, search_from = [], 0
        for n, piece in enumerate(self.text_splitter.split_text(text)):
            pos = text.find(piece[:50], search_from)
            pos = pos if pos >= 0 else search_from  # 못 찾으면 직전 위치로 대신한다
            search_from = pos + 1  # 겹침(overlap) 때문에 다음 조각은 바로 뒤에서부터 찾는다
            md = self._base_meta(meta) | {"section": "", "_key": f"c{n:04d}"}  # 위치 키는 순번 (c0000, c0001…)
            page = self._page_at(page_starts, pos)
            if page is not None:
                md["page"] = page
                md["page_end"] = self._page_at(page_starts, pos + len(piece) - 1)
            docs.append(Document(page_content=piece.strip(), metadata=md))
        return docs

    # Markdown 분할: 먼저 #, ##, ### 제목으로 구역을 나누고(제목 줄은 본문에 남김), 각 구역을 다시 chunk_size로 나눈다.
    # 구역의 제목 경로를 "대제목 > 중제목 > 소제목" 형태로 section 메타데이터에 넣는다.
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

    # 파일 안 청크에 순번(chunk_index)과 고정 ID(chunk_id)를 붙이고, 임시로 쓰던 _key는 메타데이터에서 지운다.
    # 같은 키가 또 나오면(예: 부칙마다 "제1조(시행일)"이 반복) "~2", "~3"을 붙여 ID가 겹치지 않게 한다.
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
