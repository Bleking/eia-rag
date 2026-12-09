"""
원본 문서 로딩.

입력: 파일 또는 폴더 경로
출력: LangChain `Document` 목록 (페이지/파일 단위). 공통 메타데이터:
    source      원본 파일명 (문서 폴더 기준 상대 경로)
    file_hash   원본 파일 내용의 SHA-256 앞 16자리
    page        1부터 시작하는 페이지 번호 (PDF만)
    doc_type    pdf | text | markdown
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# load()의 결과 묶음: 읽어 온 Document 목록, 성공한 파일명, 건너뛴 파일과 그 사유.
@dataclass
class LoadResult:
    documents: list[Document] = field(default_factory=list)
    loaded_files: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (파일, 사유)


# 파일 내용의 SHA-256 해시 앞 16자리를 구한다. 파일이 바뀌었는지 판단해 재색인 여부를 정할 때 사용.
# 큰 파일도 메모리를 아끼도록 1MB씩 나눠 읽는다.
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]

# layout 추출 결과(불러온 문서)에서 과도한 공백과 머리말·꼬리말(예: "법제처 - 1/29 - 국가법령정보센터", "고용보험법")을 정리한다. 단, 줄 구조는 유지한다.
def _clean_text(text: str, strip_patterns: list[re.Pattern]) -> str:
    lines = []
    for line in text.splitlines():
        if any(p.match(line) for p in strip_patterns):
            continue
        line = re.sub(r"[ \t 　]+", " ", line).strip()
        lines.append(line)
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


# config.yaml의 documents 설정에 따라 문서 폴더(또는 파일)를 읽어 Document 목록으로 만드는 로더.
class DocumentLoader:
    # 설정 읽기: 문서 경로, 허용 확장자, PDF 옵션, 지울 머리말·꼬리말 정규식을 미리 컴파일해 둔다.
    def __init__(self, cfg: dict):
        doc_cfg = cfg["documents"]
        self.root = Path(doc_cfg["path"])  # 파일 경로
        self.extensions = {e.lower() for e in doc_cfg.get("extensions", [".pdf", ".txt", ".md"])}  # 문서 파일 형식
        self.pdf_cfg = doc_cfg.get("pdf", {})
        self.strip_patterns = [re.compile(p) for p in doc_cfg.get("strip_line_patterns", [])]

    # 읽을 후보 파일 목록. 경로가 파일이면 그 하나만, 폴더면 하위 폴더까지 전부 찾는다.
    def discover(self) -> list[Path]:
        if self.root.is_file():
            return [self.root]
        if not self.root.exists():
            raise FileNotFoundError(f"문서 경로가 없습니다: {self.root}")
        return sorted(p for p in self.root.rglob("*") if p.is_file())

    # 메타데이터 source에 넣을 이름: 문서 폴더 기준 출처로 보여줄 파일 경로(답변의 출처 표시에 쓰임).
    def _source_name(self, path: Path) -> str:
        base = self.root.parent if self.root.is_file() else self.root
        return path.relative_to(base).as_posix()

    # 전체 실행: 파일 확장자를 확인해 PDF/텍스트 로더로 보냄. 실패하거나 건너뛴 파일은 사유와 함께 기록한 뒤 결과를 로그로 남긴다.
    def load(self) -> LoadResult:
        result = LoadResult()
        for path in self.discover():
            ext = path.suffix.lower()
            if ext not in self.extensions:
                result.skipped.append((self._source_name(path), f"지원하지 않는 확장자({ext or '없음'})"))
                continue
            
            try:  # 파일 읽기 시도
                if ext == ".pdf":  # PDF 파일이면
                    docs, reason = self._load_pdf(path)
                else:  # 텍스트 파일이면
                    docs, reason = self._load_text(path)
            except Exception as exc:  # 손상 파일 등으로 읽기 실패
                docs, reason = [], f"읽기 실패: {type(exc).__name__}: {exc}"  # 읽기 실패 사유를 기록
            
            if reason:  # 읽기 실패 사유가 있으면 건너뜀
                result.skipped.append((self._source_name(path), reason))
                continue
            
            result.documents.extend(docs)
            result.loaded_files.append(self._source_name(path))

        logger.info(
            "로드 완료: 파일 %d개, 페이지/문서 %d개, 건너뜀 %d개",
            len(result.loaded_files), len(result.documents), len(result.skipped),
        )
        for name, reason in result.skipped:
            logger.warning("처리하지 않은 파일: %s (%s)", name, reason)
        return result

    # PDF 파일을 페이지 단위로 문서로 불러올 때: 페이지마다 글자 수가 너무 적으면 스캔(이미지) PDF로 보고 건너뛰며, 각 쪽 텍스트를 정리하고 source·file_hash·page 메타데이터를 붙인다.
    def _load_pdf(self, path: Path) -> tuple[list[Document], str | None]:
        from langchain_community.document_loaders import PyPDFLoader

        loader = PyPDFLoader(
            str(path),
            mode=self.pdf_cfg.get("mode", "page"),
            extraction_mode=self.pdf_cfg.get("extraction_mode", "layout"),
        )
        pages = loader.load()
        if not pages:
            return [], "페이지가 없음"
        total_chars = sum(len(p.page_content.strip()) for p in pages)
        min_chars = self.pdf_cfg.get("min_chars_per_page", 20)
        if total_chars < min_chars * len(pages):
            return [], f"텍스트 추출 불가(스캔/이미지 PDF로 추정, {len(pages)}쪽에서 {total_chars}자 추출)"

        source, fhash = self._source_name(path), file_sha256(path)
        docs = []
        for i, page in enumerate(pages):
            text = _clean_text(page.page_content, self.strip_patterns)
            if not text:
                continue
            docs.append(Document(
                page_content=text,
                metadata={"source": source, "file_hash": fhash, "page": int(page.metadata.get("page", i)) + 1,
                          "total_pages": len(pages), "doc_type": "pdf"},
            ))
        return docs, None

    # .txt/.md 파일을 문서로 불러올 때: UTF-8 → CP949 순으로 인코딩을 시도하고, 텍스트를 정리한 뒤 메타데이터를 붙인다.
    def _load_text(self, path: Path) -> tuple[list[Document], str | None]:
        raw = path.read_bytes()
        for enc in ("utf-8-sig", "cp949"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            return [], "인코딩 판별 실패(utf-8/cp949 아님)"
        text = _clean_text(text, self.strip_patterns)
        if not text:
            return [], "빈 파일"
        doc_type = "markdown" if path.suffix.lower() == ".md" else "text"
        return [Document(
            page_content=text,
            metadata={"source": self._source_name(path), "file_hash": file_sha256(path), "doc_type": doc_type},
        )], None
