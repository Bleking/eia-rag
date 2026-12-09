"""로더·청커 단위 테스트 (모델 불필요)."""
from src.chunking.chunker import Chunker
from src.ingestion.loader import DocumentLoader


def _chunks(cfg):
    load = DocumentLoader(cfg).load()
    return load, Chunker(cfg).split(load.documents)


def test_loader_reports_scanned_pdf_and_strips_footer(tmp_cfg):
    load, _ = _chunks(tmp_cfg)
    assert sorted(load.loaded_files) == ["faq.md", "virtual_law.pdf"]
    skipped = dict(load.skipped)
    assert "scanned.pdf" in skipped and "스캔" in skipped["scanned.pdf"]
    pdf_pages = [d for d in load.documents if d.metadata["source"] == "virtual_law.pdf"]
    assert len(pdf_pages) >= 2
    assert all("국가법령정보센터" not in d.page_content for d in pdf_pages)
    assert pdf_pages[0].metadata["page"] == 1


def test_law_chunks_follow_article_boundaries(tmp_cfg):
    # 기본값은 law_article_full이지만, 여기서는 긴 조문을 나누는 law_article 전략을 검증한다.
    cfg = {**tmp_cfg, "chunking": {**tmp_cfg["chunking"], "strategy": "law_article"}}
    _, chunks = _chunks(cfg)
    law = [c for c in chunks if c.metadata["source"] == "virtual_law.pdf"]
    articles = {c.metadata["article"] for c in law}
    for art in ("제1조(목적)", "제37조(실업급여의종류)", "제40조(구직급여의수급요건)", "제46조(구직급여일액)"):
        assert art in articles, articles

    a40 = [c for c in law if c.metadata["article"].startswith("제40조")]
    assert len(a40) >= 2, "800자를 넘는 제40조는 재귀 분할되어야 한다"
    assert all(c.metadata["chapter"] == "제4장 실업급여" and c.metadata["section"] == "제2절 구직급여" for c in a40)
    assert "(계속)" in a40[1].page_content
    assert all(len(c.page_content) <= 800 for c in law)  # 머리(breadcrumb·"(계속)") 포함 chunk_size 이내

    a37 = next(c for c in law if c.metadata["article"].startswith("제37조"))
    assert a37.page_content.startswith("[제4장 실업급여 > 제1절 통칙]")
    assert "제40조" not in a37.page_content  # 다음 조문이 섞이지 않음
    # 부칙의 제1조는 본칙 제1조와 다른 ID
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert any(c.metadata["chapter"].startswith("부칙") for c in law)
    # 페이지 경계를 넘는 조문
    assert any(c.metadata["page_end"] > c.metadata["page"] for c in law)


def test_markdown_keeps_heading_structure(tmp_cfg):
    _, chunks = _chunks(tmp_cfg)
    md = [c for c in chunks if c.metadata["source"] == "faq.md"]
    assert {c.metadata["section"] for c in md} >= {"가상 고용센터 안내 (테스트용 가상 문서) > 실업 인정 주기"}


def test_chunk_ids_are_stable(tmp_cfg):
    _, a = _chunks(tmp_cfg)
    _, b = _chunks(tmp_cfg)
    assert [c.metadata["chunk_id"] for c in a] == [c.metadata["chunk_id"] for c in b]


def test_law_article_full_keeps_one_chunk_per_article(tmp_cfg):
    cfg = {**tmp_cfg, "chunking": {**tmp_cfg["chunking"], "strategy": "law_article_full"}}
    _, chunks = _chunks(cfg)
    law = [c for c in chunks if c.metadata["source"] == "virtual_law.pdf" and c.metadata["article"]]
    a40 = [c for c in law if c.metadata["article"].startswith("제40조")]
    assert len(a40) == 1 and len(a40[0].page_content) > 800  # 길어도 나누지 않음
    assert "④" in a40[0].page_content and "⑥" in a40[0].page_content
    assert all(c.metadata["parts"] == 1 for c in law)


def test_real_lawgo_footer_and_header_are_stripped():
    import re

    from src.utils.config import load_config

    pats = [re.compile(p) for p in load_config()["documents"]["strip_line_patterns"]]
    for line in ("법제처                           - 1/29 -                      국가법령정보센터",
                 "법제처                          -8 /29-                     국가법령정보센터",
                 "법제처 1 국가법령정보센터", "고용보험법"):
        assert any(p.match(line) for p in pats), line
    assert not any(p.match("제40조(구직급여의 수급 요건) ①구직급여는") for p in pats)
