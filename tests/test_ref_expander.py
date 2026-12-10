"""참조 조문 추출 단위 테스트 (모델 불필요)."""
from langchain_core.documents import Document

from src.retrieval.ref_expander import RefExpander, article_key, extract_refs


def test_extract_refs_same_law_only():
    text = ("1.제2항에 따른 기준기간 동안의 피보험 단위기간(제41조에 따른 피보험 단위기간을 말한다) "
            "3.이직사유가 제58조에 따른 수급자격의 제한 사유에 해당하지 아니할 것 "
            "제77조의2제1항에 따른 예술인 「형법」 또는 「근로기준법」 제2조제1항 및 제3조에 따른 근로자 "
            "제41조를 준용한다")
    assert extract_refs(text) == ["제41조", "제58조", "제77조의2"]


def test_article_key_skips_appendix():
    assert article_key({"article": "제40조(구직급여의수급요건)", "chapter": "제4장 실업급여"}) == "제40조"
    assert article_key({"article": "제77조의8(노무제공자)"}) == "제77조의8"
    assert article_key({"article": "제1조(시행일)", "chapter": "부칙 <제21699호>"}) is None


def _doc(article, text, chapter="제4장", part=1):
    return Document(page_content=text, metadata={"source": "law.pdf", "article": article, "chapter": chapter,
                                                  "part": part, "chunk_id": f"{article}#{part}"})


def test_expand_ranks_refs_and_respects_limits():
    corpus = [
        _doc("제40조(요건)", "제40조(요건) 제41조, 제43조, 제58조, 제22조에 따른다. 제40조 자신"),
        _doc("제41조(단위기간)", "보수 지급의 기초가 된 날", part=1),
        _doc("제41조(단위기간)", "두 번째 조각", part=2),
        _doc("제43조(인정)", "인정 신청"),
        _doc("제58조(제한)", "자기 사정으로 이직"),
        _doc("제22조(기타)", "무관"),
        _doc("제1조(시행일)", "부칙", chapter="부칙"),
    ]
    hits = [corpus[0], corpus[3]]  # 제40조, 제43조(이미 결과에 있음)
    score = {"보수 지급의 기초가 된 날": 0.9, "두 번째 조각": 0.1, "자기 사정으로 이직": 0.5, "무관": 0.01}
    exp = RefExpander({"retrieval": {"ref_expansion": {"enabled": True, "max_refs": 2, "min_score": 0.05}}})
    out = exp.expand("q", hits, corpus, lambda q, docs: [score[d.page_content] for d in docs])
    assert [(article_key(g[0].metadata), len(g), f) for g, f, _ in out] == [("제41조", 2, "제40조"), ("제58조", 1, "제40조")]

    exp3 = RefExpander({"retrieval": {"ref_expansion": {"enabled": True, "max_refs": 5, "min_score": 0.05}}})
    out3 = exp3.expand("q", hits, corpus, lambda q, docs: [score[d.page_content] for d in docs])
    assert "제22조" not in [article_key(g[0].metadata) for g, _, _ in out3]  # min_score 미달

    off = RefExpander({"retrieval": {}})
    assert off.expand("q", hits, corpus, None) == []
