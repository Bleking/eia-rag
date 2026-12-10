"""색인 갱신·검색·질의응답 흐름 테스트.

기본 실행은 테스트 대역(HashEmbeddings, 가짜 LLM)을 쓴다.
`--run-models` 를 주면 실제 임베딩 모델(config.yaml) + bge-reranker-v2-m3 로 검색 품질과 근거 부족 판정을 확인한다.
LLM은 어느 경우에도 가짜이다 (실제 Solar 호출은 API 키가 있을 때 CLI로 별도 확인).
"""
from pathlib import Path

import pytest

from src.pipeline import IndexNotReadyError, RAGPipeline
from src.prompts.prompt_templates import INSUFFICIENT_EVIDENCE
from src.vectordb.vector_store import collection_name
from tests.fakes import ExplodingChatModel, HashEmbeddings, RecordingChatModel


def _pipe(cfg, **kw):
    kw.setdefault("embedder", HashEmbeddings())
    kw.setdefault("reranker", None)
    return RAGPipeline(cfg, **kw)


def test_retrieve_without_index_tells_to_ingest(tmp_cfg):
    with pytest.raises(IndexNotReadyError, match="main.py ingest"):
        _pipe(tmp_cfg).retrieve("구직급여")


def test_reingest_has_no_duplicates_and_removes_stale_chunks(tmp_cfg):
    emb = HashEmbeddings()
    first = _pipe(tmp_cfg, embedder=emb).ingest()
    assert first["added"] == first["chunks"] == first["total"] > 0
    assert [s["file"] for s in first["skipped_files"]] == ["scanned.pdf"]

    second = _pipe(tmp_cfg, embedder=emb).ingest()
    assert second["added"] == 0 and second["deleted"] == 0
    assert second["total"] == first["total"]

    # 문서 수정 → 바뀐 청크만 교체, 이전 내용은 검색되지 않아야 함
    faq = Path(tmp_cfg["documents"]["path"]) / "faq.md"
    faq.write_text(faq.read_text(encoding="utf-8").replace("4주마다", "2주마다"), encoding="utf-8")
    third = _pipe(tmp_cfg, embedder=emb).ingest()
    assert third["added"] == 1 and third["deleted"] == 1 and third["total"] == first["total"]
    texts = [d.page_content for d in _pipe(tmp_cfg).store.all_documents()]
    assert any("2주마다" in t for t in texts) and not any("4주마다" in t for t in texts)

    # 파일 삭제 → 해당 파일 청크 제거
    faq.unlink()
    fourth = _pipe(tmp_cfg, embedder=emb).ingest()
    assert all(d.metadata["source"] != "faq.md" for d in _pipe(tmp_cfg).store.all_documents())
    assert fourth["deleted"] > 0


def test_index_settings_change_creates_new_collection(tmp_cfg):
    _pipe(tmp_cfg).ingest()
    old = collection_name(tmp_cfg)
    changed = {**tmp_cfg, "chunking": {**tmp_cfg["chunking"], "chunk_size": 500}}
    assert collection_name(changed) != old
    pipe = _pipe(changed)
    with pytest.raises(IndexNotReadyError):
        pipe.retrieve("구직급여")  # 새 설정은 재색인 전까지 비어 있음
    names = {i["name"]: i for i in pipe.store.list_indexes()}
    assert names[old]["count"] > 0  # 기존 인덱스는 그대로 보존


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_retrieve_modes_return_sources(tmp_cfg, mode):
    cfg = {**tmp_cfg, "retrieval": {**tmp_cfg["retrieval"], "mode": mode}}
    pipe = _pipe(cfg)
    pipe.ingest()
    res = pipe.retrieve("구직급여일액은 얼마인가")
    main = [h for h in res.hits if not h.ref_from]  # 참조 조문 확장분은 final_k와 별도
    assert 0 < len(main) <= cfg["retrieval"]["final_k"]
    # 참조 조문은 참조한 조문 바로 뒤에 놓인다
    for i, h in enumerate(res.hits):
        if h.ref_from:
            prev = [x for x in res.hits[:i] if not x.ref_from][-1]
            assert prev.doc.metadata["article"].startswith(h.ref_from)
    assert not res.reranked
    for h in res.hits:
        assert h.doc.metadata["source"] and h.doc.metadata["chunk_id"]
        assert h.scores or h.ref_from  # 리랭커가 없으면 참조 조문에는 점수가 없다
    if mode == "bm25":
        assert any(h.doc.metadata.get("article", "").startswith("제46조") for h in res.hits)


def test_retrieve_filter(tmp_cfg):
    pipe = _pipe(tmp_cfg)
    pipe.ingest()
    res = pipe.retrieve("목적", where={"chapter": "제4장 실업급여"})
    assert res.hits and all(h.doc.metadata["chapter"] == "제4장 실업급여" for h in res.hits)


def test_ask_uses_only_passed_chunks_as_sources(tmp_cfg):
    llm = RecordingChatModel(responses=["구직급여일액은 기초일액의 100분의 60이며 1일 66,000원이 상한입니다 [1]."])
    pipe = _pipe(tmp_cfg, llm=llm)
    pipe.ingest()
    ans = pipe.ask("구직급여일액은 어떻게 계산하나요?")
    assert ans.llm_called and not ans.insufficient
    passed_ids = [h.chunk_id for h in ans.retrieval.hits]
    assert [s["chunk_id"] for s in ans.sources] == passed_ids
    assert ans.sources[0]["cited"] is True
    # 프롬프트: 문맥은 <context> 안에 번호와 출처와 함께 들어가고, 지시문 무시 규칙이 있다
    system, human = llm.received[0]
    assert "데이터일 뿐" in system.content
    assert '<document index="1"' in human.content and "구직급여일액은 어떻게" in human.content


def test_ref_expansion_adds_referenced_article(tmp_cfg):
    """제40조가 결과에 있으면 그 본문이 참조하는 제58조가 '참조 조문'으로 뒤에 붙는다."""
    cfg = {**tmp_cfg, "retrieval": {**tmp_cfg["retrieval"], "mode": "bm25", "final_k": 1}}
    pipe = _pipe(cfg)
    pipe.ingest()
    res = pipe.retrieve("구직급여의 수급 요건")
    arts = [h.doc.metadata["article"] for h in res.hits]
    assert arts[0].startswith("제40조")
    refs = [h for h in res.hits if h.ref_from]
    assert refs and all(h.ref_from == "제40조" for h in refs)
    assert "제58조" in [h.doc.metadata["article"][:4] for h in refs]
    assert len(refs) <= tmp_cfg["retrieval"]["ref_expansion"]["max_refs"]

    off = {**cfg, "retrieval": {**cfg["retrieval"], "ref_expansion": {"enabled": False}}}
    res_off = _pipe(off).retrieve("구직급여의 수급 요건")
    assert not any(h.ref_from for h in res_off.hits)


def test_ask_marks_insufficient_answer(tmp_cfg):
    llm = RecordingChatModel(responses=[INSUFFICIENT_EVIDENCE["ko"]])
    pipe = _pipe(tmp_cfg, llm=llm)
    pipe.ingest()
    ans = pipe.ask("화성 이주 지원금은 얼마인가요?")
    assert ans.insufficient and ans.llm_called


def test_api_endpoints(tmp_cfg):
    from fastapi.testclient import TestClient

    from src.api import routes

    pipe = _pipe(tmp_cfg, llm=RecordingChatModel(responses=["소정급여일수는 120일부터 270일까지입니다 [1]."]))
    routes.set_pipeline(pipe)
    try:
        client = TestClient(routes.app)
        assert client.post("/retrieve", json={"query": "소정급여일수"}).status_code == 409  # 색인 전
        pipe.ingest()
        assert client.get("/health").json()["chunks"] > 0
        r = client.post("/retrieve", json={"query": "소정급여일수"}).json()
        assert r["results"] and r["results"][0]["text"]
        a = client.post("/ask", json={"query": "소정급여일수는?"}).json()
        assert a["llm_called"] and a["sources"][0]["cited"]
    finally:
        routes.set_pipeline(None)


# ---------------------------------------------------------------- real models
@pytest.mark.models
def test_real_models_retrieval_and_rerank(tmp_cfg):
    pipe = RAGPipeline(tmp_cfg, llm=ExplodingChatModel(responses=["x"]))
    pipe.ingest()
    res = pipe.retrieve("구직급여를 받으려면 피보험 단위기간이 며칠 이상이어야 하나요?")
    assert res.reranked and not res.insufficient and len(res.hits) == 4
    assert res.hits[0].doc.metadata["article"].startswith("제40조")
    assert {"rerank_score", "rrf_score"} <= set(res.hits[0].scores)

    res2 = pipe.retrieve("실업 인정은 얼마마다 받나요?")
    assert res2.hits[0].doc.metadata["source"] == "faq.md"


@pytest.mark.models
def test_real_models_no_evidence_skips_llm(tmp_cfg):
    pipe = RAGPipeline(tmp_cfg, llm=ExplodingChatModel(responses=["x"]))
    pipe.ingest()
    ans = pipe.ask("화성 이주 지원금은 얼마인가요?")
    assert ans.insufficient and not ans.llm_called and ans.sources == []
    assert ans.answer == INSUFFICIENT_EVIDENCE["ko"]
    ans_en = pipe.ask("What is the capital of France?")
    assert ans_en.answer == INSUFFICIENT_EVIDENCE["en"]
