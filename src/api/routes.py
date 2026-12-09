"""FastAPI 진입점.

    uvicorn src.api.routes:app --port 8000      (또는 python main.py serve)

환경 변수 RAG_CONFIG 로 설정 파일을 바꿀 수 있다.
"""
from __future__ import annotations

import os
import threading

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.llm.llm_client import LLMConfigError
from src.pipeline import IndexNotReadyError, RAGPipeline, hit_to_source
from src.utils.config import load_config, setup_logging

app = FastAPI(title="고용보험법 RAG API", version="0.1.0")

_pipeline: RAGPipeline | None = None
_lock = threading.Lock()


def get_pipeline() -> RAGPipeline:
    global _pipeline
    with _lock:
        if _pipeline is None:
            cfg = load_config(os.environ.get("RAG_CONFIG"))
            setup_logging(cfg)
            _pipeline = RAGPipeline(cfg)
        return _pipeline


def set_pipeline(pipeline: RAGPipeline | None) -> None:
    """테스트에서 대역이 주입된 파이프라인을 끼워 넣을 때 사용."""
    global _pipeline
    _pipeline = pipeline


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    filter: dict | None = None


@app.get("/health")
def health(pipe: RAGPipeline = Depends(get_pipeline)):
    return {"status": "ok", "collection": pipe.store.name, "chunks": pipe.store.count(),
            "llm": pipe.cfg["llm"]["model"], "retrieval_mode": pipe.retriever.mode}


@app.post("/retrieve")
def retrieve(req: QueryRequest, pipe: RAGPipeline = Depends(get_pipeline)):
    try:
        res = pipe.retrieve(req.query, where=req.filter)
    except IndexNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"query": res.query, "reranked": res.reranked, "insufficient": res.insufficient, "reason": res.reason,
            "results": [hit_to_source(i, h) | {"text": h.doc.page_content} for i, h in enumerate(res.hits, 1)]}


@app.post("/ask")
def ask(req: QueryRequest, pipe: RAGPipeline = Depends(get_pipeline)):
    try:
        ans = pipe.ask(req.query, where=req.filter)
    except IndexNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    contexts = {h.chunk_id: h.doc.page_content for h in (ans.retrieval.hits if ans.retrieval else [])}
    return {"question": ans.question, "answer": ans.answer, "insufficient": ans.insufficient,
            "llm_called": ans.llm_called,
            "sources": [s | {"text": contexts.get(s["chunk_id"], "")} for s in ans.sources]}
