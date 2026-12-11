"""
FastAPI 진입점.

uvicorn src.api.routes:app --port 8000      (또는 python main.py serve)

환경 변수 RAG_CONFIG 로 설정 파일을 바꿀 수 있다.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.api.conversations import load_history, save_turn
from src.llm.llm_client import LLMConfigError
from src.pipeline import IndexNotReadyError, RAGPipeline, hit_to_source
from src.utils.config import PROJECT_ROOT, load_config, setup_logging


app = FastAPI(title="고용보험법 RAG API", version="0.1.0")
logger = logging.getLogger(__name__)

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

class AskRequest(QueryRequest):
    conversation_id: UUID | None = None


@app.get("/health")
def health(pipe: RAGPipeline = Depends(get_pipeline)):
    return {"status": "ok", "collection": pipe.store.name, "chunks": pipe.store.count(),
            "llm": pipe.cfg["llm"]["model"], "retrieval_mode": pipe.retriever.mode}

@app.post("/retrieve")  # 관련 조항 검색
def retrieve(req: QueryRequest, pipe: RAGPipeline = Depends(get_pipeline)):
    try:
        res = pipe.retrieve(req.query, where=req.filter)
    except IndexNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return {
        "query": res.query, "reranked": res.reranked, "insufficient": res.insufficient, "reason": res.reason,
        "results": [hit_to_source(i, h) | {"text": h.doc.page_content} for i, h in enumerate(res.hits, 1)]
    }

@app.post("/ask")  # 조항을 근거로 답변을 생성
def ask(req: AskRequest, pipe: RAGPipeline = Depends(get_pipeline)):
    conversation_id = str(req.conversation_id or uuid4())
    config = pipe.cfg.get("conversations", {})
    db_path = Path(config.get("path", PROJECT_ROOT / "data/conversations.sqlite3")).resolve()
    history = ""
    if req.conversation_id:
        try:
            history = load_history(db_path, conversation_id, int(config.get("history_token_budget", 4096)))
        except (OSError, sqlite3.Error) as exc:
            logger.exception("대화 기록 조회 실패")
            raise HTTPException(status_code=503, detail="대화 기록을 불러오지 못했습니다.") from exc
    
    try:
        ans = pipe.ask(req.query, where=req.filter, history=history)
    except IndexNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    contexts = {h.chunk_id: h.doc.page_content for h in (ans.retrieval.hits if ans.retrieval else [])}
    sources = [s | {"text": contexts.get(s["chunk_id"], "")} for s in ans.sources]

    try:
        turn_id = save_turn(db_path, conversation_id, req.query, ans.answer, sources)
    except (OSError, sqlite3.Error) as exc:
        logger.exception("대화 기록 저장 실패")
        raise HTTPException(status_code=503, detail="대화 기록을 저장하지 못했습니다.") from exc

    return {
        "question": ans.question, "answer": ans.answer, "insufficient": ans.insufficient,
        "llm_called": ans.llm_called, "sources": sources,
        "conversation_id": conversation_id, "turn_id": turn_id
    }
