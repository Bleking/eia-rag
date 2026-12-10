"""CLI 진입점.

    python main.py ingest
    python main.py retrieve "질문"
    python main.py ask "질문"
    python main.py index list | index drop <컬렉션>
    python main.py serve            # FastAPI (uvicorn)

공통 옵션: --config 경로, --json (기계가 읽는 출력), --filter '{"chapter": "제4장 실업급여"}'
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from src.utils.config import load_config, setup_logging


def ref_note(s: dict) -> str:
    return f"  (참조 조문: {s['ref_from']}에서 참조)" if s.get("ref_from") else ""


def _print_hits(result, as_json: bool) -> None:
    from src.pipeline import hit_to_source

    sources = [hit_to_source(i, h) | {"text": h.doc.page_content} for i, h in enumerate(result.hits, 1)]
    if as_json:
        print(json.dumps(
            {
                "query": result.query, 
                "reranked": result.reranked, 
                "insufficient": result.insufficient, 
                "reason": result.reason, 
                "results": sources
            }, 
            ensure_ascii=False, indent=2
        ))
        return
    print(f"\n질의: {result.query}  (재정렬: {'예' if result.reranked else '아니오'})")
    
    if result.insufficient:
        print(f"※ 근거 부족 판정: {result.reason}")
    for s in sources:
        scores = ", ".join(f"{k}={v:.4f}" for k, v in s["scores"].items())
        print(f"\n[{s['index']}] {s['label']}{ref_note(s)}\n    id: {s['chunk_id']}\n    점수: {scores}")
        body = s["text"].replace("\n", " ")
        print(f"    {body[:300]}{'…' if len(body) > 300 else ''}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="고용보험법 문서 기반 RAG")
    parser.add_argument("--config", default=None, help="설정 파일 (기본: config.yaml)")
    parser.add_argument("--json", action="store_true", help="JSON 출력")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="문서 로드 → 청킹 → 임베딩 → 벡터 DB 저장")
    for name in ("retrieve", "ask"):
        p = sub.add_parser(name)
        p.add_argument("query")
        p.add_argument("--filter", default=None, help='메타데이터 필터 JSON, 예: {"chapter": "제4장 실업급여"}')
    idx = sub.add_parser("index", help="인덱스(컬렉션) 관리")
    idx.add_argument("action", choices=["list", "drop"])
    idx.add_argument("name", nargs="?")
    sub.add_parser("serve", help="FastAPI 서버 실행")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(cfg)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from src.llm.llm_client import LLMConfigError
    from src.pipeline import IndexNotReadyError, RAGPipeline

    try:
        if args.command == "serve":
            import os

            import uvicorn

            if args.config:
                os.environ["RAG_CONFIG"] = args.config
            uvicorn.run("src.api.routes:app", host=cfg["api"]["host"], port=int(cfg["api"]["port"]))
            return 0

        pipe = RAGPipeline(cfg)
        if args.command == "ingest":
            stats = pipe.ingest()
            print(json.dumps(stats, ensure_ascii=False, indent=2))
        elif args.command == "index":
            if args.action == "list":
                print(json.dumps(pipe.store.list_indexes(), ensure_ascii=False, indent=2))
            else:
                if not args.name:
                    parser.error("index drop 에는 컬렉션 이름이 필요합니다")
                pipe.store.drop(args.name)
                print(f"삭제됨: {args.name}")
        else:
            where = json.loads(args.filter) if args.filter else None
            if args.command == "retrieve":
                _print_hits(pipe.retrieve(args.query, where=where), args.json)
            else:
                ans = pipe.ask(args.query, where=where)
                if args.json:
                    print(json.dumps({"question": ans.question, "answer": ans.answer, "insufficient": ans.insufficient,
                                      "llm_called": ans.llm_called, "sources": ans.sources},
                                     ensure_ascii=False, indent=2))
                else:
                    print(f"\n{ans.answer}\n")
                    if ans.sources:
                        print("출처:")
                        for s in ans.sources:
                            print(f"  [{s['index']}] {s['label']}{ref_note(s)}{'' if s.get('cited') else '  (답변에 인용되지 않음)'}")
    except (IndexNotReadyError, LLMConfigError, FileNotFoundError) as exc:
        logging.getLogger("main").error("%s", exc)
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
