"""여러 구성의 검색 결과 비교 (LLM 호출 없음).

    python scripts/eval_retrieval.py --configs config.koe5.yaml config.yaml

지표 (질문마다 gold 조문 기준)
- cand@K   : 재정렬 전 후보(candidate_k개)에 gold 조문이 있는가
- hit@N    : 최종 결과(final_k개)에 gold 조문이 있는가
- full@N   : 최종 결과로 gold 조문의 모든 조각이 LLM에 전달되는가 (조각으로 나뉜 조문의 누락 여부)
- rank     : 최종 결과에서 gold 조문의 첫 순위 (없으면 -)
- MRR      : 1/rank 평균
- need_all : need(답에 함께 필요한 조문들)가 있는 질문에서, 그 조문이 **모두** LLM에 전달되는가
             (전달 = 최종 결과 + 참조 조문 확장분)
- refs_avg : 질문당 참조 조문 확장으로 덧붙은 조문 수 평균 (입력 길이 증가의 대략적 지표)
hit·rank·MRR은 참조 조문 확장분을 빼고 계산하고, full·need_all은 확장분까지 포함해 계산한다.
구성마다 모델을 내리고 GPU 메모리를 비운 뒤 다음 구성을 실행한다. 결과는 logs/eval/에 JSON으로 저장한다.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import RAGPipeline  # noqa: E402
from src.utils.config import load_config, setup_logging  # noqa: E402


def article_no(label: str | None) -> str:
    m = re.match(r"(제\d+조(?:의\d+)?)", label or "")
    return m.group(1) if m else ""


def evaluate(config_path: str, questions: list[dict]) -> dict:
    cfg = load_config(ROOT / config_path)
    cfg["logging"]["file"] = None
    setup_logging(cfg)
    import logging

    logging.getLogger("src").setLevel(logging.WARNING)
    pipe = RAGPipeline(cfg)
    pipe._ensure_index()
    pipe.embedder  # noqa: B018 - 모델 로드 (retriever를 직접 호출하기 전에 필요)
    r = cfg["retrieval"]
    cand_k, final_k = int(r["candidate_k"]), int(r["final_k"])

    # 조문별 조각 수 (full@N 계산용)
    parts_of: dict[str, set[str]] = {}
    for d in pipe.store.all_documents():
        if d.metadata.get("chapter", "").startswith("제4장"):
            parts_of.setdefault(article_no(d.metadata.get("article")), set()).add(d.metadata["chunk_id"])

    rows, t0 = [], time.perf_counter()
    for item in questions:
        gold = item["gold"]
        cands = pipe.retriever.retrieve(item["q"], cand_k)
        all_hits = pipe.retrieve(item["q"]).hits
        final = [h for h in all_hits if not h.ref_from]
        refs = [h for h in all_hits if h.ref_from]
        final_arts = [article_no(h.doc.metadata.get("article")) for h in final]
        delivered_arts = set(final_arts) | {article_no(h.doc.metadata.get("article")) for h in refs}
        need = item.get("need")
        rank = next((i for i, a in enumerate(final_arts, 1) if a in gold), None)
        hit_art = final_arts[rank - 1] if rank else None
        delivered = {h.chunk_id for h in all_hits}
        rows.append({
            "q": item["q"], "gold": gold, "where": item.get("where"),
            "cand": any(article_no(h.doc.metadata.get("article")) in gold for h in cands),
            "hit": rank is not None, "rank": rank,
            "full": bool(hit_art) and parts_of.get(hit_art, set()) <= delivered,
            "parts": len(parts_of.get(gold[0], ())),
            "need": need, "need_all": (set(need) <= delivered_arts) if need else None,
            "refs": sorted({article_no(h.doc.metadata.get("article")) for h in refs}),
            "final": [f"{a}({h.scores.get('rerank_score', 0):.2f})" for a, h in zip(final_arts, final)],
        })
    elapsed = time.perf_counter() - t0
    n = len(rows)
    summary = {
        "config": config_path, "collection": pipe.store.name, "chunks": pipe.store.count(),
        "embedding": cfg["embedding"]["model"], "chunking": cfg["chunking"]["strategy"],
        "reranker_max_length": cfg["reranker"]["max_length"],
        f"cand@{cand_k}": sum(x["cand"] for x in rows) / n, f"hit@{final_k}": sum(x["hit"] for x in rows) / n,
        f"full@{final_k}": sum(x["full"] for x in rows) / n,
        "MRR": sum(1 / x["rank"] for x in rows if x["rank"]) / n,
        "need_all": (sum(x["need_all"] for x in need_rows) / len(need_rows)) if (need_rows := [x for x in rows if x["need"]]) else "-",
        "refs_avg": sum(len(x["refs"]) for x in rows) / n,
        "ref_expansion": bool((r.get("ref_expansion") or {}).get("enabled")),
        "sec_per_query": elapsed / n,
    }
    del pipe
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass
    return {"summary": summary, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["config.koe5.yaml", "config.yaml"])
    ap.add_argument("--questions", default="eval/questions.yaml")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    questions = yaml.safe_load(open(ROOT / args.questions, encoding="utf-8"))["questions"]

    results = [evaluate(c, questions) for c in args.configs]

    print("\n## 요약")
    keys = [k for k in results[0]["summary"] if k not in ("config",)]
    print("| 항목 | " + " | ".join(r["summary"]["config"] for r in results) + " |")
    print("|---|" + "---|" * len(results))
    for k in keys:
        vals = [r["summary"][k] for r in results]
        print(f"| {k} | " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in vals) + " |")

    print("\n## 질문별 (O=적중, F=조문 전체 전달, 숫자=순위, +=참조 조문으로 덧붙은 조문)")
    head = " | ".join(r["summary"]["config"] for r in results)
    print(f"| # | 질문 | gold | 위치 | {head} |")
    print("|---|---|---|---|" + "---|" * len(results))
    for i, q in enumerate(questions):
        cells = []
        for r in results:
            x = r["rows"][i]
            mark = (f"O{x['rank']}" if x["hit"] else ("후보만" if x["cand"]  else "X")) + ("F" if x["full"] else "")
            if x["need"]:
                mark += " 필요조문" + ("✅" if x["need_all"] else "❌")
            if x["refs"]:
                mark += " +" + ",".join(x["refs"])
            cells.append(mark)
        print(f"| {i + 1} | {q['q']} | {','.join(q['gold'])} | {q.get('where')} | " + " | ".join(cells) + " |")

    out = ROOT / "logs" / "eval" / f"retrieval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n상세 결과: {out}")


if __name__ == "__main__":
    main()
