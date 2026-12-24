"""
检索评测：一批"问题 → 应该找到的块"，比较 BM25 / 向量 / RRF 混合 / CrossEncoder 重排的命中率、排名与延迟。

指标：
- Hit@1 / Hit@3 / Hit@5：前 K 条里至少命中一条的比例（越高越好）
- MRR：第一个命中结果排名的倒数的平均（越高越好）
- Avg / P95 (ms)：单次检索的平均耗时和 95 分位耗时（越低越好）

用法：
    python -m wastewater_copilot.rag.evaluate
    python -m wastewater_copilot.rag.evaluate --rerank-model BAAI/bge-reranker-base --save
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time

from ..config import PROJECT_ROOT, Settings
from .retriever import KnowledgeBase

CASES = PROJECT_ROOT / "eval" / "retrieval_cases.jsonl"


def load_cases(path: Path = CASES) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def first_hit_rank(ids: list[str], relevant: list[str]) -> int | None:
    """relevant 是 id 前缀：命中任何一个就算对（一个问题可能有多个合理出处）"""
    for r, cid in enumerate(ids, 1):
        if any(cid.startswith(p) for p in relevant):
            return r
    return None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(1, math.ceil(len(ordered) * pct)) - 1
    return round(ordered[min(idx, len(ordered) - 1)], 1)


def evaluate(kb: KnowledgeBase, cases: list[dict], mode: str, k: int = 5, candidates: int = 15) -> dict:
    ranks, misses, latencies_ms = [], [], []
    for c in cases:
        t0 = time.perf_counter()
        ids = [h.chunk.id for h in kb.search(c["q"], top_k=k, mode=mode, candidates=candidates)]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        r = first_hit_rank(ids, c["relevant"])
        ranks.append(r)
        if r is None or r > 3:
            misses.append({"q": c["q"], "type": c["type"], "rank": r, "got": ids[:3]})
    n = len(cases)
    return {
        "mode": mode,
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@3": sum(r is not None and r <= 3 for r in ranks) / n,
        "hit@5": sum(r is not None for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "avg_ms": round(sum(latencies_ms) / max(1, n), 1),
        "p95_ms": _percentile(latencies_ms, 0.95),
        "by_type": {
            t: sum(1 / r for r, c in zip(ranks, cases) if r and c["type"] == t)
            / max(1, sum(c["type"] == t for c in cases))
            for t in sorted({c["type"] for c in cases})
        },
        "misses": misses,
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-misses", action="store_true")
    ap.add_argument("--rerank-model", default="", help="CrossEncoder 模型名（如 BAAI/bge-reranker-base）")
    ap.add_argument("--candidates", type=int, default=15, help="粗排候选数")
    ap.add_argument("--save", action="store_true", help="保存评测结果到 outputs/rag_eval/")
    args = ap.parse_args()

    s = Settings.from_env()
    rerank_model = args.rerank_model or (s.rerank_model if s.rerank_model.lower() != "none" else "")
    kb = KnowledgeBase(
        s.knowledge_dir,
        s.embed_model,
        PROJECT_ROOT / "outputs",
        pgvector_dsn=s.pgvector_dsn or None,
        rerank_model=rerank_model or None,
    )
    cases = load_cases()
    modes = ["bm25", "dense", "hybrid"]
    if kb.reranker is not None:
        modes += ["dense+rerank", "hybrid+rerank"]

    print(f"{len(cases)} 个问题，{len(kb.chunks)} 个块（candidates={args.candidates}）\n")
    types = sorted({c["type"] for c in cases})
    print(
        f"{'模式':14}{'Hit@1':>7}{'Hit@3':>7}{'Hit@5':>7}{'MRR':>7}{'Avg(ms)':>9}{'P95(ms)':>9}   "
        + "  ".join(f"MRR[{t}]" for t in types)
    )
    results = [evaluate(kb, cases, m, candidates=args.candidates) for m in modes]
    for r in results:
        print(
            f"{r['mode']:14}{r['hit@1']:7.2f}{r['hit@3']:7.2f}{r['hit@5']:7.2f}{r['mrr']:7.2f}"
            f"{r['avg_ms']:9.1f}{r['p95_ms']:9.1f}   "
            + "  ".join(f"{r['by_type'][t]:>10.2f}" for t in types)
        )
    if args.show_misses:
        for r in results:
            print(f"\n── {r['mode']} 未进前 3 ──")
            for m in r["misses"]:
                print(f"  [{m['type']}] {m['q']}  → 排名 {m['rank']}；前 3：{[g.split('#')[1][:16] for g in m['got']]}")
    if args.save:
        out_dir = PROJECT_ROOT / "outputs" / "rag_eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{datetime.now():%Y%m%d_%H%M%S}.json"
        payload = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "embed_model": s.embed_model,
            "rerank_model": rerank_model or None,
            "candidates": args.candidates,
            "cases": len(cases),
            "chunks": len(kb.chunks),
            "results": results,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n评测结果已保存：{out_path}")


if __name__ == "__main__":
    main()
