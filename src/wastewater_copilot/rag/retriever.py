"""
检索：BM25（关键词）+ 向量（SQLite / pgvector 增量存储）+ RRF 融合 + 可选 CrossEncoder 重排。

两阶段检索直觉：
- 粗排（BM25 / 双塔向量 / RRF）：分别编码或按词打分，速度快，适合快速召回 Top-N 候选
- 精排（CrossEncoder）：把「问题 + 候选段落」拼在一起联合编码，逐词交互打分，
  通常比双塔更准，但延迟更高，只适合对粗排出的十几条候选重排
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import logging
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

from .chunking import Chunk, load_corpus
from .reranker import CrossEncoderReranker
from .store import PgVectorStore, SqliteVectorStore, SyncStats, VectorStore

RRF_K = 60  # RRF 常数：越大，排名靠后的结果权重下降越平缓。60 是论文里的经验值
DEFAULT_MODE = "dense"

# ── 分词：中文没有空格，BM25 的"词"要靠分词器切出来 ─────────────────────

_jieba_ready = False
_TOKEN_OK = re.compile(r"[\w一-鿿]")
STOPWORDS = set(
    "的 了 是 在 和 与 及 或 也 就 都 而 被 把 这 那 个 吗 呢 吧 啊 会 要 有 为 对 从 到 上 下 中 时 后 前 怎么 什么 为什么 如何 多少 哪些 是否".split()
)


def _domain_words() -> list[str]:
    from ..data.schema import FIELDS

    terms = [
        "吨水药耗", "均值限幅", "步长限幅", "去趋势", "双氧水", "硫酸亚铁", "浓硫酸", "芬顿", "羟基自由基",
        "反应区", "加酸", "减酸", "目标pH", "探头", "钝化", "回放", "下发", "单位双氧水", "去除量", "维保",
    ]
    return list(FIELDS) + terms


def tokenize(text: str) -> list[str]:
    global _jieba_ready
    import jieba

    if not _jieba_ready:
        jieba.setLogLevel(logging.WARNING)
        for w in _domain_words():
            jieba.add_word(w, freq=50000)
        _jieba_ready = True
    toks = jieba.lcut_for_search(text.lower())
    return [t for t in toks if len(t) > 1 and _TOKEN_OK.search(t) and t not in STOPWORDS]


class BM25:
    """Okapi BM25，30 行。k1 控制词频饱和，b 控制长文档惩罚"""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = np.array([len(d) for d in docs], dtype=float)
        self.avg = self.lens.mean() if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tfs))
        if not self.tfs or self.avg == 0:
            return s
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            tf = np.array([d.get(t, 0) for d in self.tfs], dtype=float)
            s += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens / self.avg))
        return s


class DenseIndex:
    """向量检索：支持 SQLite 本地增量库或 PostgreSQL pgvector 后端。"""

    def __init__(
        self,
        directory: Path,
        model_name: str,
        cache_dir: Path,
        *,
        store: VectorStore | None = None,
        pgvector_dsn: str | None = None,
        embed_fn=None,
        query_embed_fn=None,
    ):
        self.model_name = model_name
        self.model = None
        if embed_fn is None or query_embed_fn is None:
            from fastembed import TextEmbedding

            self.model = TextEmbedding(model_name, cache_dir=str(cache_dir / "models"))
        self._embed_fn = embed_fn
        self._query_embed_fn = query_embed_fn

        if store is not None:
            self.store: VectorStore = store
        elif pgvector_dsn:
            self.store = PgVectorStore(pgvector_dsn, model_name=model_name)
        else:
            safe = model_name.replace("/", "_")
            self.store = SqliteVectorStore(cache_dir / "rag_index" / f"{safe}.sqlite3", model_name=model_name)

        self._cached_ids: list[str] = []
        self._cached_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.last_sync = self.sync(directory)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if self._embed_fn is not None:
            return np.asarray(self._embed_fn(texts), dtype=np.float32)
        return np.asarray(list(self.model.embed(texts)), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if self._query_embed_fn is not None:
            return np.asarray(self._query_embed_fn(query), dtype=np.float32).ravel()
        return np.asarray(next(iter(self.model.query_embed([query]))), dtype=np.float32).ravel()

    def sync(self, directory: Path) -> SyncStats:
        stats = self.store.sync(directory, self.embed_documents)
        self.last_sync = stats
        if isinstance(self.store, SqliteVectorStore):
            self._cached_ids, self._cached_matrix = self.store.load_vectors()
        return stats

    def search_ids(self, query: str, top_k: int) -> list[tuple[str, float]]:
        q = self.embed_query(query)
        if isinstance(self.store, SqliteVectorStore):
            if not self._cached_ids:
                return []
            scores = self._cached_matrix @ q
            order = np.argsort(-scores, kind="stable")[:top_k]
            return [(self._cached_ids[int(i)], float(scores[int(i)])) for i in order]
        return self.store.search_dense(q, top_k)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict

    def to_dict(self, max_chars: int | None = None) -> dict:
        c = self.chunk
        text = c.text if max_chars is None or len(c.text) <= max_chars else c.text[:max_chars] + "…"
        out = {
            "id": c.id,
            "citation": c.citation,
            "text": text,
            "score": round(self.score, 4),
            "reviewed": c.meta.get("reviewed", False),
            "source_type": c.meta.get("source_type", ""),
            "ranks": self.ranks,
        }
        if "version" in c.meta:
            out["version"] = c.meta["version"]
        return out


def _ranking(scores: np.ndarray, positive_only: bool) -> list[int]:
    order = np.argsort(-scores, kind="stable")
    return [int(i) for i in order if not positive_only or scores[i] > 0]


class KnowledgeBase:
    MODES = ("hybrid", "bm25", "dense", "dense+rerank", "hybrid+rerank")

    def __init__(
        self,
        directory: Path,
        embed_model: str | None,
        cache_dir: Path,
        *,
        pgvector_dsn: str | None = None,
        rerank_model: str | None = None,
        store: VectorStore | None = None,
        embed_fn=None,
        query_embed_fn=None,
        reranker=None,
    ):
        self.directory = Path(directory)
        self.cache_dir = Path(cache_dir)
        self.dense: DenseIndex | None = None
        self.dense_error = ""
        self.reranker = reranker
        self.rerank_error = ""
        self._doc_hashes: dict[str, str] = {}
        self.last_sync: SyncStats | None = None

        dsn = pgvector_dsn if pgvector_dsn is not None else (os.getenv("COPILOT_PGVECTOR_DSN") or None)
        if store is not None or (embed_model and embed_model.lower() != "none"):
            try:
                self.dense = DenseIndex(
                    self.directory,
                    embed_model or "custom",
                    self.cache_dir,
                    store=store,
                    pgvector_dsn=dsn,
                    embed_fn=embed_fn,
                    query_embed_fn=query_embed_fn,
                )
            except Exception as e:
                self.dense_error = f"{type(e).__name__}: {e}"
                print(f"[rag] 向量模型不可用，退化为 BM25：{self.dense_error}", file=sys.stderr)

        if self.reranker is None and rerank_model and rerank_model.lower() != "none":
            try:
                self.reranker = CrossEncoderReranker(rerank_model, self.cache_dir)
            except Exception as e:
                self.rerank_error = f"{type(e).__name__}: {e}"
                print(f"[rag] 重排模型不可用，退化为粗排：{self.rerank_error}", file=sys.stderr)

        self._refresh_chunks(sync_store=False)
        if not self.chunks:
            raise ValueError(f"知识库目录 {directory} 下没有 .md 文档")

    def _refresh_chunks(self, sync_store: bool) -> SyncStats:
        if self.dense is not None:
            stats = self.dense.sync(self.directory) if sync_store else self.dense.last_sync
            self.chunks = self.dense.store.load_chunks()
        else:
            scanned = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(self.directory.glob("*.md"))}
            added = tuple(sorted(set(scanned) - set(self._doc_hashes)))
            deleted = tuple(sorted(set(self._doc_hashes) - set(scanned)))
            updated = tuple(sorted(d for d in set(scanned) & set(self._doc_hashes) if scanned[d] != self._doc_hashes[d]))
            unchanged = tuple(sorted(d for d in set(scanned) & set(self._doc_hashes) if scanned[d] == self._doc_hashes[d]))
            self._doc_hashes = scanned
            self.chunks = load_corpus(self.directory)
            stats = SyncStats(added=added, updated=updated, deleted=deleted, unchanged=unchanged,
                              embedded_chunks=0, total_chunks=len(self.chunks))
        self._id_to_index = {c.id: idx for idx, c in enumerate(self.chunks)}
        self.bm25 = BM25([tokenize(c.context_text) for c in self.chunks])
        self.last_sync = stats
        return stats

    def sync(self) -> SyncStats:
        """扫描知识库目录并执行文档级增量同步，确保旧版本块退出召回。"""
        return self._refresh_chunks(sync_store=True)

    def search(self, query: str, top_k: int = 5, mode: str = DEFAULT_MODE, candidates: int = 20) -> list[Hit]:
        if mode not in self.MODES:
            raise ValueError(f"mode 只能是 {self.MODES}")

        use_rerank = mode.endswith("+rerank")
        base_mode = mode[:-7] if use_rerank else mode
        if base_mode != "bm25" and self.dense is None:
            base_mode = "bm25"

        rankings: dict[str, list[int]] = {}
        if base_mode in ("hybrid", "bm25"):
            rankings["bm25"] = _ranking(self.bm25.scores(tokenize(query)), positive_only=True)[:candidates]
        if base_mode in ("hybrid", "dense"):
            dense_hits = self.dense.search_ids(query, top_k=candidates)
            rankings["dense"] = [
                self._id_to_index[cid] for cid, _ in dense_hits if cid in self._id_to_index
            ]

        fused: dict[int, float] = {}
        for ranked in rankings.values():
            for r, i in enumerate(ranked, 1):
                fused[i] = fused.get(i, 0.0) + 1 / (RRF_K + r)

        pos = {name: {i: r for r, i in enumerate(ranked, 1)} for name, ranked in rankings.items()}
        ordered_candidates = sorted(fused, key=lambda i: -fused[i])[:candidates]

        if use_rerank and self.reranker is not None and ordered_candidates:
            cand_texts = [self.chunks[i].context_text for i in ordered_candidates]
            rerank_scores = self.reranker.score(query, cand_texts)
            paired = sorted(
                zip(ordered_candidates, rerank_scores),
                key=lambda item: (-item[1], -fused[item[0]]),
            )[:top_k]
            return [
                Hit(
                    self.chunks[idx],
                    float(score),
                    {**{name: p.get(idx) for name, p in pos.items()}, "rerank": rank},
                )
                for rank, (idx, score) in enumerate(paired, 1)
            ]

        best = ordered_candidates[:top_k]
        return [Hit(self.chunks[i], fused[i], {name: p.get(i) for name, p in pos.items()}) for i in best]

    def documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for c in self.chunks:
            d = docs.setdefault(
                c.doc,
                {
                    "doc": c.doc,
                    "title": c.title,
                    "chunks": 0,
                    "version": c.meta.get("version", 1),
                    "reviewed": c.meta.get("reviewed", False),
                    "source_type": c.meta.get("source_type", ""),
                    "source": c.meta.get("source", ""),
                },
            )
            d["chunks"] += 1
        return list(docs.values())
