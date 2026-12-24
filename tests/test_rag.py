"""
RAG 测试：切块、分词、BM25、知识库检索，以及"检索质量门槛"——
评测集上的指标掉到门槛以下就让测试失败，防止改文档/改切块时检索悄悄变差（回归测试）。
"""
import pytest

from wastewater_copilot.config import PROJECT_ROOT, Settings
from wastewater_copilot.rag import BM25, KnowledgeBase, chunk_markdown, tokenize
from wastewater_copilot.rag.evaluate import evaluate, first_hit_rank, load_cases
from wastewater_copilot.tools import Toolkit, ToolInputError

DOC = """---
title: 测试文档
reviewed: false
---

# 测试文档

## 第一节

第一节正文。

### 子节

| a | b |
|---|---|
| 1 | 2 |

## 第二节

""" + "很长的段落。" * 60 + "\n\n" + "另一个很长的段落。" * 40


def test_chunking_keeps_heading_path_and_meta():
    chunks = chunk_markdown(DOC, "test")
    sections = [c.section for c in chunks]
    assert sections[:2] == ["第一节", "第一节 > 子节"]
    assert chunks[0].meta["reviewed"] is False and chunks[0].title == "测试文档"
    assert chunks[1].text.count("|") == 9            # 表格完整保留
    assert chunks[1].context_text.startswith("测试文档 > 第一节 > 子节")
    assert chunks[1].citation == "《测试文档》§第一节 > 子节"


def test_long_section_is_split_on_paragraphs():
    second = [c for c in chunk_markdown(DOC, "test", max_chars=500) if c.section == "第二节"]
    assert len(second) == 2 and all(len(c.text) <= 500 for c in second)
    assert len({c.id for c in second}) == 2            # id 唯一


def test_domain_words_are_not_split():
    toks = tokenize("in1_ph 触发了均值限幅")
    assert "in1_ph" in toks and "均值限幅" in toks
    assert all(len(t) > 1 for t in toks)


def test_bm25_prefers_rare_terms():
    bm = BM25([["钝化", "探头"], ["探头", "流量"], ["流量", "均值"]])
    s = bm.scores(["钝化", "探头"])
    assert s.argmax() == 0 and s[2] == 0


@pytest.fixture(scope="module")
def kb_bm25():
    return KnowledgeBase(Settings.from_env().knowledge_dir, None, PROJECT_ROOT / "outputs")


@pytest.fixture(scope="module")
def kb_full():
    s = Settings.from_env()
    kb = KnowledgeBase(s.knowledge_dir, s.embed_model, PROJECT_ROOT / "outputs")
    if kb.dense is None:
        pytest.skip(f"向量模型不可用：{kb.dense_error}")
    return kb


def test_falls_back_to_bm25_without_model(kb_bm25):
    hits = kb_bm25.search("fenton3_ph 可靠吗", top_k=3, mode="dense")   # 要 dense 但没有模型 → 自动退化
    assert hits and hits[0].chunk.id.startswith("传感器与数据质量#pH 探头的位置与可信度 > fenton3_ph")
    assert set(hits[0].ranks) == {"bm25"}


def test_hit_rank_uses_id_prefix():
    assert first_hit_rank(["a#x#0", "b#y#0"], ["b#y"]) == 2
    assert first_hit_rank(["a#x#0"], ["b"]) is None


# ── 检索质量门槛（回归测试）：门槛略低于当前实测值，留一点余量 ──

def test_bm25_quality_gate(kb_bm25):
    r = evaluate(kb_bm25, load_cases(), "bm25")
    assert r["hit@5"] >= 0.80, r["misses"]


def test_dense_quality_gate(kb_full):
    r = evaluate(kb_full, load_cases(), "dense")
    assert r["hit@3"] >= 0.85 and r["mrr"] >= 0.75, r["misses"]


def test_toolkit_search_knowledge_shape():
    tk = Toolkit()
    out = tk.search_knowledge("为什么 pH 高于目标还在减酸", top_k=3)
    assert len(out["hits"]) == 3
    h = out["hits"][0]
    assert h["citation"].startswith("《硫酸加药控制逻辑》") and isinstance(h["reviewed"], bool)
    with pytest.raises(ToolInputError):
        tk.search_knowledge("  ")


def _toy_embed_texts(texts: list[str]):
    import numpy as np

    vocab = ["alpha_old", "beta_new", "constant", "pump", "ph"]
    rows = []
    for text in texts:
        low = text.lower()
        vec = np.array([1.0 if tok in low else 0.0 for tok in vocab], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        rows.append(vec / norm if norm > 0 else np.ones(len(vocab), dtype=np.float32) / (len(vocab) ** 0.5))
    return np.vstack(rows)


def test_incremental_sync_updates_only_changed_doc_and_evicts_old_version(tmp_path):
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    doc_a = kb_dir / "doc_a.md"
    doc_b = kb_dir / "doc_b.md"
    doc_a.write_text("# 工艺规程A\n\n## 口令\n\n旧版本关键词 ALPHA_OLD。\n", encoding="utf-8")
    doc_b.write_text("# 工艺规程B\n\n## 常量\n\n保持不变的 CONSTANT 说明。\n", encoding="utf-8")

    embed_calls: list[list[str]] = []

    def counting_embed(texts: list[str]):
        embed_calls.append(list(texts))
        return _toy_embed_texts(texts)

    kb = KnowledgeBase(
        kb_dir,
        "toy-embed",
        tmp_path / "cache",
        embed_fn=counting_embed,
        query_embed_fn=lambda q: _toy_embed_texts([q])[0],
    )
    assert kb.last_sync.added == ("doc_a", "doc_b")
    assert kb.last_sync.embedded_chunks == 2
    assert kb.dense.store.document_versions() == {"doc_a": 1, "doc_b": 1}

    # 仅更新 doc_a：doc_b 不应被重新嵌入，旧内容 ALPHA_OLD 必须彻底退出召回
    embed_calls.clear()
    doc_a.write_text("# 工艺规程A\n\n## 口令\n\n新版本关键词 BETA_NEW。\n", encoding="utf-8")
    stats = kb.sync()
    assert stats.updated == ("doc_a",)
    assert stats.unchanged == ("doc_b",)
    assert stats.embedded_chunks == 1
    assert len(embed_calls) == 1
    assert kb.dense.store.document_versions() == {"doc_a": 2, "doc_b": 1}

    assert all("ALPHA_OLD" not in h.chunk.text for h in kb.search("ALPHA_OLD", top_k=5, mode="bm25"))
    assert all("ALPHA_OLD" not in h.chunk.text for h in kb.search("ALPHA_OLD", top_k=5, mode="dense"))

    new_hits = kb.search("BETA_NEW", top_k=3, mode="dense")
    assert new_hits and "BETA_NEW" in new_hits[0].chunk.text
    assert new_hits[0].to_dict()["version"] == 2

    # 删除 doc_b 后应从存储与索引彻底移除
    doc_b.unlink()
    del_stats = kb.sync()
    assert del_stats.deleted == ("doc_b",)
    assert kb.dense.store.document_versions() == {"doc_a": 2}
    assert all(c.doc != "doc_b" for c in kb.chunks)


def test_pgvector_store_incremental_sync_and_cosine_sql(tmp_path):
    import numpy as np
    from wastewater_copilot.rag.store import PgVectorStore

    sql_log: list[str] = []
    state = {"meta": {}, "docs": {}, "chunks": {}}

    class FakeCursor:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def execute(self, sql, params=None):
            norm = " ".join(sql.split())
            sql_log.append(norm)
            if norm.startswith("SELECT value FROM rag_meta"):
                v = state["meta"].get("embed_model")
                self._rows = [(v,)] if v is not None else []
            elif norm.startswith("INSERT INTO rag_meta"):
                state["meta"]["embed_model"] = params[0]
            elif norm.startswith("SELECT doc, content_hash, version FROM rag_documents"):
                self._rows = [(d, h, v) for d, (h, v) in state["docs"].items()]
            elif norm.startswith("DELETE FROM rag_chunks WHERE doc = %s"):
                state["chunks"] = {cid: row for cid, row in state["chunks"].items() if row["doc"] != params[0]}
            elif norm.startswith("DELETE FROM rag_documents WHERE doc = %s"):
                state["docs"].pop(params[0], None)
            elif norm.startswith("INSERT INTO rag_chunks"):
                cid, doc, ver, title, sec, text, ctx, meta_json, vec_lit = params
                vec = np.fromstring(vec_lit.strip("[]"), sep=",", dtype=np.float32)
                state["chunks"][cid] = {
                    "chunk_id": cid, "doc": doc, "version": ver, "title": title,
                    "section": sec, "text": text, "meta_json": meta_json, "vec": vec,
                }
            elif norm.startswith("INSERT INTO rag_documents"):
                doc, digest, ver, _updated_at, _cnt = params
                state["docs"][doc] = (digest, ver)
            elif norm.startswith("SELECT COUNT(*) FROM rag_chunks"):
                self._rows = [(len(state["chunks"]),)]
            elif norm.startswith("SELECT chunk_id, 1 - (embedding <=>"):
                q = np.fromstring(params[0].strip("[]"), sep=",", dtype=np.float32)
                scored = [(cid, float(row["vec"] @ q)) for cid, row in state["chunks"].items()]
                scored.sort(key=lambda item: -item[1])
                self._rows = scored[: params[2]]
            elif norm.startswith("SELECT doc, version FROM rag_documents"):
                self._rows = sorted((d, v) for d, (_, v) in state["docs"].items())

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class FakeConn:
        def cursor(self):
            return FakeCursor()

        def commit(self):
            pass

        def close(self):
            pass

    kb_dir = tmp_path / "pg_kb"
    kb_dir.mkdir()
    doc = kb_dir / "guide.md"
    doc.write_text("# 指南\n\n## 第一条\n\nALPHA_OLD 规则。\n", encoding="utf-8")

    store = PgVectorStore("postgresql://fake", "toy", vector_dim=5, connect_fn=lambda dsn: FakeConn())
    first = store.sync(kb_dir, _toy_embed_texts)
    assert first.added == ("guide",)
    assert store.document_versions() == {"guide": 1}
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in s for s in sql_log)

    doc.write_text("# 指南\n\n## 第一条\n\nBETA_NEW 规则。\n", encoding="utf-8")
    second = store.sync(kb_dir, _toy_embed_texts)
    assert second.updated == ("guide",)
    assert store.document_versions() == {"guide": 2}

    hits = store.search_dense(_toy_embed_texts(["BETA_NEW"])[0], top_k=3)
    assert hits and hits[0][0].startswith("guide#")
    assert any("<=>" in s for s in sql_log)


def test_cross_encoder_rerank_promotes_relevant_candidate(tmp_path):
    kb_dir = tmp_path / "rerank_kb"
    kb_dir.mkdir()
    (kb_dir / "a.md").write_text("# 设备A\n\n## 故障\n\n水泵震动排查。\n", encoding="utf-8")
    (kb_dir / "b.md").write_text("# 设备B\n\n## 故障\n\n探头钝化排查。\n", encoding="utf-8")

    class FakeReranker:
        def score(self, query, docs):
            return [0.95 if "探头钝化" in d else 0.10 for d in docs]

    kb = KnowledgeBase(
        kb_dir,
        "toy-embed",
        tmp_path / "cache",
        embed_fn=_toy_embed_texts,
        query_embed_fn=lambda q: _toy_embed_texts([q])[0],
        reranker=FakeReranker(),
    )
    hits = kb.search("探头异常怎么办", top_k=2, mode="dense+rerank", candidates=5)
    assert hits[0].chunk.doc == "b"
    assert hits[0].ranks["rerank"] == 1
    assert "dense" in hits[0].ranks

    # 未配置 reranker 时自动降级回粗排，不报错
    kb_no_rerank = KnowledgeBase(
        kb_dir,
        "toy-embed",
        tmp_path / "cache2",
        embed_fn=_toy_embed_texts,
        query_embed_fn=lambda q: _toy_embed_texts([q])[0],
    )
    fallback_hits = kb_no_rerank.search("探头异常", top_k=2, mode="dense+rerank")
    assert len(fallback_hits) == 2 and "rerank" not in fallback_hits[0].ranks
