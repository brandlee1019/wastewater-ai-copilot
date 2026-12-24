"""文档级增量向量存储：支持本地 SQLite 与 PostgreSQL pgvector 双后端。"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Callable, Iterable, Protocol

import numpy as np

from .chunking import Chunk, MAX_CHARS, chunk_markdown


@dataclass(frozen=True)
class SyncStats:
    """一次文档增量同步的统计结果。"""

    added: tuple[str, ...]
    updated: tuple[str, ...]
    deleted: tuple[str, ...]
    unchanged: tuple[str, ...]
    embedded_chunks: int
    total_chunks: int

    def to_dict(self) -> dict:
        return {
            "added": list(self.added),
            "updated": list(self.updated),
            "deleted": list(self.deleted),
            "unchanged": list(self.unchanged),
            "embedded_chunks": self.embedded_chunks,
            "total_chunks": self.total_chunks,
        }


EmbedFn = Callable[[list[str]], np.ndarray]


class VectorStore(Protocol):
    def sync(self, directory: Path, embed_fn: EmbedFn, max_chars: int = MAX_CHARS) -> SyncStats: ...
    def load_chunks(self) -> list[Chunk]: ...
    def search_dense(self, query_vector: np.ndarray, top_k: int) -> list[tuple[str, float]]: ...
    def document_versions(self) -> dict[str, int]: ...


def _scan_markdown_files(directory: Path) -> dict[str, tuple[str, str]]:
    """扫描目录下所有 Markdown 文件，返回 {doc: (content_hash, text)}。"""
    scanned: dict[str, tuple[str, str]] = {}
    for path in sorted(directory.glob("*.md")):
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        scanned[path.stem] = (digest, raw.decode("utf-8"))
    return scanned


def _format_pgvector(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    return "[" + ",".join(f"{float(x):.8f}" for x in arr) + "]"


def _chunk_from_row(chunk_id: str, doc: str, title: str, section: str, text: str,
                    meta_json: str, version: int) -> Chunk:
    meta = json.loads(meta_json) if meta_json else {}
    meta = {**meta, "version": version}
    return Chunk(id=chunk_id, doc=doc, title=title, section=section, text=text, meta=meta)


class SqliteVectorStore:
    """基于本地 SQLite 的文档级增量向量存储。"""

    def __init__(self, db_path: Path, model_name: str):
        self.db_path = Path(db_path)
        self.model_name = model_name
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_documents (
                    doc TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    section TEXT NOT NULL,
                    text TEXT NOT NULL,
                    context_text TEXT NOT NULL,
                    meta_json TEXT NOT NULL,
                    embedding BLOB NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc ON rag_chunks(doc)")

            row = conn.execute("SELECT value FROM rag_meta WHERE key = 'embed_model'").fetchone()
            if row is not None and row[0] != self.model_name:
                # 切换了嵌入模型，旧向量空间不可混用，清空后全量重建
                conn.execute("DELETE FROM rag_chunks")
                conn.execute("DELETE FROM rag_documents")
            conn.execute(
                "INSERT OR REPLACE INTO rag_meta(key, value) VALUES ('embed_model', ?)",
                (self.model_name,),
            )

    def sync(self, directory: Path, embed_fn: EmbedFn, max_chars: int = MAX_CHARS) -> SyncStats:
        scanned = _scan_markdown_files(directory)
        now = datetime.now().isoformat(timespec="seconds")

        with closing(self._connect()) as conn:
            existing = {
                doc: (content_hash, version)
                for doc, content_hash, version in conn.execute(
                    "SELECT doc, content_hash, version FROM rag_documents"
                ).fetchall()
            }

        added: list[str] = []
        updated: list[str] = []
        unchanged: list[str] = []
        deleted = sorted(set(existing) - set(scanned))

        to_index: list[tuple[str, str, int, list[Chunk]]] = []
        for doc, (digest, text) in scanned.items():
            if doc not in existing:
                chunks = chunk_markdown(text, doc, max_chars=max_chars)
                to_index.append((doc, digest, 1, chunks))
                added.append(doc)
            elif existing[doc][0] != digest:
                chunks = chunk_markdown(text, doc, max_chars=max_chars)
                to_index.append((doc, digest, existing[doc][1] + 1, chunks))
                updated.append(doc)
            else:
                unchanged.append(doc)

        embedded_chunks = 0
        encoded_batches: list[tuple[str, str, int, list[Chunk], np.ndarray]] = []
        for doc, digest, version, chunks in to_index:
            if chunks:
                vectors = np.asarray(embed_fn([c.context_text for c in chunks]), dtype=np.float32)
                embedded_chunks += len(chunks)
            else:
                vectors = np.empty((0, 0), dtype=np.float32)
            encoded_batches.append((doc, digest, version, chunks, vectors))

        with closing(self._connect()) as conn, conn:
            for doc in deleted:
                conn.execute("DELETE FROM rag_chunks WHERE doc = ?", (doc,))
                conn.execute("DELETE FROM rag_documents WHERE doc = ?", (doc,))
            for doc, digest, version, chunks, vectors in encoded_batches:
                conn.execute("DELETE FROM rag_chunks WHERE doc = ?", (doc,))
                for chunk, vec in zip(chunks, vectors):
                    meta = {**chunk.meta, "version": version}
                    conn.execute(
                        """
                        INSERT INTO rag_chunks(
                            chunk_id, doc, version, title, section, text, context_text, meta_json, embedding
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.id,
                            doc,
                            version,
                            chunk.title,
                            chunk.section,
                            chunk.text,
                            chunk.context_text,
                            json.dumps(meta, ensure_ascii=False),
                            vec.astype(np.float32).tobytes(),
                        ),
                    )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO rag_documents(doc, content_hash, version, updated_at, chunk_count)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (doc, digest, version, now, len(chunks)),
                )
            total_chunks = conn.execute("SELECT COUNT(*) FROM rag_chunks").fetchone()[0]

        return SyncStats(
            added=tuple(sorted(added)),
            updated=tuple(sorted(updated)),
            deleted=tuple(deleted),
            unchanged=tuple(sorted(unchanged)),
            embedded_chunks=embedded_chunks,
            total_chunks=int(total_chunks),
        )

    def load_chunks(self) -> list[Chunk]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, doc, title, section, text, meta_json, version
                FROM rag_chunks
                ORDER BY doc, chunk_id
                """
            ).fetchall()
        return [_chunk_from_row(*row) for row in rows]

    def load_vectors(self) -> tuple[list[str], np.ndarray]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT chunk_id, embedding FROM rag_chunks ORDER BY doc, chunk_id"
            ).fetchall()
        if not rows:
            return [], np.empty((0, 0), dtype=np.float32)
        ids = [r[0] for r in rows]
        matrix = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        return ids, matrix

    def search_dense(self, query_vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        ids, matrix = self.load_vectors()
        if not ids:
            return []
        q = np.asarray(query_vector, dtype=np.float32).ravel()
        scores = matrix @ q
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(ids[int(i)], float(scores[int(i)])) for i in order]

    def document_versions(self) -> dict[str, int]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT doc, version FROM rag_documents ORDER BY doc").fetchall()
        return {doc: int(ver) for doc, ver in rows}


class PgVectorStore:
    """基于 PostgreSQL + pgvector 扩展的文档级增量向量存储。"""

    def __init__(
        self,
        dsn: str,
        model_name: str,
        *,
        vector_dim: int = 512,
        connect_fn: Callable[[str], object] | None = None,
    ):
        self.dsn = dsn
        self.model_name = model_name
        self.vector_dim = vector_dim
        self._connect_fn = connect_fn
        self._init_schema()

    def _connect(self):
        if self._connect_fn is not None:
            return self._connect_fn(self.dsn)
        import psycopg

        return psycopg.connect(self.dsn)

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS rag_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS rag_documents (
                        doc TEXT PRIMARY KEY,
                        content_hash TEXT NOT NULL,
                        version INTEGER NOT NULL,
                        updated_at TEXT NOT NULL,
                        chunk_count INTEGER NOT NULL
                    )
                    """
                )
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS rag_chunks (
                        chunk_id TEXT PRIMARY KEY,
                        doc TEXT NOT NULL,
                        version INTEGER NOT NULL,
                        title TEXT NOT NULL,
                        section TEXT NOT NULL,
                        text TEXT NOT NULL,
                        context_text TEXT NOT NULL,
                        meta_json TEXT NOT NULL,
                        embedding vector({self.vector_dim}) NOT NULL
                    )
                    """
                )
                cur.execute("CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc ON rag_chunks(doc)")
                cur.execute("SELECT value FROM rag_meta WHERE key = 'embed_model'")
                row = cur.fetchone()
                if row is not None and row[0] != self.model_name:
                    cur.execute("DELETE FROM rag_chunks")
                    cur.execute("DELETE FROM rag_documents")
                cur.execute(
                    """
                    INSERT INTO rag_meta(key, value) VALUES ('embed_model', %s)
                    ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
                    """,
                    (self.model_name,),
                )
            conn.commit()

    def sync(self, directory: Path, embed_fn: EmbedFn, max_chars: int = MAX_CHARS) -> SyncStats:
        scanned = _scan_markdown_files(directory)
        now = datetime.now().isoformat(timespec="seconds")

        with closing(self._connect()) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT doc, content_hash, version FROM rag_documents")
                existing = {doc: (digest, int(ver)) for doc, digest, ver in cur.fetchall()}

        added: list[str] = []
        updated: list[str] = []
        unchanged: list[str] = []
        deleted = sorted(set(existing) - set(scanned))

        to_index: list[tuple[str, str, int, list[Chunk]]] = []
        for doc, (digest, text) in scanned.items():
            if doc not in existing:
                to_index.append((doc, digest, 1, chunk_markdown(text, doc, max_chars=max_chars)))
                added.append(doc)
            elif existing[doc][0] != digest:
                to_index.append((doc, digest, existing[doc][1] + 1, chunk_markdown(text, doc, max_chars=max_chars)))
                updated.append(doc)
            else:
                unchanged.append(doc)

        embedded_chunks = 0
        encoded_batches: list[tuple[str, str, int, list[Chunk], np.ndarray]] = []
        for doc, digest, version, chunks in to_index:
            if chunks:
                vectors = np.asarray(embed_fn([c.context_text for c in chunks]), dtype=np.float32)
                embedded_chunks += len(chunks)
            else:
                vectors = np.empty((0, 0), dtype=np.float32)
            encoded_batches.append((doc, digest, version, chunks, vectors))

        with closing(self._connect()) as conn:
            with conn.cursor() as cur:
                for doc in deleted:
                    cur.execute("DELETE FROM rag_chunks WHERE doc = %s", (doc,))
                    cur.execute("DELETE FROM rag_documents WHERE doc = %s", (doc,))
                for doc, digest, version, chunks, vectors in encoded_batches:
                    cur.execute("DELETE FROM rag_chunks WHERE doc = %s", (doc,))
                    for chunk, vec in zip(chunks, vectors):
                        meta = {**chunk.meta, "version": version}
                        cur.execute(
                            """
                            INSERT INTO rag_chunks(
                                chunk_id, doc, version, title, section, text, context_text, meta_json, embedding
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                            """,
                            (
                                chunk.id,
                                doc,
                                version,
                                chunk.title,
                                chunk.section,
                                chunk.text,
                                chunk.context_text,
                                json.dumps(meta, ensure_ascii=False),
                                _format_pgvector(vec),
                            ),
                        )
                    cur.execute(
                        """
                        INSERT INTO rag_documents(doc, content_hash, version, updated_at, chunk_count)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (doc) DO UPDATE SET
                            content_hash = EXCLUDED.content_hash,
                            version = EXCLUDED.version,
                            updated_at = EXCLUDED.updated_at,
                            chunk_count = EXCLUDED.chunk_count
                        """,
                        (doc, digest, version, now, len(chunks)),
                    )
                cur.execute("SELECT COUNT(*) FROM rag_chunks")
                total_chunks = int(cur.fetchone()[0])
            conn.commit()

        return SyncStats(
            added=tuple(sorted(added)),
            updated=tuple(sorted(updated)),
            deleted=tuple(deleted),
            unchanged=tuple(sorted(unchanged)),
            embedded_chunks=embedded_chunks,
            total_chunks=total_chunks,
        )

    def load_chunks(self) -> list[Chunk]:
        with closing(self._connect()) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT chunk_id, doc, title, section, text, meta_json, version
                    FROM rag_chunks
                    ORDER BY doc, chunk_id
                    """
                )
                rows = cur.fetchall()
        return [_chunk_from_row(*row) for row in rows]

    def search_dense(self, query_vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        q_lit = _format_pgvector(query_vector)
        with closing(self._connect()) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT chunk_id, 1 - (embedding <=> %s::vector) AS similarity
                    FROM rag_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (q_lit, q_lit, top_k),
                )
                rows = cur.fetchall()
        return [(str(cid), float(score)) for cid, score in rows]

    def document_versions(self) -> dict[str, int]:
        with closing(self._connect()) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT doc, version FROM rag_documents ORDER BY doc")
                rows = cur.fetchall()
        return {str(doc): int(ver) for doc, ver in rows}
