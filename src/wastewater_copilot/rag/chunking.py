"""
文档 → 切块（chunk）。

为什么要切块：检索的单位是"一段话"而不是"一篇文档"。整篇文档太长，塞进上下文浪费 token，
而且向量化时一篇文档的多个主题会被平均成一个模糊的向量；切太碎又会丢掉上下文。

这里的策略（结构感知切块）：
1. 先按 Markdown 标题切成小节：作者写的标题就是最好的语义边界
2. 小节太长再按段落合并/拆分，单块不超过 MAX_CHARS；表格、代码块不拆
3. 每块带上"文档标题 > 各级小节标题"作为上下文前缀再去建索引
   （否则"## 排查步骤"这种块单独看不知道在排查什么）
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

MAX_CHARS = 500
HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    id: str                 # 稳定 id：文档名#小节路径#序号，用于引用和评测
    doc: str                # 文档名（文件名去掉扩展名）
    title: str
    section: str            # 小节路径，例如 "常见疑问 > 为什么改了目标 pH，下发值却没变"
    text: str               # 正文
    meta: dict = field(default_factory=dict, hash=False, compare=False)  # source_type / reviewed / source

    @property
    def context_text(self) -> str:
        """建索引用的文本：带上标题路径，让孤立的小段也有语境"""
        return f"{self.title} > {self.section}\n{self.text}" if self.section else f"{self.title}\n{self.text}"

    @property
    def citation(self) -> str:
        return f"《{self.title}》§{self.section}" if self.section else f"《{self.title}》"


def parse_front_matter(text: str) -> tuple[dict, str]:
    """极简 front matter：--- 包起来的 key: value 行。不引入 yaml 依赖"""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    meta = {}
    for line in text[3:end].strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            v = v.strip()
            meta[k.strip()] = {"true": True, "false": False}.get(v.lower(), v)
    return meta, text[end + 4:].lstrip("\n")


def _blocks(body: str) -> list[str]:
    """按空行切段落，但代码块（```）和表格（连续 | 行）保持完整"""
    blocks, cur, in_code = [], [], False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        if not line.strip() and not in_code:    # 当前行是空行 并且 不在代码块里 → 触发切块
            if cur:
                blocks.append("\n".join(cur))
                cur = []
            continue
        cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def _pack(blocks: list[str], max_chars: int) -> list[str]:
    """把段落依次装箱：装得下就合并，装不下另起一块（单个超长段落自成一块，不硬切句子）"""
    out, cur = [], ""
    for b in blocks:
        if cur and len(cur) + len(b) + 2 > max_chars:
            out.append(cur)
            cur = b
        else:
            cur = f"{cur}\n\n{b}" if cur else b # 在当前装好的箱中再附上后续的block
    if cur:
        out.append(cur)
    return out


def chunk_markdown(text: str, doc: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    """链路顶层入口函数，做出分片"""
    meta, body = parse_front_matter(text)
    title = meta.get("title", doc)

    sections: list[tuple[list[str], list[str]]] = []   # (标题路径, 正文行)
    path: list[str] = []
    lines: list[str] = []
    for line in body.splitlines():
        m = HEADING.match(line)
        if m:
            sections.append((list(path), lines))
            level, name = len(m.group(1)), m.group(2).strip()# 捕获标题#数量，捕获标题文本
            # 一级标题通常就是文档标题，不进路径
            path = path[:max(level - 2, 0)] + ([name] if level > 1 else []) # 标题路径
            lines = []
        else:
            lines.append(line)
    sections.append((list(path), lines))

    chunks = []
    for sec_path, sec_lines in sections:
        body_text = "\n".join(sec_lines).strip()
        if not body_text:
            continue
        section = " > ".join(sec_path)
        for i, piece in enumerate(_pack(_blocks(body_text), max_chars)):
            chunks.append(Chunk(id=f"{doc}#{section}#{i}", doc=doc, title=title, section=section,
                                text=piece, meta=meta))
    return chunks


def load_corpus(directory: Path, max_chars: int = MAX_CHARS) -> list[Chunk]:
    """对文件夹内所有md文件做分片"""
    chunks = []
    for path in sorted(directory.glob("*.md")):
        chunks += chunk_markdown(path.read_text(encoding="utf-8"), path.stem, max_chars)
    return chunks


def corpus_fingerprint(chunks: list[Chunk]) -> str:
    """语料指纹：文档一改，向量缓存自动失效"""
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.id.encode())
        h.update(c.context_text.encode())
    return h.hexdigest()[:16]
