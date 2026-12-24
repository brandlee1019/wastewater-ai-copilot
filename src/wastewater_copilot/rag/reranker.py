"""CrossEncoder 重排序：对粗排候选块做 query-document 联合编码精排。"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence


class CrossEncoderReranker:
    """基于 FastEmbed ONNX CrossEncoder 的本地重排器。"""

    def __init__(self, model_name: str, cache_dir: Path):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self.model = TextCrossEncoder(model_name=model_name, cache_dir=str(cache_dir / "models"))

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        return [float(s) for s in self.model.rerank(query, list(documents))]
