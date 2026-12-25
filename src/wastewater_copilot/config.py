"""
统一配置：所有配置从环境变量（.env）读取，代码里不再出现任何密码。
"""
from dataclasses import dataclass, field
from pathlib import Path
import os

from dotenv import load_dotenv

def _detect_project_root() -> Path:
    env_root = os.getenv("COPILOT_PROJECT_ROOT")
    if env_root and env_root.strip():
        return Path(env_root).resolve()
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "pyproject.toml").exists():
        return pkg_root
    return Path.cwd().resolve()


PROJECT_ROOT = _detect_project_root()
load_dotenv(PROJECT_ROOT / ".env")


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    data_source: str = "csv"
    csv_paths: tuple[Path, ...] = ()
    model_dir: Path = PROJECT_ROOT / "models"
    log_dir: Path = PROJECT_ROOT / "data" / "sample" / "logs"
    allow_write: bool = False
    ph_target: float = 3.6
    db: dict = field(default_factory=dict)
    # LLM：DeepSeek 提供 OpenAI 兼容接口，密钥只从环境变量读，不进任何文件
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-flash"
    llm_api_key: str = field(default="", repr=False)
    # RAG：知识库目录 + 本地向量模型（"none" 关闭向量检索，只用 BM25）
    knowledge_dir: Path = PROJECT_ROOT / "knowledge"
    embed_model: str = "BAAI/bge-small-zh-v1.5"
    rerank_model: str = "none"
    pgvector_dsn: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        csv_raw = os.getenv(
            "COPILOT_CSV_PATHS",
            "data/sample/synthetic_telemetry.csv;"
            "data/sample/synthetic_telemetry.csv;"
            "data/sample/synthetic_telemetry.csv",
        )
        return cls(
            data_source=os.getenv("COPILOT_DATA_SOURCE", "csv").lower(),
            csv_paths=tuple(_resolve(p) for p in csv_raw.split(";") if p.strip()),
            model_dir=_resolve(os.getenv("COPILOT_MODEL_DIR", "models")),
            log_dir=_resolve(os.getenv("COPILOT_LOG_DIR", "data/sample/logs")),
            allow_write=os.getenv("COPILOT_ALLOW_WRITE", "false").lower() == "true",
            ph_target=float(os.getenv("COPILOT_PH_TARGET", "3.6")),
            db={
                "host": os.getenv("COPILOT_DB_HOST", ""),
                "user": os.getenv("COPILOT_DB_USER", ""),
                "password": os.getenv("COPILOT_DB_PASSWORD", ""),
                "database": os.getenv("COPILOT_DB_NAME", "wastewater_ops"),
                "charset": "utf8",
            },
            llm_base_url=os.getenv("COPILOT_LLM_BASE_URL", "https://api.deepseek.com"),
            llm_model=os.getenv("COPILOT_LLM_MODEL", "deepseek-flash"),
            llm_api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            knowledge_dir=_resolve(os.getenv("COPILOT_KNOWLEDGE_DIR", "knowledge")),
            embed_model=os.getenv("COPILOT_EMBED_MODEL", "BAAI/bge-small-zh-v1.5"),
            rerank_model=os.getenv("COPILOT_RERANK_MODEL", "none"),
            pgvector_dsn=os.getenv("COPILOT_PGVECTOR_DSN", ""),
        )
