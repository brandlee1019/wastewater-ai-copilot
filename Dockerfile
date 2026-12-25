# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    UV_SYSTEM_PYTHON=1 \
    COPILOT_PROJECT_ROOT=/app \
    COPILOT_HOST=0.0.0.0 \
    COPILOT_PORT=8765 \
    COPILOT_ALLOWED_HOSTS=*

WORKDIR /app

# LightGBM 在 Linux slim 镜像下需要 libgomp1；使用 uv 加速锁定依赖安装
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv pip install --no-cache ".[web,observability,postgres]"

# 非 root 用户运行，数据、模型、知识库与持久化输出目录通过卷挂载
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/outputs /app/knowledge /app/data /app/models \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/healthz', timeout=3)" || exit 1

CMD ["python", "-m", "wastewater_copilot.web", "--host", "0.0.0.0", "--port", "8765"]
