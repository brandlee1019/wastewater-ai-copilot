"""可选 Langfuse 追踪。业务内容保留在本地。"""

import logging
import os
from contextlib import contextmanager
from functools import lru_cache

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _client():
    if os.getenv("COPILOT_LANGFUSE_ENABLED", "").lower() != "true":
        return None
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        logger.warning("Langfuse 缺少项目密钥，本次使用本地记录。")
        return None
    try:
        from langfuse import Langfuse

        return Langfuse(should_export_span=lambda span: span.name.startswith("copilot."))
    except Exception as error:
        logger.warning("Langfuse 初始化失败（%s），本次使用本地记录。", type(error).__name__)
        return None


def annotate(observation, **fields):
    if observation is not None:
        try:
            observation.update(**fields)
        except Exception as error:
            logger.warning("Langfuse 更新失败（%s）。", type(error).__name__)


@contextmanager
def observe(name, as_type="span", **fields):
    client = _client()
    if client is None:
        yield None
        return
    try:
        scope = client.start_as_current_observation(name=f"copilot.{name}", as_type=as_type, **fields)
        observation = scope.__enter__()
    except Exception as error:
        logger.warning("Langfuse 创建观测失败（%s）。", type(error).__name__)
        yield None
        return
    try:
        yield observation
    except BaseException as error:
        annotate(observation, level="ERROR", status_message=type(error).__name__)
        raise
    finally:
        try:
            # 只记录异常类型。异常原文可能含业务数据或上游响应。
            scope.__exit__(None, None, None)
        except Exception as error:
            logger.warning("Langfuse 结束观测失败（%s）。", type(error).__name__)


def flush():
    client = _client()
    if client is not None:
        try:
            client.flush()
        except Exception as error:
            logger.warning("Langfuse 批量发送失败（%s）。", type(error).__name__)
