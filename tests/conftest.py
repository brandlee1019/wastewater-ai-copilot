import os
import tempfile
from pathlib import Path

# 测试产生的工具调用不要混进真实的审计日志（含 stdio 子进程，它继承这个环境变量）
os.environ["COPILOT_TOOL_LOG"] = str(Path(tempfile.gettempdir()) / "copilot_test_mcp_calls.jsonl")
os.environ["COPILOT_ACTION_LOG"] = str(Path(tempfile.gettempdir()) / "copilot_test_actions.jsonl")
