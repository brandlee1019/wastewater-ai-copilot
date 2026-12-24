"""
MCP 协议层测试：站在"客户端"的角度，验证 LLM 实际能看到和拿到的东西。
- 进程内：Client(mcp) 直接连 server 对象，快
- stdio：真的拉起子进程，走和 Claude Code / Claude Desktop 一样的通道
"""
import json
import os
import sys

import pytest
from mcp import Client, StdioServerParameters

from wastewater_copilot.config import PROJECT_ROOT
from wastewater_copilot.mcp_server import mcp

EXPECTED_TOOLS = {"get_data_overview", "describe_fields", "query_sensor_data", "predict_hs_dosage",
                  "replay_hs_dosage", "estimate_lag", "search_algorithm_logs", "submit_hs_dosage",
                  "search_knowledge"}
WRITE_TOOLS = {"submit_hs_dosage"}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_tools_are_described_for_llm():
    async with Client(mcp) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    assert set(tools) == EXPECTED_TOOLS
    for t in tools.values():
        assert t.description and len(t.description) > 20, f"{t.name} 缺少描述"
        assert t.annotations.read_only_hint is (t.name not in WRITE_TOOLS)
        for name, prop in t.input_schema.get("properties", {}).items():
            assert prop.get("description"), f"{t.name}.{name} 缺少参数描述"


@pytest.mark.anyio
async def test_call_tool_returns_json():
    async with Client(mcp) as c:
        r = await c.call_tool("predict_hs_dosage", {"as_of": "2026-04-08 14:00"})
    assert not r.is_error
    assert "final_hs_per" in json.loads(r.content[0].text)


@pytest.mark.anyio
async def test_business_error_reaches_llm():
    """ToolInputError 必须翻译成 ToolError，否则 LLM 只看到 'Error executing tool'。"""
    async with Client(mcp) as c:
        r = await c.call_tool("query_sensor_data", {"fields": ["ph"], "start": "2026-04-08 10:00",
                                                    "end": "2026-04-08 12:00"})
    assert r.is_error and "可用字段" in r.content[0].text


@pytest.mark.anyio
async def test_schema_validation_rejects_bad_args():
    async with Client(mcp) as c:
        r = await c.call_tool("predict_hs_dosage", {"as_of": "2026-04-08 14:00", "ph_target": 9})
    assert r.is_error


@pytest.mark.anyio
async def test_resources_and_prompts():
    async with Client(mcp) as c:
        uris = {str(r.uri) for r in (await c.list_resources()).resources}
        fields = await c.read_resource("copilot://fields")
        prompt = await c.get_prompt("diagnose_dosing", {"time": "2026-04-08 14:00"})
    assert uris == {"copilot://fields", "copilot://process-overview", "copilot://knowledge"}
    assert "in1_ph" in fields.contents[0].text
    assert "predict_hs_dosage" in prompt.messages[0].content.text


@pytest.mark.anyio
async def test_stdio_end_to_end():
    # SDK 默认只把少数白名单环境变量传给子进程（防止密钥泄露给第三方 server），需要的要显式传
    params = StdioServerParameters(command=sys.executable, args=["-m", "wastewater_copilot.mcp_server"],
                                   cwd=str(PROJECT_ROOT), env={**os.environ})
    async with Client(params) as c:
        assert {t.name for t in (await c.list_tools()).tools} == EXPECTED_TOOLS
        r = await c.call_tool("get_data_overview", {})
    assert not r.is_error and json.loads(r.content[0].text)["total_rows"] > 0


@pytest.mark.anyio
async def test_tool_calls_are_audited(tmp_path, monkeypatch):
    """每次调用（成功或失败）都要记下工具名、完整参数（含默认值）、耗时。"""
    import wastewater_copilot.mcp_server as server
    log = tmp_path / "calls.jsonl"
    monkeypatch.setattr(server, "TOOL_LOG", log)
    async with Client(mcp) as c:
        await c.call_tool("predict_hs_dosage", {"as_of": "2026-04-08 14:00"})
        await c.call_tool("query_sensor_data", {"fields": ["ph"], "start": "2026-04-08 10:00",
                                                "end": "2026-04-08 12:00"})
    ok, bad = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert ok["tool"] == "predict_hs_dosage" and ok["ok"]
    assert ok["args"] == {"as_of": "2026-04-08 14:00", "ph_target": None, "last_hs": None}
    assert ok["result_chars"] > 0 and ok["ms"] >= 0
    assert bad["tool"] == "query_sensor_data" and not bad["ok"] and "可用字段" in bad["error"]
