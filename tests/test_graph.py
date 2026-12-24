"""
LangGraph 版 Agent 测试：剧本式假 LLM + 进程内 MCP server，不联网。
重点测"人工审批"这道闸：批准才执行、拒绝不执行、审批前没有任何副作用。
"""
import os
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from wastewater_copilot.agent import McpToolbox
from wastewater_copilot.graph import build_graph, run_turn
from wastewater_copilot.mcp_server import mcp

ACTION_LOG = Path(os.environ["COPILOT_ACTION_LOG"])
SUBMIT = {"as_of": "2026-04-08 14:00", "reason": "用户要求目标 pH 调整为 3.8", "ph_target": 3.8}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def ai(content="", *calls):
    return AIMessage(content, tool_calls=[{"name": n, "args": a, "id": i, "type": "tool_call"} for n, a, i in calls])


class ScriptedChat:
    def __init__(self, *replies):
        self.replies, self.seen, self.seen_tools = list(replies), [], []

    async def __call__(self, messages, tools):
        self.seen.append(list(messages))
        self.seen_tools.append(tools)
        return self.replies.pop(0)


def n_actions() -> int:
    return len(ACTION_LOG.read_text(encoding="utf-8").splitlines()) if ACTION_LOG.exists() else 0


async def never_ask(req):
    raise AssertionError(f"只读流程不应触发审批：{req}")


@pytest.mark.anyio
async def test_read_only_flow_needs_no_approval():
    chat = ScriptedChat(ai("", ("predict_hs_dosage", {"as_of": "2026-04-08 14:00"}, "c1")), ai("减酸"))
    async with McpToolbox(mcp) as tb:
        answer = await run_turn(build_graph(chat, tb), "t1", "14:00 为什么减酸", never_ask)
    assert answer == "减酸"
    tool_msg = chat.seen[1][-1]
    assert isinstance(tool_msg, ToolMessage) and "final_hs_per" in tool_msg.content


@pytest.mark.anyio
async def test_write_waits_for_approval_then_executes():
    chat = ScriptedChat(ai("", ("submit_hs_dosage", SUBMIT, "w1")), ai("已下发"))
    before = n_actions()
    seen = []

    async def approve(req):
        seen.append(req)
        assert n_actions() == before, "审批之前不能有任何下发"
        return {"approved": True}

    async with McpToolbox(mcp) as tb:
        graph = build_graph(chat, tb)
        await run_turn(graph, "t2", "按 3.8 下发", approve)
        state = graph.get_state({"configurable": {"thread_id": "t2"}}).values

    assert seen[0]["tool"] == "submit_hs_dosage" and seen[0]["args"]["ph_target"] == 3.8
    assert n_actions() == before + 1
    assert state["approvals"][0]["approved"] is True
    assert '"submitted": true' in chat.seen[1][-1].content or '"submitted":true' in chat.seen[1][-1].content
    assert "已经人工审批通过" in chat.seen[1][-1].content  # LLM 要知道审批已经发生，别再说"等待审批"


@pytest.mark.anyio
async def test_rejected_write_is_not_executed():
    chat = ScriptedChat(ai("", ("submit_hs_dosage", SUBMIT, "w1")), ai("已取消"))
    before = n_actions()

    async def reject(req):
        return {"approved": False, "comment": "夜班不允许改目标值"}

    async with McpToolbox(mcp) as tb:
        await run_turn(build_graph(chat, tb), "t3", "按 3.8 下发", reject)
    assert n_actions() == before
    last = chat.seen[1][-1]
    assert last.status == "error" and "夜班不允许改目标值" in last.content


@pytest.mark.anyio
async def test_mixed_calls_only_write_is_gated():
    """一次回复里同时有只读和写调用：只读照常执行，写的等审批，每个调用都有对应结果"""
    chat = ScriptedChat(ai("", ("get_data_overview", {}, "r1"), ("submit_hs_dosage", SUBMIT, "w1")), ai("好"))

    async def reject(req):
        return {"approved": False}

    async with McpToolbox(mcp) as tb:
        await run_turn(build_graph(chat, tb), "t4", "看数据并下发", reject)
    results = {m.tool_call_id: m.status for m in chat.seen[1] if isinstance(m, ToolMessage)}
    assert results == {"r1": "success", "w1": "error"}


@pytest.mark.anyio
async def test_thread_keeps_memory_across_turns():
    chat = ScriptedChat(ai("第一答"), ai("第二答"))
    async with McpToolbox(mcp) as tb:
        graph = build_graph(chat, tb)
        await run_turn(graph, "t5", "问题一", never_ask)
        await run_turn(graph, "t5", "问题二", never_ask)
    contents = [m.content for m in chat.seen[1]]
    assert "问题一" in contents and "第一答" in contents


@pytest.mark.anyio
async def test_max_steps_brake():
    loop = [ai("", ("get_data_overview", {}, f"c{i}")) for i in range(2)]
    chat = ScriptedChat(*loop, ai("收手了"))
    async with McpToolbox(mcp) as tb:
        answer = await run_turn(build_graph(chat, tb, max_steps=2), "t6", "一直查", never_ask)
    assert answer == "收手了" and chat.seen_tools[-1] == []


@pytest.mark.anyio
async def test_invalid_json_args_reported_back():
    bad = AIMessage("", invalid_tool_calls=[{"name": "query_sensor_data", "args": "{bad", "id": "x1",
                                             "error": None, "type": "invalid_tool_call"}])
    chat = ScriptedChat(bad, ai("改正"))
    async with McpToolbox(mcp) as tb:
        await run_turn(build_graph(chat, tb), "t7", "查", never_ask)
    assert "不是合法 JSON" in chat.seen[1][-1].content
