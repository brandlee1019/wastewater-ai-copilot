"""
Agent 循环测试：用"剧本式"假 LLM 代替 DeepSeek，不联网、不花钱、结果确定。
测的是循环本身的正确性（工具真的被调、结果真的回传、出错能自我纠正、会刹车），
而不是 LLM 聪不聪明——后者属于第 5 步的评测。
"""
import json

import pytest

from wastewater_copilot.agent import Agent, LLMTurn, McpToolbox, ToolCall
from wastewater_copilot.mcp_server import mcp


@pytest.fixture
def anyio_backend():
    return "asyncio"


class ScriptedLLM:
    """按剧本依次返回预设回复，同时记录每次看到的 messages，方便断言"""

    def __init__(self, *turns: LLMTurn):
        self.turns = list(turns)
        self.seen: list[list[dict]] = []
        self.seen_tools: list[list[dict]] = []

    async def complete(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        self.seen_tools.append(tools)
        return self.turns.pop(0)


def call(name, args, id="c1"):
    return ToolCall(id, name, json.dumps(args, ensure_ascii=False))


@pytest.mark.anyio
async def test_toolbox_exposes_openai_format():
    async with McpToolbox(mcp) as tb:
        names = {t["function"]["name"] for t in tb.tools}
        assert "predict_hs_dosage" in names
        fn = next(t["function"] for t in tb.tools if t["function"]["name"] == "predict_hs_dosage")
        assert "as_of" in fn["parameters"]["properties"] and fn["description"]


@pytest.mark.anyio
async def test_tool_result_is_fed_back():
    llm = ScriptedLLM(
        LLMTurn(None, [call("predict_hs_dosage", {"as_of": "2026-04-08 14:00"}, id="abc")]),
        LLMTurn("这次是加酸。"),
    )
    events = []
    async with McpToolbox(mcp) as tb:
        agent = Agent(llm, tb, on_event=events.append)
        answer = await agent.ask("14:00 为什么加酸？")

    assert answer == "这次是加酸。"
    # 第二次调 LLM 时，它必须看到：自己的工具调用 + 对应 id 的真实工具结果
    second = llm.seen[1]
    assert second[-2]["role"] == "assistant" and second[-2]["tool_calls"][0]["id"] == "abc"
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "abc"
    assert "final_hs_per" in json.loads(second[-1]["content"])
    assert [e.kind for e in events] == ["tool_call", "tool_result", "answer"]
    assert agent.usage["tool_calls"] == 1 and agent.usage["llm_calls"] == 2


@pytest.mark.anyio
async def test_errors_go_back_to_llm_for_self_correction():
    llm = ScriptedLLM(
        LLMTurn(None, [ToolCall("c1", "query_sensor_data", "{bad json")]),
        LLMTurn(None, [call("query_sensor_data", {"fields": ["ph"], "start": "2026-04-08 10:00",
                                                  "end": "2026-04-08 12:00"}, id="c2")]),
        LLMTurn("好的"),
    )
    async with McpToolbox(mcp) as tb:
        await Agent(llm, tb).ask("查一下 pH")
    assert "不是合法 JSON" in llm.seen[1][-1]["content"]
    assert "可用字段" in llm.seen[2][-1]["content"]  # 业务错误提示原样到达 LLM，它才能改对


@pytest.mark.anyio
async def test_parallel_tool_calls_each_get_a_result():
    llm = ScriptedLLM(
        LLMTurn(None, [call("describe_fields", {"names": ["in1_ph"]}, id="a"),
                       call("get_data_overview", {}, id="b")]),
        LLMTurn("完成"),
    )
    async with McpToolbox(mcp) as tb:
        await Agent(llm, tb).ask("介绍一下数据")
    tool_msgs = [m for m in llm.seen[1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["a", "b"]


@pytest.mark.anyio
async def test_max_steps_forces_answer_without_tools():
    loop = [LLMTurn(None, [call("get_data_overview", {}, id=f"c{i}")]) for i in range(3)]
    llm = ScriptedLLM(*loop, LLMTurn("基于已有信息的回答"))
    events = []
    async with McpToolbox(mcp) as tb:
        answer = await Agent(llm, tb, max_steps=3, on_event=events.append).ask("一直查")
    assert answer == "基于已有信息的回答"
    assert llm.seen_tools[-1] == []  # 最后一次收走了工具
    assert any(e.kind == "warning" for e in events)


@pytest.mark.anyio
async def test_multi_turn_keeps_memory():
    llm = ScriptedLLM(LLMTurn("第一答"), LLMTurn("第二答"))
    async with McpToolbox(mcp) as tb:
        agent = Agent(llm, tb)
        await agent.ask("问题一")
        await agent.ask("问题二")
    contents = [m["content"] for m in llm.seen[1]]
    assert "问题一" in contents and "第一答" in contents


@pytest.mark.anyio
async def test_handwritten_agent_cannot_write():
    """手写版没有审批环节：写工具不给 LLM 看，LLM 硬调也会被挡住"""
    llm = ScriptedLLM(
        LLMTurn(None, [call("submit_hs_dosage", {"as_of": "2026-04-08 14:00", "reason": "试图越权下发"})]),
        LLMTurn("无法下发"),
    )
    async with McpToolbox(mcp) as tb:
        await Agent(llm, tb).ask("下发")
    assert "submit_hs_dosage" not in {t["function"]["name"] for t in llm.seen_tools[0]}
    assert "不是可用的只读工具" in llm.seen[1][-1]["content"]
