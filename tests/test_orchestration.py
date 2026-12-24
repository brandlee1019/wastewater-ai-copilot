"""第 12 步测试：分步诊断规划、跨轮参数继承、上下文压缩与只读工具超时重试。"""
import asyncio

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
import pytest

from wastewater_copilot.graph import build_graph, run_turn
from wastewater_copilot.orchestration import (
    build_diagnosis_plan,
    missing_plan_steps,
    prepare_model_messages,
    update_task_context,
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_task_context_inherits_and_overrides_across_turns():
    t1 = [
        HumanMessage("请看 2026-04-08 14:00 目标 pH 3.8 的预测"),
        AIMessage("", tool_calls=[{"name": "predict_hs_dosage", "id": "c1",
                                   "args": {"as_of": "2026-04-08 14:00", "ph_target": 3.8}}]),
        ToolMessage("参考《硫酸加药控制逻辑》§方向判定，结论减酸", tool_call_id="c1", name="predict_hs_dosage"),
    ]
    ctx1 = update_task_context(t1)
    assert ctx1["as_of"] == "2026-04-08 14:00"
    assert ctx1["ph_target"] == 3.8
    assert "《硫酸加药控制逻辑》§方向判定" in ctx1["evidence_refs"]

    # 第 2 轮只改目标 pH，不重复写时间：as_of 继承，ph_target 覆盖
    t2 = [HumanMessage("如果把目标 pH 调到 3.6 呢？")]
    ctx2 = update_task_context(t2, ctx1)
    assert ctx2["as_of"] == "2026-04-08 14:00"
    assert ctx2["ph_target"] == 3.6
    assert ctx2["evidence_refs"] == ctx1["evidence_refs"]


def test_diagnosis_plan_tracks_missing_evidence():
    available = {"describe_fields", "get_history", "predict_hs_dosage", "search_knowledge"}
    # 简单提问不应触发复杂诊断清单
    assert build_diagnosis_plan("系统有哪些字段", available) == []

    # 跨工具诊断问题应生成 3 类取证步骤
    plan = build_diagnosis_plan("2026-04-08 14:00 pH 偏低是什么原因，结合历史工况、预测轨迹和工艺知识分析", available)
    assert [s["key"] for s in plan] == ["history", "prediction", "knowledge"]
    assert [s["key"] for s in missing_plan_steps(plan, {"get_history"})] == ["prediction", "knowledge"]
    assert missing_plan_steps(plan, {"get_history", "predict_hs_dosage", "search_knowledge"}) == []


def test_context_compression_shrinks_old_turns_and_preserves_tool_pairs():
    long_tool_payload = '{"as_of": "2026-04-08 14:00", "final_hs_per": 0.367, "rows": [' + ("1," * 1500) + "1]}"
    messages = [
        # 第 1 轮（较早轮次：将被折叠进早期对话摘要）
        HumanMessage("第 1 轮问题"),
        AIMessage("", tool_calls=[{"name": "get_history", "id": "t1", "args": {}}]),
        ToolMessage(long_tool_payload, tool_call_id="t1", name="get_history"),
        AIMessage("第 1 轮回答"),
        # 第 2 轮（保留轮次，但旧工具正文应被压缩）
        HumanMessage("第 2 轮问题"),
        AIMessage("", tool_calls=[{"name": "predict_hs_dosage", "id": "t2", "args": {}}]),
        ToolMessage(long_tool_payload, tool_call_id="t2", name="predict_hs_dosage"),
        AIMessage("第 2 轮回答"),
        # 第 3 轮（当前执行轮：工具正文必须保持完整）
        HumanMessage("第 3 轮追问"),
        AIMessage("", tool_calls=[{"name": "search_knowledge", "id": "t3", "args": {}}]),
        ToolMessage("当前轮完整证据正文 " + ("内容" * 300), tool_call_id="t3", name="search_knowledge"),
    ]
    compressed = prepare_model_messages(
        messages,
        system_prompt="SYS",
        task_context={"as_of": "2026-04-08 14:00", "ph_target": 3.8},
        enable_context_compression=True,
        keep_recent_turns=2,
        max_old_tool_chars=120,
    )
    sys_texts = "\n".join(m.content for m in compressed if isinstance(m, SystemMessage))
    assert "早期对话压缩摘要" in sys_texts and "第 1 轮问题" in sys_texts
    assert "当前会话继承参数" in sys_texts and "2026-04-08 14:00" in sys_texts

    # 第 2 轮的 tool_call 和 ToolMessage 必须成对存在，且正文已被压缩
    t2_msg = next(m for m in compressed if isinstance(m, ToolMessage) and m.tool_call_id == "t2")
    assert len(t2_msg.content) < len(long_tool_payload) // 4
    assert "0.367" in t2_msg.content

    # 当前第 3 轮的 ToolMessage 必须保持原样不截断
    t3_msg = next(m for m in compressed if isinstance(m, ToolMessage) and m.tool_call_id == "t3")
    assert len(t3_msg.content) > 500


@pytest.mark.anyio
async def test_read_only_timeout_retries_once_and_write_never_retries():
    calls = {"read": 0, "write": 0}

    class FlakyToolbox:
        tools = []
        read_only = {"get_history": True, "submit_hs_dosage": False}

        async def call(self, name, args):
            if name == "get_history":
                calls["read"] += 1
                if calls["read"] == 1:
                    await asyncio.sleep(0.2)  # 第一次超时
                return '{"rows": [1, 2]}', False
            calls["write"] += 1
            raise TimeoutError("写接口超时，状态未知")

    replies = iter([
        AIMessage("", tool_calls=[{"name": "get_history", "id": "r1", "args": {}}]),
        AIMessage("", tool_calls=[{"name": "submit_hs_dosage", "id": "w1",
                                   "args": {"as_of": "2026-04-08 14:00", "ph_target": 3.8, "reason": "test"}}]),
        AIMessage("处理完毕"),
    ])

    async def chat(messages, tools):
        return next(replies)

    async def approve(req):
        return {"approved": True}

    graph = build_graph(
        chat,
        FlakyToolbox(),
        enable_planner=True,
        enable_context_compression=True,
        read_only_retries=1,
        tool_timeout=0.05,
    )
    answer = await run_turn(graph, "retry-test", "测试超时重试", approve)
    assert answer == "处理完毕"
    assert calls["read"] == 2   # 只读工具超时后重试了 1 次并成功
    assert calls["write"] == 1  # 写工具超时后绝不自动重试
