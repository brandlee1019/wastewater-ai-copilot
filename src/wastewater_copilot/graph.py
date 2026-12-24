"""
第 3 步：用 LangGraph 重写 Agent，并加上"写操作必须人工审批"。

第 2 步的 while 循环，在 LangGraph 里变成一张"状态图"：

            ┌──────────── 没有工具调用 ───────────→ END
            │
    START → agent ──── 只有只读工具 ──→ tools ──→ agent（回到 LLM）
            │                            ↑
            └──── 含写工具 ──→ approval ─┘
                               （interrupt：暂停，等人批准）

- 节点（node）= 一个函数：读 state，返回要更新的部分。agent 调 LLM，tools 执行工具，approval 等人审批
- 边（edge）= 下一步去哪。agent 之后走哪条边由 route_after_agent 决定 —— 这就是"路由"
- 状态（state）= 在节点之间流动的数据，这里主要是 messages（和第 2 步一样，就是对话历史）
- 检查点（checkpointer）= 每走一步把 state 存一份。有了它才能：暂停等人审批后接着跑；多轮对话；回溯任意一步

启动：
    python -m wastewater_copilot.graph                       # 多轮对话（遇到写操作会停下来问你）
    python -m wastewater_copilot.graph "把目标pH调到3.8，按 2026-04-08 14:00 的工况下发"
    python -m wastewater_copilot.graph --draw                # 打印 Mermaid 状态图
"""
from __future__ import annotations

import argparse
import asyncio
import json
from hashlib import sha256
from inspect import isawaitable
import operator
import sys
import uuid
from datetime import datetime
from typing import Annotated, Any, Awaitable, Callable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt

from .agent import MAX_TOOL_RESULT_CHARS, SYSTEM_PROMPT, McpToolbox
from .config import PROJECT_ROOT, Settings
from .observability import annotate, flush, observe
from .orchestration import build_diagnosis_plan, prepare_model_messages, update_task_context

GRAPH_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    "6. 你只能分析和建议，不能下发任何控制指令。",
    "6. 只有用户明确要求\"下发/应用/执行\"时才调用写工具 submit_hs_dosage，调用前先用 predict_hs_dosage 确认结果；\n"
    "   写操作会暂停等待人工审批，被拒绝后不要重试，向用户说明即可。")

# 模型 = 一个异步函数：(历史消息, 可用工具) → AIMessage。生产用 DeepSeek，测试塞剧本，图本身不关心
ChatFn = Callable[[list[BaseMessage], list[dict]], Awaitable[AIMessage]]


class AgentState(MessagesState):
    """MessagesState 自带 messages 字段，且更新方式是"追加"而不是"覆盖"（add_messages reducer）"""
    steps: int                                            # 本次提问已经执行了几轮工具
    approvals: Annotated[list[dict], operator.add]        # 审批记录，只追加不覆盖：谁在什么时候批了什么
    task_context: dict[str, Any]                          # 结构化会话上下文（时间、目标 pH、引用等跨轮继承）
    plan: list[dict[str, Any]]                            # 复杂诊断任务的分步取证清单


def make_deepseek_chat(settings: Settings) -> ChatFn:
    from langchain_openai import ChatOpenAI
    if not settings.llm_api_key:
        raise SystemExit("没有找到 DEEPSEEK_API_KEY 环境变量")
    llm = ChatOpenAI(model=settings.llm_model, base_url=settings.llm_base_url,
                     api_key=settings.llm_api_key, temperature=0.2)

    async def chat(messages, tools):
        with observe("model", "generation", model=settings.llm_model) as span:
            reply = await (llm.bind_tools(tools) if tools else llm).ainvoke(messages)
            usage = reply.usage_metadata or {}
            usage_details = {key: usage[f"{key}_tokens"] for key in ("input", "output", "total")
                             if f"{key}_tokens" in usage}
            annotate(span, usage_details=usage_details, metadata={"tool_calls": len(reply.tool_calls)})
            return reply
    return chat


def _pending_calls(state: AgentState) -> tuple[AIMessage, list[dict]]:
    """最后一条 AIMessage 里，还没有对应 ToolMessage 的工具调用"""
    msgs = state["messages"]
    i = max(k for k, m in enumerate(msgs) if isinstance(m, AIMessage))
    done = {m.tool_call_id for m in msgs[i + 1:] if isinstance(m, ToolMessage)}
    ai = msgs[i]
    calls = [*ai.tool_calls, *({"id": c["id"], "name": c["name"], "args": c.get("args"), "invalid": True}
                               for c in ai.invalid_tool_calls)]
    return ai, [c for c in calls if c["id"] not in done]


def _approval_request(message: AIMessage, call: dict) -> dict:
    request = {"tool": call["name"], "args": call["args"], "tool_call_id": call["id"]}
    payload = json.dumps([message.id, request], sort_keys=True, ensure_ascii=False)
    return {**request, "approval_id": sha256(payload.encode("utf-8")).hexdigest()}


def build_graph(chat: ChatFn, toolbox: McpToolbox, max_steps: int = 10, checkpointer=None,
                ph_target: float | None = None, *, enable_planner: bool = False,
                enable_context_compression: bool = False, keep_recent_turns: int = 2,
                read_only_retries: int = 1, tool_timeout: float | None = 30.0):
    def needs_approval(name: str) -> bool:
        return not toolbox.read_only.get(name, False)

    default_ph_target = Settings.from_env().ph_target if ph_target is None else ph_target

    # ── 节点 1：调 LLM ───────────────────────────────
    async def agent(state: AgentState) -> dict:
        messages = state["messages"]
        task_context = update_task_context(messages, state.get("task_context"))
        plan = list(state.get("plan") or [])
        if enable_planner and state.get("steps", 0) == 0:
            last_q = next((m.content for m in reversed(messages)
                           if isinstance(m, HumanMessage) and isinstance(m.content, str)), "")
            plan = build_diagnosis_plan(last_q, set(toolbox.read_only))

        if enable_planner or enable_context_compression:
            msgs = prepare_model_messages(
                messages,
                system_prompt=GRAPH_SYSTEM_PROMPT,
                task_context=task_context,
                plan=plan if enable_planner else None,
                enable_context_compression=enable_context_compression,
                keep_recent_turns=keep_recent_turns,
            )
        else:
            msgs = [SystemMessage(GRAPH_SYSTEM_PROMPT), *messages]

        tools = toolbox.tools
        if state.get("steps", 0) >= max_steps:  # 刹车：收走工具，逼它作答（只在这次调用里加提示，不写进历史）
            msgs.append(SystemMessage("工具调用次数已达上限，请基于已获得的信息直接回答，并说明还缺什么信息。"))
            tools = []
        reply = await chat(msgs, tools)
        submit_calls = [call for call in reply.tool_calls if call["name"] == "submit_hs_dosage"]
        for call in submit_calls:
            call["args"].pop("approval_id", None)
            if call["args"].get("ph_target") is None:
                call["args"]["ph_target"] = default_ph_target
        if any(needs_approval(call["name"]) for call in reply.tool_calls):
            # 使用工作流生成的消息 ID，避免模型重用调用 ID 时混淆两次操作。
            reply = reply.model_copy(update={"id": uuid.uuid4().hex})
        return {"messages": [reply], "task_context": task_context, "plan": plan}

    # ── 路由：agent 之后去哪 ─────────────────────────
    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        calls = [*last.tool_calls, *last.invalid_tool_calls]
        if not calls:
            return END
        return "approval" if any(needs_approval(c["name"]) for c in calls) else "tools"

    # ── 节点 2：人工审批 ─────────────────────────────
    async def approval(state: AgentState) -> dict:
        """
        interrupt() 会让整张图暂停，把 payload 交给调用方（CLI / Web）；人做完决定后用
        Command(resume=决定) 恢复，interrupt() 的返回值就是那个决定。
        注意：恢复时这个节点会【从头重新执行】，所以 interrupt 之前不能有副作用（不能先下发再问）。
        """
        message, calls = _pending_calls(state)
        rejected, records = [], []
        for c in calls:
            if not needs_approval(c["name"]) or c.get("invalid"):
                continue
            request = _approval_request(message, c)
            decision = interrupt(request)
            approved = (decision.get("approval_id") == request["approval_id"]
                        and decision.get("approved") is True)
            comment = decision.get("comment", "")
            records.append({**request, "approved": approved,
                            "comment": comment, "time": datetime.now().isoformat(timespec="seconds")})
            if not approved:
                rejected.append(ToolMessage(
                    f"人工审批拒绝了这次 {c['name']} 调用。审批意见：{comment or '无'}。不要重试，向用户说明。",
                    tool_call_id=c["id"], name=c["name"], status="error"))
        return {"messages": rejected, "approvals": records}

    # ── 节点 3：执行工具 ─────────────────────────────
    async def tools(state: AgentState) -> dict:
        message, calls = _pending_calls(state)
        approved = {a["approval_id"] for a in state.get("approvals", [])
                    if a["approved"] and "approval_id" in a}
        out = []
        for c in calls:
            approval_id = _approval_request(message, c)["approval_id"] if needs_approval(c["name"]) else None
            if c.get("invalid"):
                text, is_error = f"参数不是合法 JSON：{c['args']}。请重新生成参数。", True
            elif approval_id is not None and approval_id not in approved:
                text, is_error = f"{c['name']} 是写操作，未经人工批准，拒绝执行。", True  # 防御：按理到不了这里
            else:
                try:
                    args = c["args"]
                    if c["name"] == "submit_hs_dosage":
                        args = {**args, "approval_id": approval_id}
                    tool_name = c["name"] if c["name"] in toolbox.read_only else "unknown_tool"
                    kind = "retriever" if tool_name == "search_knowledge" else "tool"
                    is_read_only = bool(toolbox.read_only.get(c["name"], False))
                    attempts = 1 + (max(0, read_only_retries) if is_read_only else 0)
                    with observe(tool_name, kind) as span:
                        last_exc: Exception | None = None
                        for attempt in range(1, attempts + 1):
                            try:
                                if tool_timeout is not None:
                                    async with asyncio.timeout(tool_timeout):
                                        text, is_error = await toolbox.call(c["name"], args)
                                else:
                                    text, is_error = await toolbox.call(c["name"], args)
                                last_exc = None
                                if attempt > 1:
                                    annotate(span, metadata={"retried": attempt - 1})
                                break
                            except (TimeoutError, asyncio.TimeoutError, ConnectionError, OSError) as exc:
                                last_exc = exc
                                if attempt >= attempts:
                                    raise
                        if is_error:
                            annotate(span, level="ERROR", status_message="McpToolError")
                except Exception as e:
                    text, is_error = f"工具执行失败：{type(e).__name__}: {e}", True
                if approval_id in approved and not is_error:
                    # 让 LLM 知道审批已经发生过了（真实运行中它曾误报"已提交，等待审批"）
                    text = f"【已经人工审批通过，并已执行完毕】\n{text}"
            if len(text) > MAX_TOOL_RESULT_CHARS:
                text = text[:MAX_TOOL_RESULT_CHARS] + f"\n…（结果过长已截断，共 {len(text)} 字符，请缩小查询范围）"
            out.append(ToolMessage(text, tool_call_id=c["id"], name=c["name"], status="error" if is_error else "success"))
        next_ctx = update_task_context(out, state.get("task_context"))
        return {"messages": out, "steps": state.get("steps", 0) + 1, "task_context": next_ctx}

    g = StateGraph(AgentState)
    g.add_node("agent", agent)
    g.add_node("approval", approval)
    g.add_node("tools", tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent, ["tools", "approval", END])
    g.add_edge("approval", "tools")
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or InMemorySaver())


# ── 运行一轮：把"流式事件 + 审批暂停/恢复"封装起来，CLI 和测试共用 ──────────────

Approver = Callable[[dict], Awaitable[dict]]


async def run_turn(graph, thread_id: str, question: str | None, approver: Approver,
                   on_update: Callable[[str, dict], None | Awaitable[None]] = lambda node, upd: None,
                   *, execution_timeout: float | None = None) -> str:
    session_ref = sha256(thread_id.encode("utf-8")).hexdigest()[:24]
    with observe("turn", "agent", metadata={"resume": question is None, "session_ref": session_ref}):
        return await _run_turn(graph, thread_id, question, approver, on_update, execution_timeout)


async def _run_turn(graph, thread_id, question, approver, on_update, execution_timeout):
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    inp: Any = {"messages": [HumanMessage(question)], "steps": 0} if question is not None else None

    async def resume(request):
        with observe("approval", "guardrail") as span:
            decision = dict(await approver(request))
            decision.setdefault("approval_id", request["approval_id"])
            annotate(span, metadata={"approved": decision.get("approved") is True
                                     and decision["approval_id"] == request["approval_id"]})
            return Command(resume=decision)

    if question is None:
        snapshot = await graph.aget_state(config)
        if not snapshot.next:
            return snapshot.values["messages"][-1].content
        if snapshot.interrupts:
            inp = await resume(snapshot.interrupts[0].value)
    while True:
        pending = None
        async with asyncio.timeout(execution_timeout):
            async for chunk in graph.astream(inp, config, stream_mode="updates", durability="sync"):
                for node, upd in chunk.items():
                    if node == "__interrupt__":
                        pending = upd[0].value
                    else:
                        result = on_update(node, upd or {})
                        if isawaitable(result):
                            await result
        if pending is None:
            break
        inp = await resume(pending)
    return (await graph.aget_state(config)).values["messages"][-1].content


# ── 命令行 ─────────────────────────────────────────────────

def print_update(node: str, upd: dict) -> None:
    for m in upd.get("messages", []):
        if isinstance(m, AIMessage):
            for c in [*m.tool_calls, *m.invalid_tool_calls]:
                args = c["args"] if isinstance(c["args"], dict) else {"raw": c["args"]}
                print(f"  🔧 {c['name']}({', '.join(f'{k}={v!r}' for k, v in args.items())})", flush=True)
        elif isinstance(m, ToolMessage):
            bad = m.status == "error"
            print(f"     {'✗' if bad else '✓'} [{node}] {len(m.content)} 字符" + (f"  {m.content[:120]}" if bad else ""),
                  flush=True)


async def cli_approver(req: dict) -> dict:
    print("\n  ┌─ ⚠ 需要人工审批 ─────────────────────────")
    print(f"  │ 工具：{req['tool']}")
    for k, v in (req["args"] or {}).items():
        print(f"  │   {k} = {v!r}")
    print("  └──────────────────────────────────────────")
    ans = (await asyncio.to_thread(input, "  批准吗？[y/N]（可直接输入拒绝理由）> ")).strip()
    if ans.lower() in {"y", "yes", "是", "批准"}:
        return {"approved": True, "comment": ""}
    return {"approved": False, "comment": "" if ans.lower() in {"", "n", "no"} else ans}


def _usage(graph, config) -> dict:
    u = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0}
    for m in graph.get_state(config).values.get("messages", []):
        if isinstance(m, AIMessage):
            u["llm_calls"] += 1
            for k in ("input_tokens", "output_tokens"):
                u[k] += (m.usage_metadata or {}).get(k, 0)
    return u


def _save(graph, config) -> str:
    out = PROJECT_ROOT / "outputs" / "agent_runs"
    out.mkdir(parents=True, exist_ok=True)
    values = graph.get_state(config).values
    path = out / f"graph_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"usage": _usage(graph, config), "approvals": values.get("approvals", []),
                                "messages": [m.model_dump() for m in values.get("messages", [])]},
                               ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return str(path)


async def _main(question: str | None, max_steps: int, draw: bool) -> None:
    settings = Settings.from_env()
    async with McpToolbox() as toolbox:
        graph = build_graph(make_deepseek_chat(settings) if not draw else None, toolbox, max_steps)
        if draw:
            print(graph.get_graph().draw_mermaid())
            return
        thread_id = uuid.uuid4().hex[:8]
        config = {"configurable": {"thread_id": thread_id}}
        writes = [n for n, ro in toolbox.read_only.items() if not ro]
        print(f"[LangGraph | 模型 {settings.llm_model} | {len(toolbox.tools)} 个工具，需审批：{writes} | 会话 {thread_id}]\n")
        try:
            while True:
                q = question or (await asyncio.to_thread(input, "你> ")).strip()
                if q in {"exit", "quit", "q"}:
                    break
                if q:
                    print(f"\n{await run_turn(graph, thread_id, q, cli_approver, print_update)}\n")
                    u = _usage(graph, config)
                    print(f"[累计：LLM {u['llm_calls']} 次，token 输入 {u['input_tokens']} / 输出 {u['output_tokens']}]\n")
                if question:
                    break
        finally:
            if graph.get_state(config).values:
                print(f"[完整记录：{_save(graph, config)}]")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="工业废水芬顿工艺分析 Agent（LangGraph 版，写操作人工审批）")
    ap.add_argument("question", nargs="?")
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--draw", action="store_true", help="打印 Mermaid 状态图后退出")
    a = ap.parse_args()
    try:
        asyncio.run(_main(a.question, a.max_steps, a.draw))
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        flush()


if __name__ == "__main__":
    main()
