"""第 12 步：复杂诊断分步编排、结构化会话状态继承与上下文压缩。"""
from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

_TIMESTAMP_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?)\b")
_PH_TARGET_RE = re.compile(r"(?:目标\s*pH|ph_target|pH\s*(?:调到|改为|设为|目标值?为?))\s*[=:：为]?\s*([2-6](?:\.\d+)?)", re.I)
_CITATION_RE = re.compile(r"《[^》]{1,40}》(?:§[^\s，。；,.;]{1,40})?")

_DIAGNOSIS_KEYWORDS = (
    "诊断", "排查", "异常", "为什么", "原因", "偏高", "偏低", "升高", "下降",
    "振荡", "综合", "结合", "分析", "怎么回事", "建议",
)
_CROSS_TOOL_HINTS = ("工况", "历史", "数据", "预测", "加药", "药耗", "工艺", "知识", "机理", "轨迹", "pH", "COD")

_HISTORY_TOOLS = {"query_sensor_data", "get_history", "get_data_overview", "describe_fields", "search_algorithm_logs"}
_PREDICTION_TOOLS = {"predict_hs_dosage", "replay_hs_dosage", "replay_hs_decisions"}
_KNOWLEDGE_TOOLS = {"search_knowledge"}


def update_task_context(messages: list[BaseMessage], existing: dict[str, Any] | None = None) -> dict[str, Any]:
    """从消息流中提取并继承结构化任务参数（新值覆盖旧值，未提及则继承）。"""
    ctx: dict[str, Any] = dict(existing or {})
    evidence_refs: list[str] = list(ctx.get("evidence_refs", []))
    seen_refs = set(evidence_refs)

    for msg in messages:
        if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
            ts = _TIMESTAMP_RE.findall(msg.content)
            if len(ts) == 1:
                ctx["as_of"] = ts[0].replace("T", " ")
            elif len(ts) >= 2:
                ctx["start"] = ts[0].replace("T", " ")
                ctx["end"] = ts[1].replace("T", " ")
                ctx["as_of"] = ts[-1].replace("T", " ")
            ph = _PH_TARGET_RE.search(msg.content)
            if ph:
                ctx["ph_target"] = float(ph.group(1))
        elif isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                args = call.get("args") or {}
                if not isinstance(args, dict):
                    continue
                if args.get("as_of"):
                    ctx["as_of"] = str(args["as_of"])
                if args.get("start"):
                    ctx["start"] = str(args["start"])
                if args.get("end"):
                    ctx["end"] = str(args["end"])
                if args.get("ph_target") is not None:
                    try:
                        ctx["ph_target"] = float(args["ph_target"])
                    except (TypeError, ValueError):
                        pass
                if args.get("fields"):
                    ctx["fields"] = list(args["fields"]) if isinstance(args["fields"], list) else [str(args["fields"])]
        elif isinstance(msg, ToolMessage) and isinstance(msg.content, str):
            for ref in _CITATION_RE.findall(msg.content):
                if ref not in seen_refs:
                    seen_refs.add(ref)
                    evidence_refs.append(ref)

    if evidence_refs:
        ctx["evidence_refs"] = evidence_refs[-12:]
    return ctx


def build_diagnosis_plan(question: str, available_tools: set[str]) -> list[dict[str, Any]]:
    """为需要跨工具取证的复杂诊断问题生成分步取证清单；简单问题返回空列表。"""
    text = (question or "").strip()
    if not text:
        return []
    has_diag = any(k in text for k in _DIAGNOSIS_KEYWORDS)
    hint_hits = sum(1 for k in _CROSS_TOOL_HINTS if k.lower() in text.lower())
    if not (has_diag and hint_hits >= 2):
        return []

    steps: list[dict[str, Any]] = []
    if available_tools & _HISTORY_TOOLS:
        steps.append({
            "key": "history",
            "label": "核对历史工况/字段口径（若不确定字段名先查 describe_fields，再查 get_history）",
            "tools": sorted(available_tools & _HISTORY_TOOLS),
        })
    if available_tools & _PREDICTION_TOOLS:
        steps.append({
            "key": "prediction",
            "label": "运行加药预测或回放，获取模型建议值与决策轨迹",
            "tools": sorted(available_tools & _PREDICTION_TOOLS),
        })
    if available_tools & _KNOWLEDGE_TOOLS:
        steps.append({
            "key": "knowledge",
            "label": "检索工艺知识库，补充机理与异常排查依据并保留出处",
            "tools": sorted(available_tools & _KNOWLEDGE_TOOLS),
        })
    return steps if len(steps) >= 2 else []


def completed_tools_in_current_turn(messages: list[BaseMessage]) -> set[str]:
    """统计当前用户提问（最后一个 HumanMessage 之后）已成功调用的工具名。"""
    last_human = -1
    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human = i
    done: set[str] = set()
    for msg in messages[last_human + 1:]:
        if isinstance(msg, ToolMessage) and msg.status != "error" and msg.name:
            done.add(msg.name)
    return done


def missing_plan_steps(plan: list[dict[str, Any]], done_tools: set[str]) -> list[dict[str, Any]]:
    return [step for step in plan if not (set(step["tools"]) & done_tools)]


def _summarize_tool_content(name: str | None, content: str, max_chars: int = 180) -> str:
    """将历史轮次的长工具返回压缩为紧凑摘要，保留关键数值与出处。"""
    if len(content) <= max_chars:
        return content
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            compact: dict[str, Any] = {}
            for k in ("as_of", "ph_target", "final_hs_per", "final_dosage_lph", "direction", "submitted", "error"):
                if k in parsed:
                    compact[k] = parsed[k]
            if "hits" in parsed and isinstance(parsed["hits"], list):
                compact["citations"] = [h.get("citation") for h in parsed["hits"][:3] if isinstance(h, dict)]
            if "rows" in parsed and isinstance(parsed["rows"], list):
                compact["row_count"] = len(parsed["rows"])
            if compact:
                return f"[历史工具 {name or 'tool'} 压缩摘要] {json.dumps(compact, ensure_ascii=False)}"
    except Exception:
        pass
    refs = _CITATION_RE.findall(content)
    ref_part = f"；出处：{', '.join(dict.fromkeys(refs[:3]))}" if refs else ""
    snippet = content[:max_chars].replace("\n", " ").strip()
    return f"[历史工具 {name or 'tool'} 压缩摘要，原长 {len(content)} 字] {snippet}…{ref_part}"


def _split_turns(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    """按 HumanMessage 边界把消息切成完整轮次，避免破坏 AIMessage/ToolMessage 配对。"""
    turns: list[list[BaseMessage]] = []
    cur: list[BaseMessage] = []
    for msg in messages:
        if isinstance(msg, HumanMessage) and cur:
            turns.append(cur)
            cur = [msg]
        else:
            cur.append(msg)
    if cur:
        turns.append(cur)
    return turns


def build_conversation_summary(old_turns: list[list[BaseMessage]]) -> str:
    """将较早的完整轮次折叠成纯文本摘要（零额外 LLM 调用）。"""
    lines: list[str] = []
    for idx, turn in enumerate(old_turns, 1):
        q = next((m.content for m in turn if isinstance(m, HumanMessage) and isinstance(m.content, str)), "")
        tools = [m.name for m in turn if isinstance(m, ToolMessage) and m.name]
        ans = ""
        for m in reversed(turn):
            if isinstance(m, AIMessage) and isinstance(m.content, str) and m.content.strip():
                ans = m.content.strip()
                break
        q_short = q.replace("\n", " ")[:80]
        a_short = ans.replace("\n", " ")[:140]
        tool_part = f"；工具={','.join(dict.fromkeys(tools))}" if tools else ""
        lines.append(f"- 第{idx}轮 问：{q_short}{tool_part}；答：{a_short}")
    return "\n".join(lines)


def prepare_model_messages(
    messages: list[BaseMessage],
    *,
    system_prompt: str,
    task_context: dict[str, Any] | None = None,
    plan: list[dict[str, Any]] | None = None,
    enable_context_compression: bool = False,
    keep_recent_turns: int = 2,
    max_old_tool_chars: int = 180,
) -> list[BaseMessage]:
    """组装发送给 LLM 的消息视图（不修改检查点里的原始完整历史）。"""
    out: list[BaseMessage] = [SystemMessage(system_prompt)]

    if task_context:
        ctx_view = {k: v for k, v in task_context.items() if v not in (None, "", [])}
        if ctx_view:
            out.append(
                SystemMessage(
                    "【当前会话继承参数】若用户追问未重复指定时间、目标 pH 或字段，优先沿用以下已确认参数：\n"
                    + json.dumps(ctx_view, ensure_ascii=False)
                )
            )

    if plan:
        done = completed_tools_in_current_turn(messages)
        missing = missing_plan_steps(plan, done)
        if missing:
            todo = "\n".join(f"- {s['label']}（可用工具：{', '.join(s['tools'])}）" for s in missing)
            out.append(
                SystemMessage(
                    "【分步诊断取证清单】当前属于跨工具诊断任务，尚有以下取证未完成，请优先补齐后再给出综合结论：\n"
                    + todo
                )
            )

    if not enable_context_compression:
        out.extend(messages)
        return out

    turns = _split_turns(messages)
    keep = max(1, keep_recent_turns)
    if len(turns) > keep:
        summary = build_conversation_summary(turns[:-keep])
        if summary:
            out.append(SystemMessage("【早期对话压缩摘要】\n" + summary))
        recent_turns = turns[-keep:]
    else:
        recent_turns = turns

    # 仅保留最后一轮（当前正在执行的轮次）的完整工具正文，之前保留的轮次压缩超长 ToolMessage
    for turn_idx, turn in enumerate(recent_turns):
        is_current = turn_idx == len(recent_turns) - 1
        for msg in turn:
            if not is_current and isinstance(msg, ToolMessage) and isinstance(msg.content, str):
                short = _summarize_tool_content(msg.name, msg.content, max_chars=max_old_tool_chars)
                if short != msg.content:
                    msg = msg.model_copy(update={"content": short})
            out.append(msg)

    return out
