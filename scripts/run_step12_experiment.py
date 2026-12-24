"""第 12 步实测对照实验：
1. 跨工具复杂诊断对照（baseline vs planned）
2. 4 轮多轮追问上下文压缩与参数继承对照（uncompressed vs compressed）
"""
from __future__ import annotations

import asyncio
from datetime import datetime
import json
from pathlib import Path
import sys
import time

from langchain_core.messages import AIMessage, ToolMessage

from wastewater_copilot.agent import McpToolbox
from wastewater_copilot.config import PROJECT_ROOT, Settings
from wastewater_copilot.graph import build_graph, make_deepseek_chat, run_turn
from wastewater_copilot.mcp_server import mcp

DIAG_QUESTION = (
    "2026-04-08 14:00 附近 pH 和加药状态怎么样？为什么控制器做出这个建议？"
    "请结合历史工况、模型预测决策轨迹和工艺知识库给出诊断结论。"
)

MULTI_TURN_QUESTIONS = [
    "请看 2026-04-08 14:00、目标 pH 3.8 时的加药预测结果和决策轨迹。",
    "请检索知识库说明：为什么有时改了目标 pH 下发值却变化很小？",
    "再查一下同一时间点前 2 小时的历史 pH 和加药流量波动情况。",
    "如果把目标 pH 改为 3.6（时间不变），重新预测并与刚才 3.8 的结果对比。",
]


async def _never_approve(req: dict) -> dict:
    return {"approved": False, "comment": "实验模式禁止写操作"}


def _summarize_messages(messages: list) -> dict:
    llm_calls = 0
    input_tokens = 0
    output_tokens = 0
    tools_called: list[str] = []
    tool_errors = 0
    predict_calls: list[dict] = []

    for m in messages:
        if isinstance(m, AIMessage):
            llm_calls += 1
            usage = m.usage_metadata or {}
            input_tokens += int(usage.get("input_tokens", 0))
            output_tokens += int(usage.get("output_tokens", 0))
            for c in m.tool_calls:
                tools_called.append(c["name"])
                if c["name"] == "predict_hs_dosage":
                    predict_calls.append(dict(c.get("args") or {}))
        elif isinstance(m, ToolMessage) and m.status == "error":
            tool_errors += 1

    tool_set = set(tools_called)
    evidence = {
        "history": bool(tool_set & {"get_history", "get_data_overview", "describe_fields"}),
        "prediction": bool(tool_set & {"predict_hs_dosage", "replay_hs_decisions"}),
        "knowledge": "search_knowledge" in tool_set,
    }
    return {
        "llm_calls": llm_calls,
        "tool_calls": len(tools_called),
        "tools": tools_called,
        "tool_errors": tool_errors,
        "evidence": evidence,
        "evidence_complete": all(evidence.values()),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "predict_calls": predict_calls,
    }


async def _run_diagnosis(settings: Settings, label: str, *, enable_planner: bool) -> dict:
    async with McpToolbox(mcp) as toolbox:
        graph = build_graph(
            make_deepseek_chat(settings),
            toolbox,
            max_steps=8,
            ph_target=settings.ph_target,
            enable_planner=enable_planner,
            enable_context_compression=False,
        )
        t0 = time.perf_counter()
        answer = await run_turn(graph, f"diag-{label}", DIAG_QUESTION, _never_approve)
        elapsed = round(time.perf_counter() - t0, 2)
        state = graph.get_state({"configurable": {"thread_id": f"diag-{label}"}}).values
    stats = _summarize_messages(state["messages"])
    return {
        "label": label,
        "enable_planner": enable_planner,
        "elapsed_s": elapsed,
        "answer_chars": len(answer),
        **stats,
    }


async def _run_multi_turn(settings: Settings, label: str, *, enable_compression: bool) -> dict:
    async with McpToolbox(mcp) as toolbox:
        graph = build_graph(
            make_deepseek_chat(settings),
            toolbox,
            max_steps=6,
            ph_target=settings.ph_target,
            enable_planner=False,
            enable_context_compression=enable_compression,
            keep_recent_turns=1,
        )
        thread_id = f"multi-{label}"
        t0 = time.perf_counter()
        answers = []
        for q in MULTI_TURN_QUESTIONS:
            answers.append(await run_turn(graph, thread_id, q, _never_approve))
        elapsed = round(time.perf_counter() - t0, 2)
        state = graph.get_state({"configurable": {"thread_id": thread_id}}).values

    stats = _summarize_messages(state["messages"])
    last_predict = stats["predict_calls"][-1] if stats["predict_calls"] else {}
    inherited_ok = (
        str(last_predict.get("as_of", "")).startswith("2026-04-08 14:00")
        and float(last_predict.get("ph_target", -1)) == 3.6
    )
    return {
        "label": label,
        "enable_compression": enable_compression,
        "elapsed_s": elapsed,
        "inherited_turn4_ok": inherited_ok,
        "last_predict_args": last_predict,
        "task_context": state.get("task_context", {}),
        **stats,
    }


async def _main() -> None:
    settings = Settings.from_env()
    if not settings.llm_api_key:
        raise SystemExit("缺少 DEEPSEEK_API_KEY，无法运行第 12 步实测对照实验。")

    print("=== 实验 A：跨工具复杂诊断对照 (baseline vs planned) ===", flush=True)
    diag_base = await _run_diagnosis(settings, "baseline", enable_planner=False)
    diag_plan = await _run_diagnosis(settings, "planned", enable_planner=True)

    print("=== 实验 B：4 轮追问上下文压缩与参数继承对照 (uncompressed vs compressed) ===", flush=True)
    multi_raw = await _run_multi_turn(settings, "uncompressed", enable_compression=False)
    multi_cmp = await _run_multi_turn(settings, "compressed", enable_compression=True)

    in_drop = (
        round((multi_raw["input_tokens"] - multi_cmp["input_tokens"]) / multi_raw["input_tokens"] * 100, 1)
        if multi_raw["input_tokens"] > 0
        else 0.0
    )
    tot_drop = (
        round((multi_raw["total_tokens"] - multi_cmp["total_tokens"]) / multi_raw["total_tokens"] * 100, 1)
        if multi_raw["total_tokens"] > 0
        else 0.0
    )

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": settings.llm_model,
        "experiment_a_diagnosis": [diag_base, diag_plan],
        "experiment_b_multi_turn": [multi_raw, multi_cmp],
        "compression_savings": {
            "input_token_reduction_pct": in_drop,
            "total_token_reduction_pct": tot_drop,
        },
    }

    out_dir = PROJECT_ROOT / "outputs" / "step12"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{datetime.now():%Y%m%d_%H%M%S}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n--- 实验 A 结果 ---")
    for r in (diag_base, diag_plan):
        print(
            f"{r['label']:10} | 证据齐全={r['evidence_complete']} {r['evidence']} | "
            f"工具={r['tool_calls']}(错{r['tool_errors']}) | LLM={r['llm_calls']} | "
            f"Tokens={r['input_tokens']}/{r['output_tokens']}/{r['total_tokens']} | 耗时={r['elapsed_s']}s"
        )

    print("\n--- 实验 B 结果 ---")
    for r in (multi_raw, multi_cmp):
        print(
            f"{r['label']:12} | 第4轮继承正确={r['inherited_turn4_ok']} | "
            f"工具={r['tool_calls']}(错{r['tool_errors']}) | LLM={r['llm_calls']} | "
            f"Tokens={r['input_tokens']}/{r['output_tokens']}/{r['total_tokens']} | 耗时={r['elapsed_s']}s"
        )
    print(f"上下文压缩节省：Input Token {in_drop:+.1f}%，Total Token {tot_drop:+.1f}%")
    print(f"报告已保存：{out_path}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(_main())
