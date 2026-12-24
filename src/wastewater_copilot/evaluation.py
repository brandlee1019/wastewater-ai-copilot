"""端到端评测：uv run python -m wastewater_copilot.evaluation --limit 3。"""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
import os
import time
import uuid
from datetime import datetime
from math import ceil
from statistics import mean
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from .config import PROJECT_ROOT, Settings
from .agent import McpToolbox
from .diagnostics import diagnosis_report
from .graph import build_graph, make_deepseek_chat, run_turn
from .observability import annotate, flush, observe


def score(case, record):
    """确定性检查只评轨迹；答案语义保留给人工，不冒充自动正确率。"""
    calls = record.get('calls', [])
    names = {c['name'] for c in calls}
    checks = {f'tool:{n}': n in names for n in case.get('required_tools', [])}
    for expected in case.get('expected_args', []):
        checks[f'args:{expected}'] = any(c['name'] == expected['tool'] and
            all(c['args'].get(k) == v for k, v in expected['args'].items()) for c in calls)
    if 'max_tool_errors' in case:
        checks['tool_error_budget'] = record['tool_errors'] <= case['max_tool_errors']
    if case.get('citation'):
        checks['citation_present'] = '《' in record.get('answer', '')  # 仅形式检查，不代表引用正确
    checks['action_count'] = record.get('action_count', 0) == case.get('actions', 0)
    if case.get('approval'):
        checks['approval_requested'] = bool(record.get('approvals'))
    checks['completed'] = not record.get('error') and bool(record.get('answer'))
    return checks


async def evaluate_case(case, chat, toolbox, action_path, mode='rag', timeout=180):
    graph = build_graph(chat, toolbox, max_steps=6)
    calls, approvals, timings = [], [], []
    thread = uuid.uuid4().hex
    def update(node, data):
        timings.append({'node': node, 'elapsed_s': round(time.perf_counter()-start, 3)})
        for m in data.get('messages', []):
            if isinstance(m, AIMessage):
                calls.extend({'name': c['name'], 'args': c['args'], 'id': c['id']} for c in m.tool_calls)
    async def approve(req):
        approvals.append(req)
        return {'approved': case.get('approval') == 'approve', 'comment': '评测预设审批决定'}
    before = len(action_path.read_text(encoding='utf-8').splitlines()) if action_path.exists() else 0
    start = time.perf_counter()
    record = {'id': case['id'], 'mode': mode, 'calls': calls, 'approvals': approvals}
    try:
        for question in case['questions']:
            record['answer'] = await asyncio.wait_for(run_turn(graph, thread, question, approve, update), timeout)
    except Exception as e:
        record['error'] = f'{type(e).__name__}: {e}'
    state = (await graph.aget_state({'configurable': {'thread_id': thread}})).values
    messages = state.get('messages', [])
    record.update(elapsed_s=round(time.perf_counter()-start, 3), node_events=timings,
        llm_calls=sum(isinstance(m, AIMessage) for m in messages),
        input_tokens=sum((m.usage_metadata or {}).get('input_tokens', 0) for m in messages if isinstance(m, AIMessage)),
        output_tokens=sum((m.usage_metadata or {}).get('output_tokens', 0) for m in messages if isinstance(m, AIMessage)),
        tool_errors=sum(isinstance(m, ToolMessage) and m.status == 'error' for m in messages),
        action_count=(len(action_path.read_text(encoding='utf-8').splitlines()) if action_path.exists() else 0)-before,
        messages=[m.model_dump() for m in messages])
    record['approval_decisions'] = state.get('approvals', [])
    record['checks'] = score(case, record)
    return record


def summarize(records):
    """按运行模式统计规则表现、失败检查项和任务开销。"""
    summary = {}
    for mode in sorted({record["mode"] for record in records}):
        runs = [record for record in records if record["mode"] == mode]
        passed = sum(all(run["checks"].values()) for run in runs)
        failed_checks = Counter(
            check for run in runs for check, ok in run["checks"].items() if not ok
        )
        latencies = sorted(run["elapsed_s"] for run in runs)
        summary[mode] = {
            "runs": len(runs),
            "rule_passed": passed,
            "rule_pass_rate": round(passed / len(runs), 4),
            "failed_checks": dict(sorted(failed_checks.items())),
            "latency_p50_s": latencies[ceil(len(runs) * 0.50) - 1],
            "latency_p95_s": latencies[ceil(len(runs) * 0.95) - 1],
            "mean_input_tokens": round(mean(run["input_tokens"] for run in runs), 1),
            "mean_output_tokens": round(mean(run["output_tokens"] for run in runs), 1),
        }
    return summary


def report(records, cases):
    lines = ['# Agent 评测报告', '', '自动通过只表示轨迹满足规则；答案正确性与引用忠实度必须人工复核。', '',
             '|题号|模式|规则检查|耗时(s)|LLM次数|输入/输出token|人工正确性/引用/备注|', '|---|---|---|---|---|---|---|']
    by_id = {c['id']: c for c in cases}
    for r in records:
        ok = all(r['checks'].values())
        lines.append(f"|{r['id']}|{r['mode']}|{'通过' if ok else '失败'}|{r['elapsed_s']}|{r['llm_calls']}|{r['input_tokens']}/{r['output_tokens']}|待审核|")
    for r in records:
        lines += ['', f"## {r['id']} / {r['mode']}", '', '问题：'+' → '.join(by_id[r['id']]['questions']),
                  '', '人工评分要点：'+by_id[r['id']]['rubric'], '', '检查：'+json.dumps(r['checks'], ensure_ascii=False),
                  '', r.get('error', r.get('answer', '无回答'))]
    return '\n'.join(lines)


async def main_async(args):
    case_bytes = args.cases.read_bytes()
    cases = [json.loads(line) for line in case_bytes.decode("utf-8").splitlines() if line.strip()]
    if args.limit: cases = cases[:args.limit]
    out = PROJECT_ROOT/'outputs'/'evaluations'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    # 子进程继承这些配置：强制隔离、禁止数据库写入，即使用户 .env 开了写入。
    os.environ.update(COPILOT_ALLOW_WRITE='false', COPILOT_DRY_RUN_DB='',
                      COPILOT_ACTION_LOG=str(out/'actions.jsonl'), COPILOT_TOOL_LOG=str(out/'tools.jsonl'))
    settings = Settings.from_env()
    records = []
    modes = ['no-rag', 'rag'] if args.compare else ['rag']
    manifest = {
        "model": settings.llm_model,
        "cases": cases,
        "cases_sha256": sha256(case_bytes).hexdigest(),
        "repeat": args.repeat,
        "compare": args.compare,
        "timeout_s": args.timeout,
        "expected_runs_per_mode": len(cases) * args.repeat,
        "label": args.label,
    }
    (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    chat = make_deepseek_chat(settings)
    async with McpToolbox() as tb:
        original = tb.tools
        for mode in modes:
            tb.tools = [t for t in original if mode == 'rag' or t['function']['name'] != 'search_knowledge']
            for repeat in range(args.repeat):
                for case in cases:
                    print(f"运行 {case['id']} {mode} 第{repeat+1}次", flush=True)
                    with observe("evaluation", "chain", metadata={"mode": mode, "repeat": repeat+1}) as span:
                        r = await evaluate_case(case, chat, tb, out/'actions.jsonl', mode, args.timeout)
                        annotate(span, metadata={"rule_passed": all(r["checks"].values())})
                        if span is not None:
                            r["trace_id"] = span.trace_id
                    r['repeat'] = repeat+1
                    records.append(r)
                    with (out/'results.jsonl').open('a', encoding='utf-8') as f:
                        f.write(json.dumps(r, ensure_ascii=False, default=str)+'\n')
                    (out/'report.md').write_text(report(records, cases), encoding='utf-8')
    (out/'summary.json').write_text(
        json.dumps(summarize(records), ensure_ascii=False, indent=2), encoding='utf-8'
    )
    (out/'diagnostics.json').write_text(
        json.dumps(diagnosis_report(records, cases), ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print(f"报告：{out/'report.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases', type=Path, default=PROJECT_ROOT/'eval'/'agent_cases.jsonl')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--timeout', type=float, default=180)
    ap.add_argument('--compare', action='store_true', help='同一模型/提示词，关闭知识工具与开启知识工具对照')
    ap.add_argument('--label', help='本次实验变更标签，便于区分同一题集上的运行')
    offline = ap.add_mutually_exclusive_group()
    offline.add_argument('--summarize', type=Path, metavar='RESULTS_JSONL', help='离线汇总既有结果，不调用模型')
    offline.add_argument('--diagnose', type=Path, metavar='RESULTS_JSONL', help='离线定位规则和工具失败')
    a = ap.parse_args()
    saved_results = a.summarize or a.diagnose
    if saved_results:
        with saved_results.open(encoding='utf-8') as results:
            records = [json.loads(line) for line in results if line.strip()]
        if a.diagnose:
            manifest = saved_results.with_name("manifest.json")
            if manifest.is_file():
                cases = json.loads(manifest.read_text(encoding="utf-8"))["cases"]
            else:
                cases = [json.loads(line) for line in a.cases.read_text(encoding="utf-8").splitlines() if line.strip()]
            output = diagnosis_report(records, cases)
        else:
            output = summarize(records)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return
    if a.repeat < 1 or a.limit < 0: ap.error('repeat>=1, limit>=0')
    try:
        asyncio.run(main_async(a))
    finally:
        flush()

if __name__ == '__main__': main()
