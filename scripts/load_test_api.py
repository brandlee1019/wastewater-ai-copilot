"""小规模并发压测脚本：验证 FastAPI + SSE 任务接口在不同并发与限流配置下的表现。"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
from datetime import datetime
import json
import math
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

from langchain_core.messages import AIMessage
import uvicorn

from wastewater_copilot import web
from wastewater_copilot.config import PROJECT_ROOT


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(1, math.ceil(len(ordered) * pct)) - 1
    return round(ordered[min(idx, len(ordered) - 1)], 1)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_one_turn(base_url: str, question: str, timeout: float = 30.0) -> dict:
    started = time.monotonic()
    payload = json.dumps({"question": question}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/v1/turns",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {
            "status": exc.code,
            "ok": False,
            "rate_limited": exc.code == 429,
            "retry_after": exc.headers.get("Retry-After"),
            "latency_ms": round((time.monotonic() - started) * 1000, 1),
        }
    except Exception as exc:
        return {
            "status": 0,
            "ok": False,
            "rate_limited": False,
            "error": f"{type(exc).__name__}: {exc}",
            "latency_ms": round((time.monotonic() - started) * 1000, 1),
        }

    turn_id = body["turn_id"]
    sse_req = urllib.request.Request(f"{base_url}/api/v1/turns/{turn_id}/events", method="GET")
    final_status = "unknown"
    try:
        with urllib.request.urlopen(sse_req, timeout=timeout) as stream:
            for raw_line in stream:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if line.startswith("data: "):
                    event = json.loads(line[6:])
                    if event.get("type") == "done":
                        final_status = event.get("status", "unknown")
                        break
    except Exception as exc:
        return {
            "status": status,
            "ok": False,
            "rate_limited": False,
            "error": f"SSE {type(exc).__name__}: {exc}",
            "latency_ms": round((time.monotonic() - started) * 1000, 1),
        }

    return {
        "status": status,
        "ok": final_status == "completed",
        "rate_limited": False,
        "final_status": final_status,
        "latency_ms": round((time.monotonic() - started) * 1000, 1),
    }


async def _run_batch(base_url: str, concurrency: int, total_requests: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    started = time.monotonic()

    async def worker(idx: int) -> dict:
        async with sem:
            return await asyncio.to_thread(_run_one_turn, base_url, f"压测查询 #{idx}")

    results = await asyncio.gather(*(worker(i) for i in range(total_requests)))
    wall_s = max(time.monotonic() - started, 1e-6)
    ok_latencies = [r["latency_ms"] for r in results if r["ok"]]
    completed = sum(1 for r in results if r["ok"])
    limited = sum(1 for r in results if r["rate_limited"])
    other_err = len(results) - completed - limited
    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "completed": completed,
        "rate_limited_429": limited,
        "other_errors": other_err,
        "p50_ms": _percentile(ok_latencies, 0.50),
        "p95_ms": _percentile(ok_latencies, 0.95),
        "wall_seconds": round(wall_s, 2),
        "throughput_tps": round(completed / wall_s, 2),
    }


def _start_local_mock_server(
    tmp_dir: Path,
    *,
    max_concurrent: int,
    rate_limit_per_min: int,
    mock_delay: float,
    real_mcp: bool,
):
    port = _free_port()
    orig_root = web.PROJECT_ROOT
    orig_settings = web.Settings
    orig_chat = web.make_deepseek_chat
    orig_toolbox = web.demo_toolbox

    base_settings = replace(orig_settings.from_env(), llm_api_key="load-test-key")
    web.Settings = type("Settings", (), {"from_env": staticmethod(lambda: base_settings)})
    web.PROJECT_ROOT = tmp_dir

    async def fake_chat(messages, tools):
        await asyncio.sleep(mock_delay)
        return AIMessage("压测模拟回答完成。")

    web.make_deepseek_chat = lambda s: fake_chat

    if real_mcp:
        def toolbox_with_temp_outputs(session_id: str):
            web.PROJECT_ROOT = orig_root
            try:
                tb = orig_toolbox(session_id)
            finally:
                web.PROJECT_ROOT = tmp_dir
            logs = tmp_dir / "outputs" / "web_demo"
            tb.target.env.update(
                COPILOT_DRY_RUN_DB=str(logs / "actions.sqlite3"),
                COPILOT_TOOL_LOG=str(logs / session_id / "tools.jsonl"),
            )
            return tb

        web.demo_toolbox = toolbox_with_temp_outputs
    else:
        class FastToolbox:
            tools = []
            read_only = {}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                pass

        web.demo_toolbox = lambda session_id: FastToolbox()

    os.environ["COPILOT_MAX_CONCURRENT_TURNS"] = str(max_concurrent)
    os.environ["COPILOT_RATE_LIMIT_PER_MIN"] = str(rate_limit_per_min)
    os.environ["COPILOT_ALLOWED_HOSTS"] = "127.0.0.1,localhost"
    os.environ.pop("COPILOT_CHECKPOINT_POSTGRES_DSN", None)

    app = web.create_app()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/healthz", timeout=1) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.05)

    def stop():
        server.should_exit = True
        thread.join(timeout=5)
        web.PROJECT_ROOT = orig_root
        web.Settings = orig_settings
        web.make_deepseek_chat = orig_chat
        web.demo_toolbox = orig_toolbox

    return base_url, stop


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Wastewater AI Copilot FastAPI 小规模并发压测")
    parser.add_argument("--url", default="", help="已运行服务的地址（留空则启动内置本地模拟服务）")
    parser.add_argument("--concurrencies", default="1,4,8,12", help="逗号分隔的并发级别")
    parser.add_argument("--requests", type=int, default=12, help="每个并发级别发送的总请求数")
    parser.add_argument("--max-concurrent", type=int, default=4, help="本地模拟服务的并发上限")
    parser.add_argument("--rate-limit", type=int, default=100, help="本地模拟服务的每分钟限流")
    parser.add_argument("--mock-delay", type=float, default=0.25, help="模拟 LLM 响应延迟（秒）")
    parser.add_argument("--real-mcp", action="store_true", help="本地模拟服务是否拉起真实 MCP 子进程")
    args = parser.parse_args()

    levels = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    rows = []

    if args.url:
        for c in levels:
            rows.append(asyncio.run(_run_batch(args.url.rstrip("/"), c, args.requests)))
        mode = "external"
    else:
        with tempfile.TemporaryDirectory() as tmp:
            base_url, stop = _start_local_mock_server(
                Path(tmp),
                max_concurrent=args.max_concurrent,
                rate_limit_per_min=args.rate_limit,
                mock_delay=args.mock_delay,
                real_mcp=args.real_mcp,
            )
            try:
                for c in levels:
                    rows.append(asyncio.run(_run_batch(base_url, c, args.requests)))
            finally:
                stop()
        mode = "local_real_mcp" if args.real_mcp else "local_mock"

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "config": {
            "requests_per_level": args.requests,
            "max_concurrent": args.max_concurrent,
            "rate_limit_per_min": args.rate_limit,
            "mock_delay_s": args.mock_delay,
        },
        "results": rows,
    }

    out_dir = PROJECT_ROOT / "outputs" / "load_tests"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{mode}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("| 并发 | 总请求 | 完成 | 429 限流 | 其他错误 | P50 (ms) | P95 (ms) | 吞吐 (req/s) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['concurrency']} | {r['total_requests']} | {r['completed']} | "
            f"{r['rate_limited_429']} | {r['other_errors']} | {r['p50_ms']} | "
            f"{r['p95_ms']} | {r['throughput_tps']} |"
        )
    print(f"\n报告已保存：{out_path}")


if __name__ == "__main__":
    main()
