"""
查看 MCP 工具调用记录（outputs/mcp_calls.jsonl）。

    python scripts/show_tool_calls.py            # 最近 20 次调用
    python scripts/show_tool_calls.py -n 50 -v   # 最近 50 次，带返回结果预览
    python scripts/show_tool_calls.py -f         # 实时跟踪：边提问边看 LLM 调了什么
"""
import argparse
import json
import sys
import time

from wastewater_copilot.mcp_server import TOOL_LOG


def fmt(r: dict, verbose: bool) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in r["args"].items() if v is not None)
    status = f"✓ {r['result_chars']} 字符" if r["ok"] else f"✗ {r['error'][:120]}"
    line = f"{r['time'][11:19]}  {r['tool']}({args})  [{r['ms']}ms]  {status}"
    if verbose and r.get("result_preview"):
        line += f"\n          → {r['result_preview'][:200]}"
    return line


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("-f", "--follow", action="store_true")
    args = ap.parse_args()

    if not TOOL_LOG.exists():
        print(f"还没有调用记录：{TOOL_LOG}")
        if not args.follow:
            return
        TOOL_LOG.parent.mkdir(parents=True, exist_ok=True)
        TOOL_LOG.touch()

    with TOOL_LOG.open(encoding="utf-8") as f:
        lines = f.readlines()
        last_pid = None
        for line in lines[-args.n:]:
            r = json.loads(line)
            if r["pid"] != last_pid:  # 不同 pid = 不同的 server 进程，通常对应不同会话
                print(f"── server 进程 {r['pid']} ──")
                last_pid = r["pid"]
            print(fmt(r, args.verbose))
        while args.follow:
            line = f.readline()
            if not line:
                time.sleep(0.5)
                continue
            print(fmt(json.loads(line), args.verbose), flush=True)


if __name__ == "__main__":
    main()
