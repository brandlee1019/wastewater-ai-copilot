import asyncio
from contextlib import closing
from dataclasses import replace
import json
import sqlite3
import time

from langchain_core.messages import AIMessage
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
from fastapi.testclient import TestClient

from wastewater_copilot import web


def _parse_sse(body: str) -> list[dict]:
    events = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        data_lines = [line[6:] for line in block.splitlines() if line.startswith("data: ")]
        if data_lines:
            events.append(json.loads("\n".join(data_lines)))
    return events


def _wait_until(predicate, timeout: float = 5.0, interval: float = 0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("等待目标状态超时")


def test_healthz_and_readyz(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("COPILOT_CHECKPOINT_POSTGRES_DSN", raising=False)
    base = web.Settings.from_env()

    no_key = replace(base, llm_api_key="")
    monkeypatch.setattr(web, "Settings", type("Settings", (), {"from_env": lambda: no_key}))
    with TestClient(web.create_app(), base_url="http://127.0.0.1") as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        resp = client.get("/readyz")
        assert resp.status_code == 503
        assert resp.json()["checks"]["llm_api_key_configured"] is False

    ready_settings = replace(base, llm_api_key="fake")
    monkeypatch.setattr(web, "Settings", type("Settings", (), {"from_env": lambda: ready_settings}))
    with TestClient(web.create_app(), base_url="http://127.0.0.1") as client:
        resp = client.get("/readyz")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ready"
        assert body["limits"]["max_concurrent_turns"] >= 1


@pytest.mark.parametrize("approved", [True, False])
def test_api_turn_sse_stream_and_approval_flow(monkeypatch, tmp_path, approved):
    monkeypatch.setattr(web, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("COPILOT_CHECKPOINT_POSTGRES_DSN", raising=False)
    settings = replace(web.Settings.from_env(), llm_api_key="fake")
    monkeypatch.setattr(web, "Settings", type("Settings", (), {"from_env": lambda: settings}))

    replies = iter([
        AIMessage("", tool_calls=[{
            "name": "submit_hs_dosage",
            "id": "write-1",
            "args": {"as_of": "2026-04-08 14:00", "ph_target": 3.8, "reason": "API 审批测试"},
        }]),
        AIMessage("已按审批结果完成处理。"),
    ])

    async def chat(messages, tools):
        return next(replies)

    executed = []

    class FakeToolbox:
        tools = []
        read_only = {"submit_hs_dosage": False}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def call(self, name, args):
            executed.append((name, args))
            return "dry-run ok", False

    monkeypatch.setattr(web, "demo_toolbox", lambda session_id: FakeToolbox())
    monkeypatch.setattr(web, "make_deepseek_chat", lambda s: chat)

    with TestClient(web.create_app(), base_url="http://127.0.0.1") as client:
        created = client.post("/api/v1/turns", json={"question": "请模拟下发加药建议"})
        assert created.status_code == 202
        turn = created.json()
        turn_id = turn["turn_id"]

        waiting = _wait_until(
            lambda: (data := client.get(f"/api/v1/turns/{turn_id}").json())
            if client.get(f"/api/v1/turns/{turn_id}").json()["status"] == "waiting_approval"
            else None
        )
        approval_id = waiting["pending_approval"]["approval_id"]

        # 错误的 approval_id 应被拒绝
        wrong = client.post(
            f"/api/v1/turns/{turn_id}/approvals/wrong-id",
            json={"approved": True},
        )
        assert wrong.status_code == 409

        # 提交正确的审批决定
        decided = client.post(
            f"/api/v1/turns/{turn_id}/approvals/{approval_id}",
            json={"approved": approved, "comment": "测试审批"},
        )
        assert decided.status_code == 200

        done = _wait_until(
            lambda: (data := client.get(f"/api/v1/turns/{turn_id}").json())
            if client.get(f"/api/v1/turns/{turn_id}").json()["status"] == "completed"
            else None
        )
        assert done["answer"] == "已按审批结果完成处理。"

        # 回放完整 SSE 事件流
        sse_resp = client.get(f"/api/v1/turns/{turn_id}/events")
        assert sse_resp.status_code == 200
        assert "text/event-stream" in sse_resp.headers["content-type"]
        events = _parse_sse(sse_resp.text)
        types = [ev["type"] for ev in events]
        assert types == [
            "status",
            "call",
            "approval_required",
            "approval_resolved",
            "result",
            "answer",
            "done",
        ]

        # 验证 Last-Event-ID 断点续传只返回后续事件
        tail_resp = client.get(
            f"/api/v1/turns/{turn_id}/events",
            headers={"Last-Event-ID": str(events[-2]["seq"])},
        )
        tail_events = _parse_sse(tail_resp.text)
        assert [ev["type"] for ev in tail_events] == ["done"]

    assert (len(executed) == 1) is approved


def test_api_approval_survives_restart_via_session_resume(monkeypatch, tmp_path):
    monkeypatch.delenv("COPILOT_CHECKPOINT_POSTGRES_DSN", raising=False)
    settings = replace(web.Settings.from_env(), llm_api_key="fake", ph_target=3.8)
    monkeypatch.setattr(web, "Settings", type("Settings", (), {"from_env": lambda: settings}))

    original_toolbox = web.demo_toolbox
    project = web.PROJECT_ROOT

    def toolbox_for_test(session_id):
        with monkeypatch.context() as context:
            context.setattr(web, "PROJECT_ROOT", project)
            toolbox = original_toolbox(session_id)
        logs = tmp_path / "outputs" / "web_demo"
        toolbox.target.env.update(
            COPILOT_DRY_RUN_DB=str(logs / "actions.sqlite3"),
            COPILOT_TOOL_LOG=str(logs / "tools.jsonl"),
        )
        return toolbox

    monkeypatch.setattr(web, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(web, "demo_toolbox", toolbox_for_test)

    replies = iter([
        AIMessage("", tool_calls=[{
            "name": "submit_hs_dosage",
            "id": "write-restart-1",
            "args": {"as_of": "2026-04-08 14:00", "reason": "API 重启恢复验证"},
        }]),
        AIMessage("重启后恢复审批并完成模拟执行。"),
    ])

    async def chat(messages, tools):
        return next(replies)

    monkeypatch.setattr(web, "make_deepseek_chat", lambda s: chat)

    # 第一次生命周期：发起任务，停在待审批状态后直接关闭服务
    with TestClient(web.create_app(), base_url="http://127.0.0.1") as client:
        turn = client.post("/api/v1/turns", json={"question": "请模拟下发"}).json()
        session_id = turn["session_id"]
        waiting = _wait_until(
            lambda: (data := client.get(f"/api/v1/turns/{turn['turn_id']}").json())
            if client.get(f"/api/v1/turns/{turn['turn_id']}").json()["status"] == "waiting_approval"
            else None
        )
        pending = waiting["pending_approval"]
        assert pending["args"]["ph_target"] == 3.8

    # 模拟重启并修改默认 ph_target，验证恢复出的仍然是原先固化的 3.8
    settings = replace(settings, ph_target=3.6)
    with TestClient(web.create_app(), base_url="http://127.0.0.1") as client:
        inspected = client.get(f"/api/v1/sessions/{session_id}").json()
        assert inspected["exists"] is True
        assert inspected["waiting_approval"] is True
        assert inspected["pending_approval"] == pending

        resumed = client.post(
            f"/api/v1/sessions/{session_id}/resume",
            json={"approval_id": pending["approval_id"], "approved": True, "comment": "重启后批准"},
        )
        assert resumed.status_code == 202
        resumed_turn_id = resumed.json()["turn_id"]

        done = _wait_until(
            lambda: (data := client.get(f"/api/v1/turns/{resumed_turn_id}").json())
            if client.get(f"/api/v1/turns/{resumed_turn_id}").json()["status"] == "completed"
            else None
        )
        assert done["answer"] == "重启后恢复审批并完成模拟执行。"

    ledger = tmp_path / "outputs" / "web_demo" / "actions.sqlite3"
    with closing(sqlite3.connect(ledger)) as db:
        rows = db.execute("SELECT approval_id, request FROM dry_run_actions").fetchall()
    assert len(rows) == 1
    assert rows[0][0] == pending["approval_id"]
    assert json.loads(rows[0][1])["ph_target"] == 3.8


def test_api_concurrency_limit_session_conflict_and_rate_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("COPILOT_CHECKPOINT_POSTGRES_DSN", raising=False)
    settings = replace(web.Settings.from_env(), llm_api_key="fake")
    monkeypatch.setattr(web, "Settings", type("Settings", (), {"from_env": lambda: settings}))

    class FastToolbox:
        tools = []
        read_only = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

    async def slow_chat(messages, tools):
        await asyncio.sleep(0.25)
        return AIMessage("完成")

    monkeypatch.setattr(web, "demo_toolbox", lambda session_id: FastToolbox())
    monkeypatch.setattr(web, "make_deepseek_chat", lambda s: slow_chat)

    # 1. 测试最大并发上限 (max_concurrent=1) -> 429 + Retry-After
    monkeypatch.setenv("COPILOT_MAX_CONCURRENT_TURNS", "1")
    monkeypatch.setenv("COPILOT_RATE_LIMIT_PER_MIN", "100")
    with TestClient(web.create_app(), base_url="http://127.0.0.1") as client:
        first = client.post("/api/v1/turns", json={"question": "任务 1"})
        assert first.status_code == 202
        second = client.post("/api/v1/turns", json={"question": "任务 2"})
        assert second.status_code == 429
        assert "Retry-After" in second.headers
        _wait_until(lambda: client.get(f"/api/v1/turns/{first.json()['turn_id']}").json()["status"] == "completed")

    # 2. 测试同会话互斥 (max_concurrent=2) -> 409
    monkeypatch.setenv("COPILOT_MAX_CONCURRENT_TURNS", "2")
    monkeypatch.setenv("COPILOT_RATE_LIMIT_PER_MIN", "100")
    with TestClient(web.create_app(), base_url="http://127.0.0.1") as client:
        first = client.post("/api/v1/turns", json={"question": "同会话任务 1"})
        assert first.status_code == 202
        same_session = client.post(
            "/api/v1/turns",
            json={"question": "同会话任务 2", "session_id": first.json()["session_id"]},
        )
        assert same_session.status_code == 409
        _wait_until(lambda: client.get(f"/api/v1/turns/{first.json()['turn_id']}").json()["status"] == "completed")

    # 3. 测试滑动窗口速率限制 (2 req/min) -> 第 3 个返回 429
    monkeypatch.setenv("COPILOT_MAX_CONCURRENT_TURNS", "4")
    monkeypatch.setenv("COPILOT_RATE_LIMIT_PER_MIN", "2")
    with TestClient(web.create_app(), base_url="http://127.0.0.1") as client:
        r1 = client.post("/api/v1/turns", json={"question": "限流 1"})
        r2 = client.post("/api/v1/turns", json={"question": "限流 2"})
        r3 = client.post("/api/v1/turns", json={"question": "限流 3"})
        assert r1.status_code == 202
        assert r2.status_code == 202
        assert r3.status_code == 429
        assert int(r3.headers["Retry-After"]) >= 1
