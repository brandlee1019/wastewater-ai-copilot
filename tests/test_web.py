from dataclasses import replace
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from langchain_core.messages import AIMessage
pytest.importorskip("uvicorn")
from starlette.testclient import TestClient

from wastewater_copilot import web
from wastewater_copilot.sinks import SqliteDryRunSink


@pytest.mark.parametrize("decision", ["approve", "reject", "wrong_id"])
def test_web_approval_controls_simulated_write(monkeypatch, tmp_path, decision):
    monkeypatch.setattr(web, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("COPILOT_CHECKPOINT_POSTGRES_DSN", raising=False)
    settings = replace(web.Settings.from_env(), llm_api_key="fake")
    monkeypatch.setattr(web, "Settings", type("Settings", (), {"from_env": lambda: settings}))
    choices = iter([
        AIMessage("", tool_calls=[{"name": "submit_hs_dosage", "id": "write-1",
            "args": {"as_of": "2026-04-08 14:00", "ph_target": 3.8, "reason": "验证网页模拟审批"}}]),
        AIMessage("已处理审批。"),
    ])

    async def chat(messages, tools):
        return next(choices)

    class Toolbox:
        tools = []
        read_only = {"submit_hs_dosage": False}

        def __init__(self, target):
            assert target.env["COPILOT_ALLOW_WRITE"] == "false"
            assert target.env["COPILOT_DATA_SOURCE"] == "csv"
            self.log = tmp_path / "observed.jsonl"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def call(self, name, args):
            self.log.write_text(json.dumps(args), encoding="utf-8")
            return "dry-run", False

    monkeypatch.setattr(web, "McpToolbox", Toolbox)
    monkeypatch.setattr(web, "make_deepseek_chat", lambda settings: chat)
    with TestClient(web.app, base_url="http://127.0.0.1") as client:
        assert client.get("/").status_code == 200
        assert client.get("/assets/chat.js").status_code == 200
        with client.websocket_connect("/chat", headers={"origin": "http://127.0.0.1", "host": "127.0.0.1"}) as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"question": "模拟下发"})
            assert ws.receive_json()["type"] == "call"
            request = ws.receive_json()["request"]
            assert not (tmp_path / "observed.jsonl").exists()
            if decision == "wrong_id":
                ws.send_json({"type": "decision", "id": "wrong", "approved": True})
            ws.send_json({"type": "decision", "id": request["approval_id"],
                          "approved": decision == "approve"})
            result = ws.receive_json()
            assert result["type"] == "result"
            assert (result["status"] == "success") == (decision == "approve")
            assert ws.receive_json()["type"] == "answer"
    assert (tmp_path / "observed.jsonl").exists() == (decision == "approve")


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_approval_survives_app_restart_and_duplicate_submission(monkeypatch, tmp_path, backend):
    dsn = os.getenv("COPILOT_TEST_POSTGRES_DSN")
    if backend == "postgres":
        if not dsn:
            pytest.skip("Set COPILOT_TEST_POSTGRES_DSN to a dedicated test database")
        monkeypatch.setenv("COPILOT_CHECKPOINT_POSTGRES_DSN", dsn)
    else:
        monkeypatch.delenv("COPILOT_CHECKPOINT_POSTGRES_DSN", raising=False)

    settings = replace(web.Settings.from_env(), llm_api_key="fake", ph_target=3.8)
    monkeypatch.setattr(web, "Settings", type("Settings", (), {"from_env": lambda: settings}))
    # 保留实际 MCP 子进程和模型路径，只把网页持久化文件定向到临时目录。
    original_toolbox = web.demo_toolbox
    project = web.PROJECT_ROOT

    def toolbox_for_test(session_id):
        with monkeypatch.context() as context:
            context.setattr(web, "PROJECT_ROOT", project)
            toolbox = original_toolbox(session_id)
        logs = tmp_path / "outputs" / "web_demo"
        toolbox.target.env.update(COPILOT_DRY_RUN_DB=str(logs / "actions.sqlite3"),
                                  COPILOT_TOOL_LOG=str(logs / "tools.jsonl"))
        return toolbox

    monkeypatch.setattr(web, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(web, "demo_toolbox", toolbox_for_test)
    replies = iter([
        AIMessage("", tool_calls=[{"name": "submit_hs_dosage", "id": "write-1",
                                  "args": {"as_of": "2026-04-08 14:00", "reason": "验证重启后的审批"}}]),
        AIMessage("模拟执行已完成。"),
    ])

    async def chat(messages, tools):
        assert "approval_id" not in next(t for t in tools if t["function"]["name"] == "submit_hs_dosage")[
            "function"]["parameters"]["properties"]
        return next(replies)

    monkeypatch.setattr(web, "make_deepseek_chat", lambda settings: chat)
    headers = {"origin": "http://127.0.0.1", "host": "127.0.0.1"}
    ledger = tmp_path / "outputs" / "web_demo" / "actions.sqlite3"
    with TestClient(web.app, base_url="http://127.0.0.1") as client:
        with client.websocket_connect("/chat", headers=headers) as ws:
            session = ws.receive_json()["session"]
            ws.send_json({"question": "模拟下发"})
            assert ws.receive_json()["type"] == "call"
            first = ws.receive_json()["request"]
            assert first["args"]["ph_target"] == 3.8
            assert not ledger.exists()

    settings = replace(settings, ph_target=3.6)
    with TestClient(web.app, base_url="http://127.0.0.1") as client:
        with client.websocket_connect(f"/chat?session={session}", headers=headers) as ws:
            assert ws.receive_json()["recovering"] is True
            assert ws.receive_json()["request"] == first
            decision = {"type": "decision", "id": first["approval_id"], "approved": True}
            ws.send_json(decision)
            ws.send_json(decision)
            assert ws.receive_json()["status"] == "success"
            assert ws.receive_json()["text"] == "模拟执行已完成。"

    with closing(sqlite3.connect(ledger)) as db:
        rows = db.execute("SELECT approval_id, request FROM dry_run_actions").fetchall()
    assert len(rows) == 1
    assert rows[0][0] == first["approval_id"]
    assert json.loads(rows[0][1])["ph_target"] == 3.8


def test_action_ledger_replays_first_result_and_rejects_changed_parameters(tmp_path):
    class Decision:
        def to_dict(self):
            return {"final_hs_per": 0.42}

    path = tmp_path / "actions.sqlite3"
    first = {"submitted": True, "final_hs_per": 0.42}
    SqliteDryRunSink(path).record_submission("same-approval", '{"ph_target":3.8}', Decision(), first)

    # 模拟两个调用方都没有收到第一次响应，随后各自创建连接并重试。
    def retry(_):
        sink = SqliteDryRunSink(path)
        return sink.record_submission("same-approval", '{"ph_target":3.8}', Decision(), {"submitted": False})

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(retry, range(2))) == [first, first]

    with pytest.raises(ValueError, match="不同的参数"):
        SqliteDryRunSink(path).record_submission("same-approval", '{"ph_target":4.0}', Decision(), first)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM dry_run_actions").fetchone() == (1,)
