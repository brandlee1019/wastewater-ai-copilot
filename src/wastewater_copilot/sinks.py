"""
"写出口"：所有会改变现场状态的动作都必须经过这里。

默认 DryRunSink 只把动作记到 outputs/actions.jsonl；只有显式配置 COPILOT_ALLOW_WRITE=true
才会真正写库。后面 Agent 的"调参建议"也走这个出口，并在前面加一道人工审批。
"""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Protocol

from .config import PROJECT_ROOT, Settings
from .hs.controller import HsDecision


class ActionSink(Protocol):
    def publish_hs(self, decision: HsDecision) -> None: ...


class DryRunSink:
    def __init__(self, path: Path | None = None):
        self.path = path or Path(os.getenv("COPILOT_ACTION_LOG", PROJECT_ROOT / "outputs" / "actions.jsonl"))
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def publish_hs(self, decision):
        record = {"action": "publish_hs", "logged_at": datetime.now().isoformat(timespec="seconds"),
                  "decision": decision.to_dict()}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class SqliteDryRunSink:
    """业务动作及其返回值写入同一行，审批 ID 是数据库主键。"""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS dry_run_actions (
                approval_id TEXT PRIMARY KEY, request TEXT NOT NULL,
                logged_at TEXT NOT NULL, decision TEXT NOT NULL, result TEXT NOT NULL
            )""")

    @staticmethod
    def _lookup(db, approval_id: str, request: str) -> dict | None:
        row = db.execute(
            "SELECT request, result FROM dry_run_actions WHERE approval_id = ?", (approval_id,)
        ).fetchone()
        if row is None:
            return None
        if row[0] != request:
            raise ValueError("审批 ID 已用于不同的参数，请重新发起审批")
        return json.loads(row[1])

    def find_submission(self, approval_id: str, request: str) -> dict | None:
        with closing(sqlite3.connect(self.path)) as db:
            return self._lookup(db, approval_id, request)

    def record_submission(self, approval_id: str, request: str, decision: HsDecision, result: dict) -> dict:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                """INSERT INTO dry_run_actions VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(approval_id) DO NOTHING""",
                (approval_id, request, datetime.now().isoformat(timespec="seconds"),
                 json.dumps(decision.to_dict(), ensure_ascii=False),
                 json.dumps(result, ensure_ascii=False)),
            )
            return self._lookup(db, approval_id, request)


class MySQLSink:
    """与原脚本相同的两张表：algorithm_logs（在线监控）和 pred_pid（内部 PID 工艺表）。"""
    SQL_ONLINE = ("insert into algorithm_logs(targets, aliyun_field, befores, afters, describes, create_time) "
                  "values(%s, %s, %s, %s, %s, %s)")
    SQL_PID = "insert into pred_pid(create_time, predict_hs) values(%s, %s)"

    def __init__(self, db_config: dict):
        self._db = db_config

    def publish_hs(self, decision):
        from .data.db import db_insert
        db_insert(self.SQL_ONLINE, self._db, [(
            "稳定池预测硫酸", "_", decision.last_hs,
            f"{decision.final_hs_per}    ({decision.hs_flow}L/h)", "硫酸吨水药耗", decision.time)])
        db_insert(self.SQL_PID, self._db, [(decision.time, decision.final_hs_per)])


def make_sink(settings: Settings) -> ActionSink | SqliteDryRunSink:
    ledger = os.getenv("COPILOT_DRY_RUN_DB")
    if ledger:
        if settings.allow_write:
            raise ValueError("持久化模拟执行与生产写入不可同时开启")
        return SqliteDryRunSink(Path(ledger))
    return MySQLSink(settings.db) if settings.allow_write else DryRunSink()
