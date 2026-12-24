"""FastAPI 服务层：异步任务管理、SSE 事件流、并发与速率限制。"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
import time
from typing import Any, AsyncIterator, Callable
import uuid

from langchain_core.messages import AIMessage, ToolMessage

from .graph import build_graph, run_turn

logger = logging.getLogger(__name__)


class ServiceError(Exception):
    """带 HTTP 状态码的服务层错误。"""

    def __init__(self, status_code: int, detail: str, retry_after: int | None = None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.retry_after = retry_after


class SlidingWindowRateLimiter:
    """按客户端维度的 60 秒滑动窗口限流器。"""

    def __init__(self, limit_per_minute: int = 30, window_seconds: float = 60.0,
                 clock: Callable[[], float] = time.monotonic):
        self.limit_per_minute = limit_per_minute
        self.window_seconds = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str) -> tuple[bool, int]:
        if self.limit_per_minute <= 0:
            return True, 0
        now = self._clock()
        cutoff = now - self.window_seconds
        bucket = self._hits.setdefault(key, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.limit_per_minute:
            retry_after = max(1, int(bucket[0] + self.window_seconds - now) + 1)
            return False, retry_after
        bucket.append(now)
        return True, 0


class _ReadOnlyStateToolbox:
    """仅用于从检查点读取会话状态，不启动 MCP 子进程。"""

    tools: list[dict] = []
    read_only: dict[str, bool] = {}


@dataclass
class TurnRecord:
    turn_id: str
    session_id: str
    question: str | None
    status: str = "running"
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    started_mono: float = field(default_factory=time.monotonic)
    finished_mono: float | None = None
    pending_approval: dict | None = None
    answer: str | None = None
    error: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    _subscribers: set[asyncio.Queue] = field(default_factory=set, repr=False)
    _approval_future: asyncio.Future | None = field(default=None, repr=False)
    _task: asyncio.Task | None = field(default=None, repr=False)

    @property
    def is_finished(self) -> bool:
        return self.status in {"completed", "failed"}

    @property
    def duration_ms(self) -> int:
        end = self.finished_mono if self.finished_mono is not None else time.monotonic()
        return max(0, int((end - self.started_mono) * 1000))

    def emit(self, event_type: str, **payload: Any) -> dict[str, Any]:
        event = {
            "seq": len(self.events) + 1,
            "type": event_type,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            **payload,
        }
        self.events.append(event)
        self.updated_at = event["timestamp"]
        for queue in list(self._subscribers):
            queue.put_nowait(event)
        return event

    def close_subscribers(self) -> None:
        for queue in list(self._subscribers):
            queue.put_nowait(None)

    async def subscribe(self, after_seq: int = 0) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue = asyncio.Queue()
        self._subscribers.add(queue)
        sent_seq = after_seq
        try:
            for event in list(self.events):
                if event["seq"] > sent_seq:
                    sent_seq = event["seq"]
                    yield event
            if self.is_finished:
                return
            while True:
                event = await queue.get()
                if event is None:
                    break
                if event["seq"] > sent_seq:
                    sent_seq = event["seq"]
                    yield event
                if event["type"] == "done":
                    break
        finally:
            self._subscribers.discard(queue)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "question": self.question,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "duration_ms": self.duration_ms,
            "pending_approval": self.pending_approval,
            "answer": self.answer,
            "error": self.error,
            "event_count": len(self.events),
            "stream_url": f"/api/v1/turns/{self.turn_id}/events",
            "state_url": f"/api/v1/turns/{self.turn_id}",
        }


def format_sse(event: dict[str, Any]) -> str:
    """将结构化事件编码为标准 Server-Sent Events 帧。"""
    data = json.dumps(event, ensure_ascii=False, default=str)
    return f"id: {event['seq']}\nevent: {event['type']}\ndata: {data}\n\n"


class TurnManager:
    """管理异步 Agent 任务生命周期、审批唤醒、并发上限与速率限制。"""

    def __init__(
        self,
        checkpointer,
        active_sessions: set[str],
        *,
        max_concurrent_turns: int = 4,
        rate_limit_per_minute: int = 30,
        max_history: int = 200,
    ):
        self.checkpointer = checkpointer
        self.active_sessions = active_sessions
        self.max_concurrent_turns = max(1, max_concurrent_turns)
        self.rate_limiter = SlidingWindowRateLimiter(limit_per_minute=rate_limit_per_minute)
        self.max_history = max(10, max_history)
        self.turns: dict[str, TurnRecord] = {}
        self._order: deque[str] = deque()
        self._in_flight = 0

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def stats(self) -> dict[str, Any]:
        return {
            "in_flight_turns": self._in_flight,
            "max_concurrent_turns": self.max_concurrent_turns,
            "rate_limit_per_minute": self.rate_limiter.limit_per_minute,
            "active_sessions": len(self.active_sessions),
            "tracked_turns": len(self.turns),
        }

    def get_turn(self, turn_id: str) -> TurnRecord:
        record = self.turns.get(turn_id)
        if record is None:
            raise ServiceError(404, f"未找到任务 {turn_id}。")
        return record

    def _remember(self, record: TurnRecord) -> None:
        self.turns[record.turn_id] = record
        self._order.append(record.turn_id)
        while len(self._order) > self.max_history:
            oldest = self._order[0]
            old_record = self.turns.get(oldest)
            if old_record is not None and not old_record.is_finished:
                break
            self._order.popleft()
            self.turns.pop(oldest, None)

    def start_turn(
        self,
        *,
        session_id: str,
        question: str | None,
        client_key: str,
        settings,
        toolbox_factory: Callable[[str], Any],
        chat_factory: Callable[[Any], Any],
        initial_decision: dict[str, Any] | None = None,
        max_steps: int = 6,
        execution_timeout: float = 300.0,
    ) -> TurnRecord:
        allowed, retry_after = self.rate_limiter.check(client_key)
        if not allowed:
            raise ServiceError(429, "请求过于频繁，请稍后重试。", retry_after=retry_after)
        if self._in_flight >= self.max_concurrent_turns:
            raise ServiceError(
                429,
                f"当前并发任务已达上限（{self.max_concurrent_turns}），请稍后重试。",
                retry_after=1,
            )
        if session_id in self.active_sessions:
            raise ServiceError(409, f"会话 {session_id} 已有进行中的任务。")
        if not settings.llm_api_key:
            raise ServiceError(503, "服务未配置 DEEPSEEK_API_KEY，暂不可执行任务。")

        turn_id = uuid.uuid4().hex
        record = TurnRecord(turn_id=turn_id, session_id=session_id, question=question)
        self._remember(record)
        self.active_sessions.add(session_id)
        self._in_flight += 1
        record.emit("status", status="running", session_id=session_id, resume=question is None)
        record._task = asyncio.create_task(
            self._execute_turn(
                record=record,
                settings=settings,
                toolbox_factory=toolbox_factory,
                chat_factory=chat_factory,
                initial_decision=initial_decision,
                max_steps=max_steps,
                execution_timeout=execution_timeout,
            )
        )
        return record

    async def _execute_turn(
        self,
        *,
        record: TurnRecord,
        settings,
        toolbox_factory: Callable[[str], Any],
        chat_factory: Callable[[Any], Any],
        initial_decision: dict[str, Any] | None,
        max_steps: int,
        execution_timeout: float,
    ) -> None:
        pending_initial = dict(initial_decision) if initial_decision is not None else None

        async def on_update(node: str, data: dict) -> None:
            for message in data.get("messages", []):
                if isinstance(message, AIMessage):
                    for call in [*message.tool_calls, *message.invalid_tool_calls]:
                        record.emit("call", name=call["name"], args=call["args"], id=call["id"])
                elif isinstance(message, ToolMessage):
                    record.emit("result", name=message.name, text=message.content,
                                status=message.status, id=message.tool_call_id)

        async def approver(request: dict) -> dict:
            nonlocal pending_initial
            if pending_initial is not None:
                decision = pending_initial
                pending_initial = None
                if decision.get("approval_id") != request["approval_id"]:
                    raise ServiceError(409, "提交的 approval_id 与当前待审批操作不匹配。")
                record.emit("approval_resolved", approval_id=request["approval_id"],
                            approved=decision["approved"], comment=decision.get("comment", ""))
                return decision

            loop = asyncio.get_running_loop()
            future: asyncio.Future = loop.create_future()
            record._approval_future = future
            record.status = "waiting_approval"
            record.pending_approval = request
            record.emit("approval_required", request=request)
            try:
                decision = await future
            finally:
                record._approval_future = None
                record.pending_approval = None
            record.status = "running"
            record.emit("approval_resolved", approval_id=request["approval_id"],
                        approved=decision["approved"], comment=decision.get("comment", ""))
            return decision

        try:
            async with toolbox_factory(record.session_id) as toolbox:
                graph = build_graph(
                    chat_factory(settings),
                    toolbox,
                    max_steps=max_steps,
                    checkpointer=self.checkpointer,
                    ph_target=settings.ph_target,
                )
                answer = await run_turn(
                    graph,
                    record.session_id,
                    record.question,
                    approver,
                    on_update,
                    execution_timeout=execution_timeout,
                )
            record.answer = answer
            record.status = "completed"
            record.finished_mono = time.monotonic()
            record.emit("answer", text=answer)
            record.emit("done", status="completed", duration_ms=record.duration_ms)
        except asyncio.CancelledError:
            record.error = "任务已取消。"
            record.status = "failed"
            record.finished_mono = time.monotonic()
            record.emit("error", text=record.error)
            record.emit("done", status="failed", duration_ms=record.duration_ms)
            raise
        except ServiceError as exc:
            record.error = exc.detail
            record.status = "failed"
            record.finished_mono = time.monotonic()
            record.emit("error", text=record.error)
            record.emit("done", status="failed", duration_ms=record.duration_ms)
        except Exception as exc:
            logger.exception("API turn %s failed", record.turn_id)
            record.error = f"{type(exc).__name__}: {exc}"
            record.status = "failed"
            record.finished_mono = time.monotonic()
            record.emit("error", text="本轮任务执行中断，请查看服务日志。")
            record.emit("done", status="failed", duration_ms=record.duration_ms)
        finally:
            self._in_flight = max(0, self._in_flight - 1)
            self.active_sessions.discard(record.session_id)
            record.close_subscribers()

    def submit_approval(self, turn_id: str, approval_id: str, approved: bool, comment: str = "") -> TurnRecord:
        record = self.get_turn(turn_id)
        if record.status != "waiting_approval" or record.pending_approval is None or record._approval_future is None:
            raise ServiceError(409, "当前任务没有待处理的审批请求。")
        if record.pending_approval.get("approval_id") != approval_id:
            raise ServiceError(409, "approval_id 与当前待审批请求不匹配。")
        if record._approval_future.done():
            raise ServiceError(409, "该审批请求已提交，请勿重复操作。")
        record._approval_future.set_result({
            "approval_id": approval_id,
            "approved": approved,
            "comment": comment,
        })
        return record

    async def inspect_session(self, session_id: str, ph_target: float) -> dict[str, Any]:
        graph = build_graph(None, _ReadOnlyStateToolbox(), checkpointer=self.checkpointer, ph_target=ph_target)
        snapshot = await graph.aget_state({"configurable": {"thread_id": session_id}})
        values = snapshot.values or {}
        messages = values.get("messages", [])
        pending = snapshot.interrupts[0].value if snapshot.interrupts else None
        last_answer = None
        if messages and isinstance(messages[-1], AIMessage) and not messages[-1].tool_calls:
            last_answer = messages[-1].content
        return {
            "session_id": session_id,
            "exists": bool(values),
            "waiting_approval": pending is not None,
            "pending_approval": pending,
            "last_answer": last_answer,
            "approvals_count": len(values.get("approvals", [])),
            "active": session_id in self.active_sessions,
        }

    async def shutdown(self) -> None:
        tasks = [r._task for r in self.turns.values() if r._task is not None and not r._task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
