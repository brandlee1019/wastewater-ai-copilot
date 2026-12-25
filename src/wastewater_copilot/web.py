"""工业废水工艺 Agent FastAPI 服务：REST/SSE 任务接口 + 人工审批 + 本地演示页。"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import re
import sys
import uuid

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, ToolMessage
from mcp import StdioServerParameters
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.websockets import WebSocketDisconnect
import uvicorn

from .agent import McpToolbox, mcp_environment
from .checkpoints import open_checkpointer
from .config import PROJECT_ROOT, Settings
from .graph import build_graph, make_deepseek_chat, run_turn
from .observability import flush
from .service import ServiceError, TurnManager, format_sse

ASSETS = Path(__file__).with_name("web_assets")
SESSION_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
logger = logging.getLogger(__name__)


def _allowed_hosts() -> list[str]:
    raw = os.getenv("COPILOT_ALLOWED_HOSTS", "127.0.0.1,localhost")
    hosts = [item.strip() for item in raw.split(",") if item.strip()]
    return hosts or ["127.0.0.1", "localhost"]


def _cors_origins() -> list[str]:
    raw = os.getenv("COPILOT_CORS_ORIGINS", "*")
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    return origins or ["*"]


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _client_key(request: Request) -> str:
    cf_ip = request.headers.get("cf-connecting-ip")
    if cf_ip and cf_ip.strip():
        return cf_ip.strip()
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client else "unknown"


def _validate_session_id(session_id: str) -> str:
    if not SESSION_ID_PATTERN.fullmatch(session_id):
        raise HTTPException(status_code=422, detail="session_id 必须为 32 位小写十六进制字符串。")
    return session_id


def demo_toolbox(session_id: str):
    logs = PROJECT_ROOT / "outputs" / "web_demo" / session_id
    env = mcp_environment()
    env.update(
        COPILOT_DATA_SOURCE="csv",
        COPILOT_ALLOW_WRITE="false",
        COPILOT_DRY_RUN_DB=str(PROJECT_ROOT / "outputs" / "web_demo" / "actions.sqlite3"),
        COPILOT_TOOL_LOG=str(logs / "tools.jsonl"),
        PYTHONIOENCODING="utf-8",
    )
    return McpToolbox(
        StdioServerParameters(
            command=sys.executable,
            args=["-m", "wastewater_copilot.mcp_server"],
            cwd=str(PROJECT_ROOT),
            env=env,
        )
    )


class CreateTurnRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="用户提问内容")
    session_id: str | None = Field(default=None, description="可选 32 位十六进制会话 ID")


class ApprovalDecisionRequest(BaseModel):
    approved: bool = Field(..., description="是否批准执行")
    comment: str = Field(default="", max_length=500, description="审批意见")


class ResumeSessionRequest(BaseModel):
    approval_id: str = Field(..., min_length=1, max_length=128, description="待恢复审批的唯一 ID")
    approved: bool = Field(..., description="是否批准执行")
    comment: str = Field(default="", max_length=500, description="审批意见")


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = PROJECT_ROOT / "outputs" / "web_demo" / "checkpoints.sqlite3"
    async with open_checkpointer(path, os.getenv("COPILOT_CHECKPOINT_POSTGRES_DSN")) as saver:
        active_sessions: set[str] = set()
        app.state.checkpointer = saver
        app.state.active_sessions = active_sessions
        app.state.turn_manager = TurnManager(
            saver,
            active_sessions,
            max_concurrent_turns=_int_env("COPILOT_MAX_CONCURRENT_TURNS", 4),
            rate_limit_per_minute=_int_env("COPILOT_RATE_LIMIT_PER_MIN", 30),
        )
        try:
            yield
        finally:
            await app.state.turn_manager.shutdown()
            await asyncio.to_thread(flush)


def create_app() -> FastAPI:
    application = FastAPI(
        title="Industrial Wastewater AI Operations & Process Copilot",
        version="0.1.0",
        description="工业污水处理芬顿工艺 Agent 服务（REST + SSE + WebSocket 演示）。",
        lifespan=lifespan,
    )
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=_allowed_hosts())
    cors_origins = _cors_origins()
    if cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Last-Event-ID"],
        )
    application.mount("/assets", StaticFiles(directory=ASSETS), name="assets")

    @application.exception_handler(ServiceError)
    async def handle_service_error(request: Request, exc: ServiceError):
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after is not None else None
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}, headers=headers)

    @application.get("/", include_in_schema=False)
    async def index():
        return FileResponse(ASSETS / "index.html")

    @application.get("/healthz", tags=["ops"])
    async def healthz():
        return {"status": "ok"}

    @application.get("/readyz", tags=["ops"])
    async def readyz(request: Request):
        settings = Settings.from_env()
        manager: TurnManager | None = getattr(request.app.state, "turn_manager", None)
        checks = {
            "checkpointer": getattr(request.app.state, "checkpointer", None) is not None,
            "llm_api_key_configured": bool(settings.llm_api_key),
            "model_dir_exists": settings.model_dir.exists(),
            "knowledge_dir_exists": settings.knowledge_dir.exists(),
            "data_source_ready": (
                any(p.exists() for p in settings.csv_paths)
                if settings.data_source == "csv"
                else bool(settings.db.get("host"))
            ),
        }
        ready = all(checks.values())
        payload = {
            "status": "ready" if ready else "not_ready",
            "checks": checks,
            "limits": manager.stats() if manager is not None else {},
        }
        return JSONResponse(status_code=200 if ready else 503, content=payload)

    @application.post("/api/v1/turns", status_code=202, tags=["turns"])
    async def create_turn(body: CreateTurnRequest, request: Request):
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="提问内容不能为空白。")
        session_id = _validate_session_id(body.session_id) if body.session_id else uuid.uuid4().hex
        manager: TurnManager = request.app.state.turn_manager
        record = manager.start_turn(
            session_id=session_id,
            question=question,
            client_key=_client_key(request),
            settings=Settings.from_env(),
            toolbox_factory=demo_toolbox,
            chat_factory=make_deepseek_chat,
        )
        return record.to_dict()

    @application.get("/api/v1/turns/{turn_id}", tags=["turns"])
    async def get_turn(turn_id: str, request: Request):
        manager: TurnManager = request.app.state.turn_manager
        return manager.get_turn(turn_id).to_dict()

    @application.get("/api/v1/turns/{turn_id}/events", tags=["turns"])
    async def stream_turn_events(
        turn_id: str,
        request: Request,
        after_seq: int = Query(default=0, ge=0),
    ):
        manager: TurnManager = request.app.state.turn_manager
        record = manager.get_turn(turn_id)
        last_event_id = request.headers.get("last-event-id")
        if last_event_id and last_event_id.isdigit():
            after_seq = max(after_seq, int(last_event_id))

        async def event_stream():
            async for event in record.subscribe(after_seq=after_seq):
                yield format_sse(event)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @application.post("/api/v1/turns/{turn_id}/approvals/{approval_id}", tags=["approvals"])
    async def submit_turn_approval(
        turn_id: str,
        approval_id: str,
        body: ApprovalDecisionRequest,
        request: Request,
    ):
        manager: TurnManager = request.app.state.turn_manager
        record = manager.submit_approval(
            turn_id=turn_id,
            approval_id=approval_id,
            approved=body.approved,
            comment=body.comment.strip() or "API 审批决定",
        )
        return record.to_dict()

    @application.get("/api/v1/sessions/{session_id}", tags=["sessions"])
    async def inspect_session(session_id: str, request: Request):
        _validate_session_id(session_id)
        manager: TurnManager = request.app.state.turn_manager
        return await manager.inspect_session(session_id, ph_target=Settings.from_env().ph_target)

    @application.post("/api/v1/sessions/{session_id}/resume", status_code=202, tags=["sessions"])
    async def resume_session(session_id: str, body: ResumeSessionRequest, request: Request):
        _validate_session_id(session_id)
        manager: TurnManager = request.app.state.turn_manager
        settings = Settings.from_env()
        info = await manager.inspect_session(session_id, ph_target=settings.ph_target)
        if not info["exists"] or not info["waiting_approval"]:
            raise HTTPException(status_code=409, detail="该会话当前没有待恢复的审批任务。")
        pending = info["pending_approval"]
        if pending.get("approval_id") != body.approval_id:
            raise HTTPException(status_code=409, detail="approval_id 与持久化检查点中的待审批操作不匹配。")
        record = manager.start_turn(
            session_id=session_id,
            question=None,
            client_key=_client_key(request),
            settings=settings,
            toolbox_factory=demo_toolbox,
            chat_factory=make_deepseek_chat,
            initial_decision={
                "approval_id": body.approval_id,
                "approved": body.approved,
                "comment": body.comment.strip() or "API 恢复审批决定",
            },
        )
        return record.to_dict()

    @application.websocket("/chat")
    async def chat_socket(socket: WebSocket):
        host = socket.headers.get("host")
        origin = socket.headers.get("origin")
        if origin not in {f"http://{host}", f"https://{host}"}:
            await socket.close(code=1008)
            return

        await socket.accept()
        settings = Settings.from_env()
        if not settings.llm_api_key:
            await socket.send_json({"type": "error", "text": "请设置 DEEPSEEK_API_KEY 后重试。"})
            await socket.close()
            return

        resume_id = socket.query_params.get("session")
        if resume_id is not None and not SESSION_ID_PATTERN.fullmatch(resume_id):
            await socket.close(code=1008)
            return
        session_id = resume_id or uuid.uuid4().hex
        active = socket.app.state.active_sessions
        if session_id in active:
            await socket.send_json({"type": "error", "text": "此会话已有活动连接，稍后可重新连接。"})
            await socket.close(code=1013)
            return
        active.add(session_id)

        async def update(node, data):
            for message in data.get("messages", []):
                if isinstance(message, AIMessage):
                    for call in [*message.tool_calls, *message.invalid_tool_calls]:
                        await socket.send_json(
                            {"type": "call", "name": call["name"], "args": call["args"], "id": call["id"]}
                        )
                elif isinstance(message, ToolMessage):
                    await socket.send_json(
                        {
                            "type": "result",
                            "name": message.name,
                            "text": message.content,
                            "status": message.status,
                            "id": message.tool_call_id,
                        }
                    )

        async def approve(request_payload):
            await socket.send_json({"type": "approval", "request": request_payload})
            while True:
                reply = await socket.receive_json()
                if (
                    isinstance(reply, dict)
                    and reply.get("type") == "decision"
                    and reply.get("id") == request_payload["approval_id"]
                    and isinstance(reply.get("approved"), bool)
                ):
                    return {"approved": reply["approved"], "comment": "网页演示中的人工决定"}

        try:
            async with demo_toolbox(session_id) as toolbox:
                graph = build_graph(
                    make_deepseek_chat(settings),
                    toolbox,
                    max_steps=6,
                    checkpointer=socket.app.state.checkpointer,
                    ph_target=settings.ph_target,
                )
                recovering = bool(
                    resume_id
                    and (await graph.aget_state({"configurable": {"thread_id": session_id}})).values
                )
                await socket.send_json(
                    {
                        "type": "ready",
                        "model": settings.llm_model,
                        "session": session_id,
                        "recovering": recovering,
                    }
                )
                if recovering:
                    answer = await run_turn(graph, session_id, None, approve, update, execution_timeout=300)
                    await socket.send_json({"type": "answer", "text": answer})
                while True:
                    payload = await socket.receive_json()
                    if isinstance(payload, dict) and payload.get("type") == "decision":
                        continue  # 已处理的审批可能在当前连接里被重复投递。
                    question = payload.get("question") if isinstance(payload, dict) else None
                    if not isinstance(question, str) or not 0 < len(question.strip()) <= 2000:
                        await socket.send_json({"type": "invalid", "text": "请输入 1–2000 字的提问。"})
                        continue
                    answer = await run_turn(
                        graph, session_id, question.strip(), approve, update, execution_timeout=300
                    )
                    await socket.send_json({"type": "answer", "text": answer})
        except WebSocketDisconnect:
            return
        except Exception:
            logger.exception("Demo session failed")
            try:
                await socket.send_json({"type": "error", "text": "本轮运行中断。请查看服务终端后重新连接。"})
                await socket.close(code=1011)
            except (RuntimeError, OSError, WebSocketDisconnect):
                pass
        finally:
            active.discard(session_id)

    return application


app = create_app()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("COPILOT_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=_int_env("COPILOT_PORT", 8765))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
