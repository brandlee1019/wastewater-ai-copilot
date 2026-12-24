"""网页会话持久化，默认使用本地 SQLite。"""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path


@asynccontextmanager
async def open_checkpointer(path: Path, postgres_dsn: str | None):
    if not postgres_dsn:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        path.parent.mkdir(parents=True, exist_ok=True)
        async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
            await saver.setup()
            yield saver
        return

    from langgraph.checkpoint.postgres import PostgresSaver

    # Windows 的 MCP stdio 需要 Proactor，psycopg 异步连接要求 Selector。
    # 将同步 saver 的数据库 I/O 放到线程中，两者可以保持各自的事件循环要求。
    class ThreadedPostgresSaver(PostgresSaver):
        async def aget_tuple(self, config):
            return await asyncio.to_thread(self.get_tuple, config)

        async def alist(self, config, **kwargs):
            for checkpoint in await asyncio.to_thread(lambda: list(self.list(config, **kwargs))):
                yield checkpoint

        async def aput(self, config, checkpoint, metadata, new_versions):
            return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

        async def aput_writes(self, config, writes, task_id, task_path=""):
            await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

        async def adelete_thread(self, thread_id):
            await asyncio.to_thread(self.delete_thread, thread_id)

    with ThreadedPostgresSaver.from_conn_string(postgres_dsn) as saver:
        await asyncio.to_thread(saver.setup)
        yield saver
