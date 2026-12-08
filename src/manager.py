from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from . import ollama


class BusyError(RuntimeError):
    pass


@dataclass
class Generation:
    session_id: str
    model: str
    messages: list[dict[str, str]]
    num_ctx: int
    temperature: float
    max_tokens: int
    queue: asyncio.Queue[dict[str, Any] | None] = field(default_factory=asyncio.Queue)
    task: asyncio.Task | None = None
    started_at: float = field(default_factory=time.time)
    answer: str = ""
    status: str = "running"
    error: str = ""
    metrics: dict[str, Any] | None = None
    persist: bool = True

    def start(self) -> None:
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        self.queue.put_nowait(
            {"event": "state", "data": {"state": "loading", "model": self.model}}
        )
        first_token = False
        try:
            async for item in ollama.stream_chat(
                self.model,
                self.messages,
                num_ctx=self.num_ctx,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            ):
                if item["type"] == "token":
                    if not first_token:
                        first_token = True
                        self.queue.put_nowait(
                            {
                                "event": "state",
                                "data": {
                                    "state": "generating",
                                    "first_token_s": round(time.time() - self.started_at, 3),
                                },
                            }
                        )
                    self.answer += item["text"]
                    self.queue.put_nowait({"event": "token", "data": {"text": item["text"]}})
                elif item["type"] == "done":
                    self.status = "done"
                    self.metrics = item["metrics"]
                    self.queue.put_nowait({"event": "metrics", "data": item["metrics"]})
                    self.queue.put_nowait({"event": "done", "data": {}})
        except asyncio.CancelledError:
            self.status = "cancelled"
            self.queue.put_nowait(
                {
                    "event": "cancelled",
                    "data": {"message": "Генерация была остановлена"},
                }
            )
            raise
        except Exception as exc:
            self.status = "error"
            self.error = str(exc).strip() or type(exc).__name__
            self.queue.put_nowait(
                {"event": "error", "data": {"message": self.error}}
            )
        finally:
            self.queue.put_nowait(None)

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            item = await self.queue.get()
            if item is None:
                break
            yield item


class Manager:
    def __init__(self) -> None:
        self.active: Generation | None = None
        self.lock = asyncio.Lock()

    async def start(
        self,
        session_id: str,
        model: str,
        messages: list[dict[str, str]],
        num_ctx: int,
        temperature: float,
        max_tokens: int,
    ) -> Generation:
        async with self.lock:
            if self.active is not None and not self.active.task.done():
                raise BusyError("Уже идёт генерация. Остановите её или дождитесь завершения.")
            generation = Generation(
                session_id=session_id,
                model=model,
                messages=messages,
                num_ctx=num_ctx,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            generation.start()
            self.active = generation
            return generation

    async def stop(self, session_id: str | None = None) -> bool:
        generation = self.active
        if generation is None:
            return False
        if session_id and generation.session_id != session_id:
            return False
        if generation.task and not generation.task.done():
            generation.task.cancel()
            try:
                await generation.task
            except asyncio.CancelledError:
                pass
        return True

    async def release(self, generation: Generation) -> None:
        if generation.task and not generation.task.done():
            generation.task.cancel()
            try:
                await generation.task
            except asyncio.CancelledError:
                pass
        async with self.lock:
            if self.active is generation:
                self.active = None

    async def clear(self) -> None:
        generation = self.active
        if generation is not None:
            generation.persist = False
        await self.stop()
        async with self.lock:
            self.active = None


manager = Manager()
