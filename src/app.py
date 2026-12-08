from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import ollama
from .config import DEFAULT_MODEL, HOST, PORT, WEB_DIR
from .history import store
from .manager import BusyError, manager

app = FastAPI(title="AI Advent Day 27 — Local LLM", version="1.0")

ROOT = Path(__file__).resolve().parent.parent


class Message(BaseModel):
    role: str = "user"
    content: str


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1)
    model: str = DEFAULT_MODEL
    messages: list[Message]
    num_ctx: int = Field(default=4096, ge=512, le=131072)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=512, ge=16, le=4096)


class StopRequest(BaseModel):
    session_id: str | None = None


class ClearRequest(BaseModel):
    model: str | None = None


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return await ollama.health()


@app.get("/api/history")
async def history() -> dict[str, Any]:
    return {"messages": store.load()}


@app.get("/api/models")
async def models() -> dict[str, Any]:
    try:
        return {"models": await ollama.models(), "default_model": DEFAULT_MODEL}
    except ollama.OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/status")
async def status() -> dict[str, Any]:
    data = await ollama.health()
    data.update(
        {
            "default_model": DEFAULT_MODEL,
            "busy": manager.active is not None and not manager.active.task.done(),
        }
    )
    return data


@app.post("/api/chat/stream")
async def chat_stream(payload: ChatRequest) -> StreamingResponse:
    messages = [
        {"role": item.role if item.role in {"system", "user", "assistant"} else "user", "content": item.content}
        for item in payload.messages
        if item.content.strip()
    ]
    if not messages:
        raise HTTPException(status_code=400, detail="История сообщений пуста")

    model_names = {item["name"] for item in await _safe_models()}
    if payload.model not in model_names:
        raise HTTPException(
            status_code=400,
            detail=f"Модель «{payload.model}» не установлена в Ollama",
        )

    stored = store.load()
    if messages[: len(stored)] == stored:
        combined = messages
    else:
        combined = stored + messages

    api_messages = [
        {"role": item.get("role", "user"), "content": item.get("content", "")}
        for item in combined
    ]
    try:
        generation = await manager.start(
            payload.session_id,
            payload.model,
            api_messages,
            payload.num_ctx,
            payload.temperature,
            payload.max_tokens,
        )
    except BusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    store.replace(combined)

    async def events():
        try:
            async for event in generation.events():
                data = json.dumps(event["data"], ensure_ascii=False)
                yield f"event: {event['event']}\ndata: {data}\n\n"
        finally:
            await manager.release(generation)
            if generation.persist:
                status = generation.status if generation.status != "running" else "error"
                error = generation.error
                if status == "error" and not error:
                    error = "Соединение с моделью закрылось до завершения ответа"
                assistant: dict[str, Any] = {
                    "role": "assistant",
                    "content": generation.answer,
                    "model": generation.model,
                    "status": status,
                }
                if generation.metrics:
                    assistant["metrics"] = generation.metrics
                if error:
                    assistant["error"] = error
                if status == "cancelled":
                    assistant["cancelled"] = True
                store.append(assistant)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/chat/stop")
async def stop(payload: StopRequest) -> dict[str, Any]:
    stopped = await manager.stop(payload.session_id)
    return {"status": "ok", "stopped": stopped}


@app.post("/api/clear")
async def clear(payload: ClearRequest) -> dict[str, Any]:
    await manager.clear()
    store.clear()
    if payload.model:
        await ollama.unload(payload.model)
    return {"status": "ok"}


async def _safe_models() -> list[dict[str, Any]]:
    try:
        return await ollama.models()
    except ollama.OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)
