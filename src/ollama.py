from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from .config import OLLAMA_URL

TIMEOUT = httpx.Timeout(connect=10.0, read=900.0, write=30.0, pool=30.0)


class OllamaError(RuntimeError):
    pass


def _detail(exc: Exception) -> str:
    raw = str(exc).strip()
    return raw or type(exc).__name__


async def _get(path: str, timeout: float = 20) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(f"{OLLAMA_URL}{path}")
            response.raise_for_status()
            return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise OllamaError(f"Ollama недоступна: {_detail(exc)}") from exc


async def version() -> str:
    return str((await _get("/api/version")).get("version", ""))


async def models() -> list[dict[str, Any]]:
    data = await _get("/api/tags", timeout=30)
    result = []
    for item in data.get("models", []):
        details = item.get("details") or {}
        result.append(
            {
                "name": item.get("name") or item.get("model"),
                "size": item.get("size"),
                "size_gb": round(float(item.get("size") or 0) / 1024**3, 2),
                "parameters": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
            }
        )
    return result


async def health() -> dict[str, Any]:
    try:
        return {"online": True, "version": await version(), "models": await models(), "error": ""}
    except OllamaError as exc:
        return {"online": False, "version": None, "models": [], "error": str(exc)}


def _metrics(item: dict[str, Any]) -> dict[str, Any]:
    def seconds(key: str) -> float | None:
        value = item.get(key)
        return round(float(value) / 1e9, 3) if value else None

    prompt_count = int(item.get("prompt_eval_count") or 0)
    eval_count = int(item.get("eval_count") or 0)
    prompt_s = (item.get("prompt_eval_duration") or 0) / 1e9
    eval_s = (item.get("eval_duration") or 0) / 1e9
    return {
        "load_s": seconds("load_duration"),
        "prompt_tokens": prompt_count,
        "output_tokens": eval_count,
        "prompt_eval_s": seconds("prompt_eval_duration"),
        "eval_s": seconds("eval_duration"),
        "tok_s": round(eval_count / eval_s, 1) if eval_s else None,
        "total_s": seconds("total_duration"),
    }


async def stream_chat(
    model: str,
    messages: list[dict[str, str]],
    *,
    num_ctx: int,
    temperature: float,
    max_tokens: int,
) -> AsyncIterator[dict[str, Any]]:
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": "5m",
        "options": {
            "num_ctx": num_ctx,
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise OllamaError(f"Ollama HTTP {response.status_code}: {body}")
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    content = (item.get("message") or {}).get("content", "")
                    if content:
                        yield {"type": "token", "text": content}
                    if item.get("done"):
                        yield {"type": "done", "metrics": _metrics(item)}
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise OllamaError(f"Ollama не запущена или недоступна: {_detail(exc)}") from exc
    except (httpx.HTTPError, OSError) as exc:
        raise OllamaError(f"Соединение с Ollama прервано: {_detail(exc)}") from exc


async def unload(model: str) -> None:
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            await client.post(
                f"{OLLAMA_URL}/api/generate",
                json={"model": model, "prompt": "", "stream": False, "keep_alive": 0},
            )
    except (httpx.HTTPError, OSError):
        pass
