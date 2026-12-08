"""Local OpenAI-compatible API for one already loaded model.

The process binds to loopback unless `allow_public_bind` is turned on in
config. There is no authentication. GPU generations run one at a time.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from queue import Queue

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from bistuncoder import __version__
from bistuncoder.inference.chat import ChatError, settings_for_request


class ServeError(RuntimeError):
    """The server refused to start."""


class RequestError(Exception):
    """One HTTP request cannot be served."""

    def __init__(self, message: str, status_code: int = 400, error_type: str = "invalid_request_error"):
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type


def load_bind_settings(project_root: Path) -> dict:
    path = project_root / "configs" / "inference.yaml"
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    inference = loaded.get("inference") if isinstance(loaded, dict) else None
    if not isinstance(inference, dict):
        raise ServeError(f"{path} must contain an inference mapping.")
    return {
        "host": str(inference.get("host", "127.0.0.1")),
        "port": int(inference.get("port", 8000)),
        "allow_public_bind": inference.get("allow_public_bind") is True,
    }


def bind_is_allowed(host: str, allow_public_bind: bool) -> bool:
    if allow_public_bind:
        return True
    return host.strip().lower() in {"127.0.0.1", "localhost", "::1"}


def assert_local_bind(host: str, allow_public_bind: bool) -> None:
    if bind_is_allowed(host, allow_public_bind):
        return
    raise ServeError(
        f"Refusing to bind {host}. This API has no authentication. "
        "configs/inference.yaml allow_public_bind is false."
    )


class InferenceGate:
    """Run one GPU generation at a time."""

    def __init__(self, session):
        self.session = session
        self.lock = threading.Lock()

    def complete(self, messages: list[dict], settings: dict, on_token=None) -> dict:
        with self.lock:
            return self.session.complete(messages, settings, on_token=on_token)


def accepted_model_ids(session) -> set[str]:
    return {"bistuncoder", session.model_id}


def parse_chat_request(body: dict, session) -> dict:
    if not isinstance(body, dict):
        raise RequestError("Request body must be a JSON object.")
    _check_model(body, session)
    _check_n(body)
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list.")
    cleaned = [_message(item) for item in messages]
    if not any(item["role"] == "user" for item in cleaned):
        raise RequestError("messages must include a user message.")
    if cleaned[-1]["role"] != "user":
        raise RequestError("The last message must be from the user.")
    settings = _sampling(body, session)
    return {
        "model": str(body.get("model")),
        "messages": cleaned,
        "settings": settings,
        "stream": _stream_flag(body),
        "stop": _stop_list(body.get("stop")),
    }


def parse_completion_request(body: dict, session) -> dict:
    if not isinstance(body, dict):
        raise RequestError("Request body must be a JSON object.")
    _check_model(body, session)
    _check_n(body)
    prompt = _prompt_text(body.get("prompt"))
    return {
        "model": str(body.get("model")),
        "messages": [{"role": "user", "content": prompt}],
        "settings": _sampling(body, session),
        "stream": _stream_flag(body),
        "stop": _stop_list(body.get("stop")),
    }


def apply_stop(text: str, stops: list[str]) -> tuple[str, bool]:
    earliest = None
    for stop in stops:
        if not stop:
            continue
        index = text.find(stop)
        if index != -1 and (earliest is None or index < earliest):
            earliest = index
    if earliest is None:
        return text, False
    return text[:earliest], True


def finish_reason(reply: dict, stopped_by_text: bool) -> str:
    if stopped_by_text or reply.get("stopped_on_eos"):
        return "stop"
    return "length"


def error_payload(message: str, error_type: str) -> dict:
    return {"error": {"message": message, "type": error_type, "code": None}}


def chat_completion_payload(parsed: dict, reply: dict, text: str, reason: str) -> dict:
    created = int(time.time())
    completion_tokens = int(reply["new_tokens"])
    prompt_tokens = int(reply["input_tokens"])
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": created,
        "model": parsed["model"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": reason,
            }
        ],
        "usage": _usage(prompt_tokens, completion_tokens),
    }


def text_completion_payload(parsed: dict, reply: dict, text: str, reason: str) -> dict:
    payload = chat_completion_payload(parsed, reply, text, reason)
    payload["id"] = payload["id"].replace("chatcmpl-", "cmpl-", 1)
    payload["object"] = "text_completion"
    payload["choices"] = [
        {"index": 0, "text": text, "logprobs": None, "finish_reason": reason}
    ]
    return payload


def sse_chunks(parsed: dict, reply: dict, pieces: list[str], text: str, reason: str) -> list[str]:
    """OpenAI chat stream events. `pieces` are the deltas the client should see."""
    created = int(time.time())
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    model = parsed["model"]
    events = []
    role_sent = False
    for piece in pieces:
        if not piece:
            continue
        delta = {"content": piece}
        if not role_sent:
            delta = {"role": "assistant", "content": piece}
            role_sent = True
        events.append(
            _sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
            )
        )
    if not role_sent and text:
        events.append(
            _sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": text},
                            "finish_reason": None,
                        }
                    ],
                }
            )
        )
    events.append(
        _sse(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": reason}],
                "usage": _usage(int(reply["input_tokens"]), int(reply["new_tokens"])),
            }
        )
    )
    events.append("data: [DONE]\n\n")
    return events


def create_app(session) -> FastAPI:
    app = FastAPI(title="BistunCoder", version=__version__)
    gate = InferenceGate(session)
    app.state.session = session
    app.state.gate = gate

    @app.get("/health")
    def health():
        adapter = getattr(session, "adapter_dir", None)
        return {
            "status": "ok",
            "model_id": session.model_id,
            "adapter": None if adapter is None else str(adapter),
        }

    @app.get("/v1/models")
    def models():
        created = int(time.time())
        rows = []
        for model_id in ("bistuncoder", session.model_id):
            rows.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": created,
                    "owned_by": "local",
                }
            )
        return {"object": "list", "data": rows}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await _json_body(request)
        try:
            parsed = parse_chat_request(body, session)
        except RequestError as exc:
            return _error_response(exc)
        if parsed["stream"]:
            return StreamingResponse(
                _chat_stream(gate, parsed),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            reply = gate.complete(parsed["messages"], parsed["settings"])
        except ChatError as exc:
            return _error_response(RequestError(str(exc)))
        text, stopped = apply_stop(reply["text"], parsed["stop"])
        return chat_completion_payload(parsed, reply, text, finish_reason(reply, stopped))

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await _json_body(request)
        try:
            parsed = parse_completion_request(body, session)
        except RequestError as exc:
            return _error_response(exc)
        if parsed["stream"]:
            return StreamingResponse(
                _text_stream(gate, parsed),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            reply = gate.complete(parsed["messages"], parsed["settings"])
        except ChatError as exc:
            return _error_response(RequestError(str(exc)))
        text, stopped = apply_stop(reply["text"], parsed["stop"])
        return text_completion_payload(parsed, reply, text, finish_reason(reply, stopped))

    return app


def _chat_stream(gate: InferenceGate, parsed: dict):
    """Yield one SSE event per token while generation is still running."""
    queue: Queue = Queue()

    def on_token(piece: str) -> None:
        queue.put(("token", piece))

    def run() -> None:
        try:
            reply = gate.complete(parsed["messages"], parsed["settings"], on_token=on_token)
            queue.put(("reply", reply))
        except ChatError as exc:
            queue.put(("error", exc))
        except Exception as exc:
            queue.put(("error", exc))

    threading.Thread(target=run, daemon=True).start()
    created = int(time.time())
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    model = parsed["model"]
    accumulated = ""
    emitted = ""
    role_sent = False
    while True:
        kind, payload = queue.get()
        if kind == "error":
            error_type = "invalid_request_error" if isinstance(payload, ChatError) else "server_error"
            yield _sse(error_payload(str(payload), error_type))
            return
        if kind == "token":
            accumulated += payload
            visible, _stopped = apply_stop(accumulated, parsed["stop"])
            if len(visible) > len(emitted):
                piece = visible[len(emitted) :]
                delta = {"content": piece}
                if not role_sent:
                    delta = {"role": "assistant", "content": piece}
                    role_sent = True
                yield _sse(_chunk(completion_id, created, model, delta, None))
                emitted = visible
            continue
        reply = payload
        text, stopped = apply_stop(accumulated or reply["text"], parsed["stop"])
        if len(text) > len(emitted):
            piece = text[len(emitted) :]
            delta = {"content": piece}
            if not role_sent:
                delta = {"role": "assistant", "content": piece}
            yield _sse(_chunk(completion_id, created, model, delta, None))
        yield _sse(
            {
                **_chunk(completion_id, created, model, {}, finish_reason(reply, stopped)),
                "usage": _usage(int(reply["input_tokens"]), int(reply["new_tokens"])),
            }
        )
        yield "data: [DONE]\n\n"
        return


def _chunk(completion_id: str, created: int, model: str, delta: dict, reason: str | None) -> dict:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
    }


def _text_stream(gate: InferenceGate, parsed: dict):
    """Stream a text completion as OpenAI `text_completion` chunks."""
    try:
        reply = gate.complete(parsed["messages"], parsed["settings"])
    except ChatError as exc:
        yield _sse(error_payload(str(exc), "invalid_request_error"))
        return
    text, stopped = apply_stop(reply["text"], parsed["stop"])
    created = int(time.time())
    completion_id = f"cmpl-{uuid.uuid4().hex}"
    yield _sse(
        {
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": parsed["model"],
            "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": None}],
        }
    )
    yield _sse(
        {
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": parsed["model"],
            "choices": [
                {
                    "index": 0,
                    "text": "",
                    "logprobs": None,
                    "finish_reason": finish_reason(reply, stopped),
                }
            ],
            "usage": _usage(int(reply["input_tokens"]), int(reply["new_tokens"])),
        }
    )
    yield "data: [DONE]\n\n"


async def _json_body(request: Request):
    try:
        body = await request.json()
    except Exception:
        return None
    return body


def _error_response(exc: RequestError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content=error_payload(str(exc), exc.error_type))


def _check_model(body: dict, session) -> None:
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise RequestError("model is required.")
    if model not in accepted_model_ids(session):
        known = ", ".join(sorted(accepted_model_ids(session)))
        raise RequestError(
            f"Unknown model {model!r}. This server is serving {known}.",
            status_code=404,
            error_type="model_not_found",
        )


def _check_n(body: dict) -> None:
    count = body.get("n", 1)
    if count != 1:
        raise RequestError("This server generates one choice per request.")


def _stream_flag(body: dict) -> bool:
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise RequestError("stream must be true or false.")
    return stream


def _message(item) -> dict:
    if not isinstance(item, dict):
        raise RequestError("Each message must be an object with role and content.")
    role = item.get("role")
    content = item.get("content")
    if role not in {"system", "user", "assistant"}:
        raise RequestError(f"Unsupported message role {role!r}.")
    if not isinstance(content, str):
        raise RequestError("Message content must be a string.")
    if role == "user" and not content.strip():
        raise RequestError("The user message is empty.")
    return {"role": role, "content": content}


def _prompt_text(value) -> str:
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], str) and value[0].strip():
        return value[0]
    raise RequestError("prompt must be one non-empty string.")


def _stop_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) and item for item in value):
        return list(value)
    raise RequestError("stop must be a string or a list of strings.")


def _sampling(body: dict, session) -> dict:
    try:
        return settings_for_request(
            session.settings,
            max_new_tokens=body.get("max_tokens", body.get("max_new_tokens")),
            temperature=body.get("temperature"),
            top_p=body.get("top_p"),
            top_k=body.get("top_k"),
        )
    except (ChatError, TypeError, ValueError) as exc:
        raise RequestError(str(exc)) from exc


def _usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
