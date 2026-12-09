"""API validation and the local HTTP surface. The 7B model is not loaded."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest
import uvicorn

from bistuncoder.api.server import (
    InferenceGate,
    RequestError,
    apply_stop,
    assert_local_bind,
    bind_is_allowed,
    create_app,
    finish_reason,
    parse_chat_request,
    parse_completion_request,
    sse_chunks,
)
from bistuncoder.inference.chat import prepare_messages


class FakeSession:
    model_id = "Qwen/Qwen2.5-Coder-7B-Instruct"
    adapter_dir = None
    context_limit = 32768
    settings = {
        "max_new_tokens": 32,
        "temperature": 0.2,
        "top_p": 0.95,
        "top_k": 50,
        "repetition_penalty": 1.05,
        "system_prompt": "You are BistunCoder, an expert coding assistant.",
    }

    def complete(self, messages, settings=None, on_token=None):
        self.messages = messages
        self.request_settings = settings
        if on_token:
            on_token("pon")
            on_token("g")
        return {
            "text": "pong",
            "new_tokens": 2,
            "input_tokens": 8,
            "stopped_on_eos": True,
            "dropped_messages": 0,
        }


def test_generation_stops_on_eos_or_the_token_cap():
    assert finish_reason({"stopped_on_eos": True}, False) == "stop"
    assert finish_reason({"stopped_on_eos": False}, True) == "stop"
    assert finish_reason({"stopped_on_eos": False}, False) == "length"


def test_public_bind_is_refused_and_loopback_is_allowed():
    assert bind_is_allowed("127.0.0.1", False)
    assert bind_is_allowed("localhost", False)
    assert bind_is_allowed("::1", False)
    assert not bind_is_allowed("0.0.0.0", False)
    assert bind_is_allowed("0.0.0.0", True)
    with pytest.raises(Exception, match="no authentication"):
        assert_local_bind("0.0.0.0", False)


def test_chat_request_validation_rejects_bad_bodies():
    session = FakeSession()
    with pytest.raises(RequestError, match="non-empty list"):
        parse_chat_request({"model": "bistuncoder", "messages": []}, session)
    with pytest.raises(RequestError, match="last message"):
        parse_chat_request(
            {
                "model": "bistuncoder",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ],
            },
            session,
        )
    with pytest.raises(RequestError, match="role"):
        parse_chat_request(
            {"model": "bistuncoder", "messages": [{"role": "tool", "content": "x"}]},
            session,
        )
    with pytest.raises(RequestError, match="string"):
        parse_chat_request(
            {"model": "bistuncoder", "messages": [{"role": "user", "content": ["not", "text"]}]},
            session,
        )
    with pytest.raises(RequestError, match="one choice"):
        parse_chat_request(
            {
                "model": "bistuncoder",
                "n": 2,
                "messages": [{"role": "user", "content": "hi"}],
            },
            session,
        )
    with pytest.raises(RequestError, match="Unknown model") as caught:
        parse_chat_request(
            {"model": "other", "messages": [{"role": "user", "content": "hi"}]},
            session,
        )
    assert caught.value.status_code == 404
    parsed = parse_chat_request(
        {
            "model": "bistuncoder",
            "temperature": 0,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "یه API ساده"}],
        },
        session,
    )
    assert parsed["settings"]["temperature"] == 0
    assert parsed["settings"]["max_new_tokens"] == 16
    assert parsed["messages"][-1]["content"] == "یه API ساده"


def test_completion_prompt_becomes_one_user_turn_and_stop_trims_text():
    session = FakeSession()
    parsed = parse_completion_request(
        {"model": session.model_id, "prompt": "def add(a, b):\n", "stop": ["return"]},
        session,
    )
    assert parsed["messages"] == [{"role": "user", "content": "def add(a, b):\n"}]
    assert apply_stop("value = 1\nreturn a + b", ["return"]) == ("value = 1\n", True)


def test_a_client_system_message_is_kept():
    messages = prepare_messages(
        [
            {"role": "system", "content": "Answer in Persian."},
            {"role": "user", "content": "سلام"},
        ],
        "You are BistunCoder, an expert coding assistant.",
    )
    assert messages[0]["content"] == "Answer in Persian."
    defaulted = prepare_messages(
        [{"role": "user", "content": "hi"}],
        "You are BistunCoder, an expert coding assistant.",
    )
    assert defaulted[0]["role"] == "system"
    assert "BistunCoder" in defaulted[0]["content"]


def test_sse_events_end_with_done_and_include_the_pieces():
    events = sse_chunks(
        {"model": "bistuncoder"},
        {"input_tokens": 3, "new_tokens": 2},
        ["pon", "g"],
        "pong",
        "stop",
    )
    body = "".join(events)
    assert body.endswith("data: [DONE]\n\n")
    assert "pon" in body and "g" in body
    assert "chat.completion.chunk" in body


def test_generations_do_not_overlap():
    state = {"inside": 0, "overlap": False}

    class Session:
        def complete(self, messages, settings=None, on_token=None):
            state["inside"] += 1
            if state["inside"] > 1:
                state["overlap"] = True
            time.sleep(0.05)
            state["inside"] -= 1
            return {"text": "ok", "new_tokens": 1, "input_tokens": 1, "stopped_on_eos": True}

    gate = InferenceGate(Session())
    threads = [
        threading.Thread(target=gate.complete, args=([{"role": "user", "content": "hi"}], {}))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert state["overlap"] is False


def test_http_chat_and_health_use_the_fake_session():
    session = FakeSession()
    app = create_app(session)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    assert server.started
    base = f"http://127.0.0.1:{port}"
    try:
        health = json.loads(_get(base + "/health"))
        assert health["status"] == "ok"
        assert health["model_id"] == session.model_id
        assert health["adapter"] is None
        models = json.loads(_get(base + "/v1/models"))
        assert {row["id"] for row in models["data"]} == {
            "bistuncoder",
            "Qwen/Qwen2.5-Coder-7B-Instruct",
        }
        chat = json.loads(
            _post(
                base + "/v1/chat/completions",
                {
                    "model": "bistuncoder",
                    "max_tokens": 8,
                    "messages": [{"role": "user", "content": "say pong"}],
                },
            )
        )
        assert chat["choices"][0]["message"]["content"] == "pong"
        assert chat["choices"][0]["finish_reason"] == "stop"
        assert chat["usage"]["completion_tokens"] == 2
        assert session.request_settings["max_new_tokens"] == 8
        stream = _post(
            base + "/v1/chat/completions",
            {
                "model": "bistuncoder",
                "stream": True,
                "messages": [{"role": "user", "content": "say pong"}],
            },
        )
        assert stream.endswith("data: [DONE]\n\n")
        assert stream.count("data: ") >= 3
        completion = json.loads(
            _post(
                base + "/v1/completions",
                {"model": "bistuncoder", "prompt": "def add(a, b):\n", "max_tokens": 4},
            )
        )
        assert completion["object"] == "text_completion"
        assert completion["choices"][0]["text"] == "pong"
        stopped = json.loads(
            _post(
                base + "/v1/chat/completions",
                {
                    "model": "bistuncoder",
                    "stop": "ng",
                    "messages": [{"role": "user", "content": "say pong"}],
                },
            )
        )
        assert stopped["choices"][0]["message"]["content"] == "po"
        with pytest.raises(urllib.error.HTTPError) as missing:
            _post(base + "/v1/chat/completions", {"model": "bistuncoder", "messages": []})
        assert missing.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as unknown:
            _post(
                base + "/v1/chat/completions",
                {"model": "missing", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert unknown.value.code == 404
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def _get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.read().decode("utf-8")


def _post(url: str, payload: dict) -> str:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return response.read().decode("utf-8")
