"""
Test doubles for the offline tests: no network, no Slet server, no Redis.

What is faked
-------------
* HTTP         - ``FakeServer`` is an ``httpx.MockTransport`` with a tiny route
                 table; every request is recorded.
* WebSocket    - ``FakeWebSocket`` / ``FakeWebsocketsModule`` replace the
                 ``websockets`` module that ``SletClient`` accepts through its
                 ``websockets_module=`` argument.
* Logging      - ``RecordingLogger`` collects log lines so tests can assert on
                 warnings.

Everything here is plain Python; it only depends on the SDK's own dependencies
(httpx, websockets, pydantic).
"""
from __future__ import annotations

import asyncio
import base64
import inspect
import itertools
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

import httpx
from websockets.datastructures import Headers
from websockets.exceptions import (
    ConnectionClosedError,
    ConnectionClosedOK,
    InvalidStatus,
)
from websockets.http11 import Response as WsHandshakeResponse

from slet_sdk.aelite.manifest import (
    AgentManifest,
    AgentPermissions,
    ModelConfig,
)
from slet_sdk.aelite.schemas.agents import AgentInfo, AgentInfoWithManifest
from slet_sdk.aelite.schemas.threads import (
    ThreadCreateResponse,
    ThreadInfo,
    ThreadPermissions,
    ThreadWithManifest,
)

BASE_URL = "http://slet.test"

# ---------------------------------------------------------------------------
# JWT helper
# ---------------------------------------------------------------------------

_jwt_counter = itertools.count(1)


def _b64(data: dict) -> str:
    raw = json.dumps(data).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def make_jwt(expires_in: float = 3600.0) -> str:
    """A syntactically valid, *unsigned* JWT. Every call returns a new token."""
    payload = {"sub": "1", "exp": time.time() + expires_in, "jti": next(_jwt_counter)}
    return f"{_b64({'alg': 'none', 'typ': 'JWT'})}.{_b64(payload)}.sig"


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


@dataclass
class MultipartPart:
    name: str
    filename: str | None
    content_type: str | None
    body: bytes


@dataclass
class RecordedRequest:
    method: str
    path: str
    query: dict[str, list[str]]
    headers: httpx.Headers
    content: bytes

    @property
    def json(self) -> Any:
        return json.loads(self.content) if self.content else None

    @property
    def auth(self) -> str | None:
        return self.headers.get("authorization")

    def multipart(self) -> dict[str, MultipartPart]:
        """Minimal multipart/form-data parser (enough for httpx's output)."""
        ctype = self.headers.get("content-type", "")
        match = re.search(r"boundary=([^;]+)", ctype)
        assert match, f"not a multipart request: {ctype!r}"
        boundary = b"--" + match.group(1).strip('"').encode()
        parts: dict[str, MultipartPart] = {}
        for chunk in self.content.split(boundary):
            chunk = chunk.strip(b"\r\n")
            if not chunk or chunk == b"--":
                continue
            head, _, body = chunk.partition(b"\r\n\r\n")
            head_text = head.decode("utf-8", "replace")
            name = re.search(r'name="([^"]*)"', head_text)
            filename = re.search(r'filename="([^"]*)"', head_text)
            ctype_m = re.search(r"Content-Type:\s*([^\r\n]+)", head_text, re.I)
            assert name, f"multipart part without a name: {head_text!r}"
            parts[name.group(1)] = MultipartPart(
                name=name.group(1),
                filename=filename.group(1) if filename else None,
                content_type=ctype_m.group(1).strip() if ctype_m else None,
                body=body,
            )
        return parts


@dataclass
class Reply:
    status: int = 200
    json: Any = None
    content: bytes | None = None
    headers: dict[str, str] = field(default_factory=dict)
    delay: float = 0.0
    raises: Exception | None = None


def reply(json_body: Any = None, status: int = 200, **kw: Any) -> Reply:
    return Reply(status=status, json=json_body, **kw)


def error_reply(status: int, error: str, message: str = "boom", **extra: Any) -> Reply:
    body: dict[str, Any] = {"status": status, "error": error, "message": message}
    body.update(extra)
    return Reply(status=status, json=body)


class FakeServer:
    """
    Route table behind an ``httpx.MockTransport``.

    ``server.on("POST", "/aelite/v1/agents/", reply(...), reply(...))``
    answers the first call with the first reply, the second with the second and
    keeps repeating the last one. A callable ``fn(RecordedRequest) -> Reply``
    may be used instead of a static reply.
    """

    def __init__(self) -> None:
        self.requests: list[RecordedRequest] = []
        self.unmatched: list[RecordedRequest] = []
        self._routes: dict[tuple[str, str], list[Any]] = {}
        self.transport = httpx.MockTransport(self._handle)

    def on(self, method: str, path: str, *replies: Reply | Callable[..., Reply]) -> None:
        assert replies, "give at least one reply"
        self._routes[(method.upper(), path)] = list(replies)

    def calls(self, method: str | None = None, path: str | None = None) -> list[RecordedRequest]:
        return [
            r
            for r in self.requests
            if (method is None or r.method == method.upper()) and (path is None or r.path == path)
        ]

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        split = urlsplit(str(request.url))
        rec = RecordedRequest(
            method=request.method.upper(),
            path=split.path,
            query=parse_qs(split.query),
            headers=request.headers,
            content=request.read(),
        )
        self.requests.append(rec)

        queue = self._routes.get((rec.method, rec.path))
        if queue is None:
            self.unmatched.append(rec)
            return httpx.Response(
                404,
                json={
                    "status": 404,
                    "error": "resource_not_found",
                    "message": f"no fake route for {rec.method} {rec.path}",
                },
            )

        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(item) and not isinstance(item, Reply):
            item = item(rec)
        assert isinstance(item, Reply)

        if item.delay:
            await asyncio.sleep(item.delay)
        if item.raises is not None:
            raise item.raises
        if item.content is not None:
            return httpx.Response(item.status, content=item.content, headers=item.headers)
        if item.json is not None:
            return httpx.Response(item.status, json=item.json, headers=item.headers)
        return httpx.Response(item.status, headers=item.headers)


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------

_CLEAN_CLOSE = object()
_DROP = object()


class FakeWebSocket:
    """
    Minimal stand-in for ``websockets``' client connection.

    * ``push(event)``    - server -> client message
    * ``drop()``         - network failure (``ConnectionClosedError``)
    * ``close_clean()``  - graceful close; ``async for`` simply ends, exactly
                           like with the real library
    * ``responder``      - optional ``fn(payload: dict, ws)`` called for every
                           JSON frame the client sends; lets a test play the
                           server's side of the conversation.
    """

    def __init__(self, responder: Callable[[dict, "FakeWebSocket"], Any] | None = None) -> None:
        self.sent: list[Any] = []
        self.responder = responder
        self.closed = False
        self._inbox: asyncio.Queue[Any] = asyncio.Queue()

    # -- inspection ---------------------------------------------------------
    @property
    def sent_json(self) -> list[dict]:
        out = []
        for raw in self.sent:
            if isinstance(raw, (str, bytes)):
                try:
                    out.append(json.loads(raw))
                except ValueError:
                    pass
        return out

    def sent_of_type(self, event_type: str) -> list[dict]:
        return [m for m in self.sent_json if m.get("type") == event_type]

    # -- server side --------------------------------------------------------
    def push(self, event: dict | str | bytes) -> None:
        self._inbox.put_nowait(json.dumps(event) if isinstance(event, dict) else event)

    def push_many(self, *events: dict | str | bytes) -> None:
        for e in events:
            self.push(e)

    def drop(self) -> None:
        self.closed = True
        self._inbox.put_nowait(_DROP)

    def close_clean(self) -> None:
        self.closed = True
        self._inbox.put_nowait(_CLEAN_CLOSE)

    # -- client side (what the SDK calls) -----------------------------------
    async def send(self, data: Any) -> None:
        if self.closed:
            raise ConnectionClosedError(None, None)
        self.sent.append(data)
        if self.responder is not None and isinstance(data, (str, bytes)):
            try:
                payload = json.loads(data)
            except ValueError:
                return
            result = self.responder(payload, self)
            if inspect.isawaitable(result):
                await result

    async def recv(self) -> Any:
        item = await self._inbox.get()
        if item is _DROP:
            raise ConnectionClosedError(None, None)
        if item is _CLEAN_CLOSE:
            raise ConnectionClosedOK(None, None)
        return item

    def __aiter__(self) -> "FakeWebSocket":
        return self

    async def __anext__(self) -> Any:
        item = await self._inbox.get()
        if item is _DROP:
            raise ConnectionClosedError(None, None)
        if item is _CLEAN_CLOSE:
            raise StopAsyncIteration
        return item

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._inbox.put_nowait(_CLEAN_CLOSE)

    async def __aenter__(self) -> "FakeWebSocket":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()


@dataclass
class ConnectCall:
    url: str
    kwargs: dict[str, Any]

    @property
    def headers(self) -> dict[str, str]:
        return dict(self.kwargs.get("additional_headers") or {})

    @property
    def query(self) -> dict[str, list[str]]:
        return parse_qs(urlsplit(self.url).query)

    @property
    def path(self) -> str:
        return urlsplit(self.url).path


def ws_rejection(status: int) -> InvalidStatus:
    """The exception ``websockets.connect`` raises when the handshake is refused."""
    return InvalidStatus(WsHandshakeResponse(status, "Rejected", Headers()))


class FakeWebsocketsModule:
    """Drop-in for the ``websockets`` module passed to ``SletClient``."""

    def __init__(self) -> None:
        self.connect_calls: list[ConnectCall] = []
        self.sockets: list[FakeWebSocket] = []
        self._plan: list[FakeWebSocket | BaseException] = []
        self.default_responder: Callable[[dict, FakeWebSocket], Any] | None = None

    def plan(self, *items: FakeWebSocket | BaseException) -> None:
        """Next ``connect()`` calls return / raise these, in order."""
        self._plan.extend(items)

    async def connect(self, url: str, **kwargs: Any) -> FakeWebSocket:
        self.connect_calls.append(ConnectCall(url, kwargs))
        item = self._plan.pop(0) if self._plan else FakeWebSocket(self.default_responder)
        if isinstance(item, BaseException):
            raise item
        self.sockets.append(item)
        return item

    @property
    def last(self) -> FakeWebSocket:
        return self.sockets[-1]


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------


class RecordingLogger:
    def __init__(self) -> None:
        self.records: list[tuple[str, str]] = []

    def _log(self, level: str, msg: str, *args: Any, **kwargs: Any) -> None:
        self.records.append((level, str(msg)))

    def debug(self, msg: str, *a: Any, **k: Any) -> None: self._log("debug", msg)
    def info(self, msg: str, *a: Any, **k: Any) -> None: self._log("info", msg)
    def warning(self, msg: str, *a: Any, **k: Any) -> None: self._log("warning", msg)
    def error(self, msg: str, *a: Any, **k: Any) -> None: self._log("error", msg)
    def exception(self, msg: str, *a: Any, **k: Any) -> None: self._log("error", msg)
    def critical(self, msg: str, *a: Any, **k: Any) -> None: self._log("critical", msg)

    def messages(self, level: str | None = None) -> list[str]:
        return [m for lvl, m in self.records if level is None or lvl == level]

    def has(self, level: str, *substrings: str) -> bool:
        return any(all(s in m for s in substrings) for m in self.messages(level))


# ---------------------------------------------------------------------------
# Data factories (built from the SDK's own models, then dumped to JSON)
# ---------------------------------------------------------------------------


def model_cfg(**overrides: Any) -> ModelConfig:
    base = dict(base_url="http://llm.test/v1", model="test-model", api_key="sk-test")
    base.update(overrides)
    return ModelConfig(**base)


def manifest(agent_id: str = "root", **overrides: Any) -> AgentManifest:
    overrides.setdefault("models", [model_cfg()])
    overrides.setdefault("system_prompt", "You are a test agent.")
    return AgentManifest(id=agent_id, **overrides)


def _now() -> datetime:
    return datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def agent_info(**overrides: Any) -> AgentInfo:
    data = dict(
        id=uuid.uuid4(),
        version="1",
        created_at=_now(),
        updated_at=_now(),
        permissions=AgentPermissions(),
    )
    data.update(overrides)
    return AgentInfo(**data)


def agent_with_manifest(m: AgentManifest, **overrides: Any) -> AgentInfoWithManifest:
    return AgentInfoWithManifest(**agent_info(**overrides).model_dump(), manifest=m)


def thread_info(**overrides: Any) -> ThreadInfo:
    data = dict(
        id=uuid.uuid4(),
        title="Test thread",
        created_at=_now(),
        updated_at=_now(),
        permissions=ThreadPermissions(),
    )
    data.update(overrides)
    return ThreadInfo(**data)


def thread_with_manifest(m: AgentManifest | None, **overrides: Any) -> ThreadWithManifest:
    return ThreadWithManifest(**thread_info(**overrides).model_dump(), manifest=m)


def thread_create_response(session_ids: dict[str, str] | None = None, **overrides: Any) -> ThreadCreateResponse:
    info = thread_info(**overrides)
    return ThreadCreateResponse(
        **info.model_dump(),
        session_ids=session_ids or {"root": str(info.id)},
    )


def dump(model: Any) -> Any:
    """Pydantic model -> JSON-compatible python structure (as a server would send)."""
    return model.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Scripted server replies for AgentSession tests
# ---------------------------------------------------------------------------


def answer_with(*chunks: str, thinking: str | None = None, structured: dict | None = None):
    """
    Responder that answers every ``message`` frame with the given chunks,
    followed by ``end_of_answer``.
    """

    def _responder(payload: dict, ws: FakeWebSocket) -> None:
        if payload.get("type") != "message":
            return
        msg = payload["msg"]
        if thinking:
            ws.push({"type": "thinking", "msg": msg, "chunk": thinking})
        for c in chunks:
            ws.push({"type": "chunk", "msg": msg, "chunk": c})
        if structured is not None:
            ws.push({"type": "structured_response", "msg": msg, "payload": structured})
        ws.push({"type": "end_of_answer", "msg": msg})

    return _responder


async def wait_until(predicate: Callable[[], bool], timeout: float = 2.0, step: float = 0.005) -> None:
    """Poll until ``predicate()`` is true (so tests never depend on fixed sleeps)."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(step)
