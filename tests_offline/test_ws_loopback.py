"""
Contract tests against the *real* ``websockets`` library.

The fake WebSocket used elsewhere is only as good as our idea of how the real
library behaves, so these few tests spin up a throw-away server on
127.0.0.1 (ephemeral port, nothing leaves the machine) and talk to it with an
unmodified ``SletClient``.

Skip them with ``pytest -m "not loopback"`` if sockets are not available.
"""
from __future__ import annotations

import asyncio
import json
from urllib.parse import parse_qs, urlsplit

import pytest
from websockets.asyncio.server import serve

from _fakes import make_jwt, manifest, wait_until
from slet_sdk import SletClient
from slet_sdk.aelite.manifest import SileroTTSConfig
from slet_sdk.aelite.types import TTSStreamConfig
from slet_sdk.exceptions import SletClientError

pytestmark = pytest.mark.loopback


class LoopbackServer:
    """Starts ``handler`` on a free local port and records every handshake."""

    def __init__(self, handler):
        self._handler = handler
        self.handshakes: list[dict] = []
        self._server = None
        self.port = 0

    async def _wrapped(self, connection):
        req = connection.request
        split = urlsplit(req.path)
        self.handshakes.append(
            {
                "path": split.path,
                "query": parse_qs(split.query),
                "authorization": req.headers.get("Authorization"),
            }
        )
        await self._handler(connection, len(self.handshakes))

    async def __aenter__(self):
        self._server = await serve(self._wrapped, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        await self._server.wait_closed()

    def client(self) -> SletClient:
        c = SletClient(f"http://127.0.0.1:{self.port}")
        c.access_token = make_jwt()
        c.refresh_token = "refresh"
        return c


async def answer_messages(connection, text: str = "Hello from the server"):
    async for raw in connection:
        data = json.loads(raw)
        if data["type"] == "message":
            half = len(text) // 2
            for part in (text[:half], text[half:]):
                await connection.send(json.dumps({"type": "chunk", "msg": data["msg"], "chunk": part}))
            await connection.send(json.dumps({"type": "end_of_answer", "msg": data["msg"]}))


async def test_real_round_trip_with_auth_headers_and_query(track):
    async def handler(connection, n):
        await answer_messages(connection)

    async with LoopbackServer(handler) as srv:
        client = srv.client()
        try:
            s = track(await client.aelite.connect("thread-42", manifest=manifest(), device="loop-dev"))
            assert await asyncio.wait_for(s.chat("hi"), 5) == "Hello from the server"
        finally:
            await client.close()

        hs = srv.handshakes[0]
        assert hs["path"] == "/aelite/v1/agents/ws/thread-42"
        assert hs["query"] == {"stream_mode": ["tokens"], "device": ["loop-dev"]}
        assert hs["authorization"] == f"Bearer {client.access_token}"


async def test_abnormal_close_triggers_a_real_reconnect(track):
    async def handler(connection, n):
        if n == 1:
            await connection.recv()  # wait for the first request ...
            await connection.close(code=1011)  # ... and die in the middle of it
        else:
            await answer_messages(connection, "second life")

    async with LoopbackServer(handler) as srv:
        client = srv.client()
        try:
            s = track(await client.aelite.connect("t", manifest=manifest()))
            s.reconnect_delay = 0

            with pytest.raises(SletClientError) as exc:
                await asyncio.wait_for(s.chat("first"), 5)
            assert exc.value.status == 599

            await wait_until(lambda: len(srv.handshakes) == 2 and s._is_connected, timeout=5)
            assert await asyncio.wait_for(s.chat("second"), 5) == "second life"
        finally:
            await client.close()


@pytest.mark.xfail(
    strict=True,
    reason="Real-library confirmation of the graceful-close defect: after close code 1000 the listener "
    "ends silently, the session still says it is connected and chat() never returns.",
)
async def test_graceful_close_by_server_must_not_hang_chat(track):
    async def handler(connection, n):
        await connection.recv()
        await connection.close(code=1000)

    async with LoopbackServer(handler) as srv:
        client = srv.client()
        try:
            s = track(await client.aelite.connect("t", manifest=manifest()))
            s.reconnect_delay = 0
            s.max_reconnect_attempts = 1
            task = asyncio.create_task(s.chat("hello?"))
            try:
                with pytest.raises(SletClientError):
                    await asyncio.wait_for(task, 1)
            finally:
                task.cancel()
        finally:
            await client.close()


async def test_tts_binary_frames_round_trip():
    seen: dict = {}

    async def handler(connection, n):
        config = json.loads(await connection.recv())
        seen["config"] = config
        await connection.send(
            json.dumps({"event": "config", "sample_rate": 22050, "sample_width": 2, "channels": 1})
        )
        async for raw in connection:
            msg = json.loads(raw)
            if msg.get("last"):
                await connection.send(b"\x00\x01\x02\x03")
                await connection.send(json.dumps({"event": "done"}))
                return

    async def text():
        yield "Hello there. "
        yield "Bye."

    async with LoopbackServer(handler) as srv:
        client = srv.client()
        try:
            items = [
                i
                async for i in client.aelite.tts.stream_tts(text(), SileroTTSConfig(speaker="xenia"))
            ]
        finally:
            await client.close()

    assert items == [TTSStreamConfig(22050, 2, 1), b"\x00\x01\x02\x03"]
    assert seen["config"]["engine"] == "silero" and seen["config"]["speaker"] == "xenia"
    assert srv.handshakes[0]["path"] == "/aelite/v1/tts/ws"
    assert srv.handshakes[0]["authorization"].startswith("Bearer ")
