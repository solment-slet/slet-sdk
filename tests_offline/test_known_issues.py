"""
Known defects, written as the behaviour we would *expect*.

Every test here is ``xfail(strict=False)``:

* while the defect exists the test "fails as expected" (reported as ``xfailed``);
* once someone fixes it the test starts passing, ``strict`` turns that into a
  failure, and the marker has to be removed - the test then becomes a normal
  regression test.

Nothing in this file needs a server.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest

from _fakes import (
    FakeWebSocket,
    Reply,
    dump,
    make_jwt,
    manifest,
    reply,
    thread_create_response,
    thread_info,
    thread_with_manifest,
    wait_until,
    ws_rejection,
)
from slet_sdk.aelite.exceptions import ManifestNotAvailableError
from slet_sdk.aelite.tools import tool
from slet_sdk.exceptions import SletClientError

THREADS = "/aelite/v1/threads/"
REFRESH = "/identify/v1/refresh"


# ------------------------------------------------------------------- REST layer


async def test_update_thread_accepts_a_manifest_on_its_own(client, server):
    tid = uuid.uuid4()
    server.on("PUT", f"{THREADS}{tid}", reply(dump(thread_info(id=tid))))
    await client.aelite.threads.update_thread(tid, manifest=manifest("changed"))
    assert server.requests[0].json["manifest"]["id"] == "changed"


async def test_create_thread_rejects_agent_and_manifest_together(client, server):
    server.on("POST", THREADS, reply(dump(thread_create_response()), status=201))
    with pytest.raises(ValueError):
        await client.aelite.threads.create_thread(agent=uuid.uuid4(), manifest=manifest())


@pytest.mark.parametrize(
    "content",
    [b'["upstream", "failed"]', b'"oops"', b"42", b"null",
     b"<html>502</html>", b'{"error": "Bad Gateway"}'],
)
async def test_unexpected_error_body_still_gives_a_client_error(client, server, content):
    server.on("GET", "/x", Reply(status=502, content=content))
    with pytest.raises(SletClientError):
        await client.request("GET", "/x")


# ---------------------------------------------------------------------- connect()


async def test_connect_with_thread_info_and_no_manifest(client, server, ws, track):
    info = thread_info()
    server.on("GET", f"{THREADS}{info.id}", reply(dump(thread_with_manifest(manifest(), id=info.id))))
    session = track(await client.aelite.connect(info))
    assert session.thread_id == str(info.id)


async def test_connect_to_a_thread_whose_manifest_is_hidden_gives_a_clear_error(client, server, ws):
    tid = uuid.uuid4()
    server.on("GET", f"{THREADS}{tid}", reply(dump(thread_with_manifest(None, id=tid))))
    with pytest.raises(ManifestNotAvailableError, match="read_manifest"):
        await client.aelite.connect(tid)


@pytest.mark.xfail(
    strict=False,
    reason="connect() documents that `device` is generated automatically when omitted, but the "
    "resource passes device=None explicitly, which overrides AgentSession's default.",
)
async def test_connect_generates_a_device_name_when_none_is_given(client, ws, track):
    track(await client.aelite.connect("t1", manifest=manifest()))
    assert ws.connect_calls[0].query.get("device")


@pytest.mark.xfail(
    strict=False,
    reason="_build_session_tree: if a sub-agent fails to connect, the already-connected parent "
    "sessions are neither closed nor returned, so their sockets and listeners leak.",
)
async def test_failed_sub_agent_connection_does_not_leak_the_parent(client, ws):
    client.refresh_token = None
    ws.plan(FakeWebSocket(), ws_rejection(403))
    m = manifest("root", sub_agents=[manifest("child")])
    with pytest.raises(SletClientError):
        await client.aelite.connect("T", manifest=m)
    assert ws.sockets[0].closed


# ------------------------------------------------------------------ AgentSession


@pytest.mark.xfail(
    strict=False,
    reason="set_stream_mode() only sends the event; session.stream_mode and the connect URL keep the old "
    "value, so a reconnect silently goes back to the original mode.",
)
async def test_set_stream_mode_survives_a_reconnect(open_session, ws):
    s = await open_session(manifest())
    await s.set_stream_mode("message")

    ws.sockets[0].drop()
    await wait_until(lambda: len(ws.sockets) == 2 and s._is_connected)

    assert ws.connect_calls[1].query["stream_mode"] == ["message"]


@pytest.mark.xfail(
    strict=False,
    reason="_listen_loop ends silently when the server closes the connection gracefully (code 1000): "
    "`async for` just stops, nothing marks the session disconnected, nothing reconnects and every "
    "pending chat()/stream() waits forever. (Reproduced against the real `websockets` library too, "
    "see test_ws_loopback.py.)",
)
async def test_graceful_server_close_does_not_leave_requests_hanging(open_session, ws):
    s = await open_session(manifest())
    s.max_reconnect_attempts = 1
    task = asyncio.create_task(s.chat("q"))
    try:
        await wait_until(lambda: ws.sockets[0].sent_of_type("message"))
        ws.sockets[0].close_clean()
        with pytest.raises(SletClientError):
            await asyncio.wait_for(task, 0.5)
    finally:
        task.cancel()


@pytest.mark.xfail(
    strict=False,
    reason="_reconnect_loop only treats SletClientError 401/403 as fatal, but a rejected handshake "
    "surfaces as websockets' InvalidStatus, so a revoked session is retried max_reconnect_attempts times.",
)
async def test_rejected_handshake_during_reconnect_stops_early(client, server, open_session, ws):
    server.on("POST", REFRESH, reply({"access_token": make_jwt(), "refresh_token": "r", "token_type": "bearer"}))
    s = await open_session(manifest())
    s.max_reconnect_attempts = 5
    ws.plan(*[ws_rejection(403) for _ in range(40)])

    ws.sockets[0].drop()
    await wait_until(lambda: s._reconnect_event.is_set() and len(ws.connect_calls) > 1)
    await asyncio.sleep(0.05)

    assert len(ws.connect_calls) <= 3  # initial + one attempt (which itself retries once)


@pytest.mark.xfail(
    strict=False,
    reason="register_tools() warns about every declared-but-missing tool after *each* call, so "
    "registering tools in several batches produces false alarms for the later batches.",
)
async def test_registering_tools_in_batches_does_not_warn_prematurely(open_session, logger):
    @tool
    def first():
        """First."""

    @tool
    def second():
        """Second."""

    s = await open_session(manifest(tools=[first, second]), connect=False)
    s.register_tools([first])
    s.register_tools([second])
    assert logger.messages("warning") == []


@pytest.mark.xfail(
    strict=False,
    reason="_invoke_callback reports exceptions of *sync* callbacks to on_error as CallbackError, "
    "but an async callback runs in a bare task, so its exception never reaches on_error.",
)
async def test_exception_in_async_callback_reaches_on_error(open_session, ws):
    s = await open_session(manifest())
    errors = []
    s.on_error = errors.append

    async def bad(*args):
        raise ValueError("async callback broke")

    s.on_tool_start = bad
    ws.last.push({"type": "tool_start", "msg": "m", "payload": {"name": "t"}})
    await asyncio.sleep(0.05)

    assert errors and errors[0].error == "callback_error"
