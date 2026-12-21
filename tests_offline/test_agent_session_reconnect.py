"""AgentSession: connection loss, automatic reconnect, give-up conditions, manual disconnect."""
from __future__ import annotations

import asyncio

import pytest

from _fakes import (
    FakeWebSocket,
    answer_with,
    error_reply,
    make_jwt,
    manifest,
    reply,
    wait_until,
)
from slet_sdk.aelite.agent import StructuredResponse, TextDelta
from slet_sdk.exceptions import SletClientError
from slet_sdk.schemas import ErrorCode

REFRESH = "/identify/v1/refresh"


async def reconnected(session, ws, sockets: int = 2) -> None:
    await wait_until(lambda: len(ws.sockets) >= sockets and session._is_connected and session._reconnect_event.is_set())


# ============================================================ successful recovery


async def test_dropped_connection_is_re_established_and_chat_works_again(open_session, ws):
    s = await open_session(manifest(), responder=answer_with("hello again"))
    errors = []
    s.on_error = errors.append

    ws.sockets[0].drop()
    await reconnected(s, ws)

    assert len(errors) == 1 and errors[0].status == 599 and errors[0].error == ErrorCode.NETWORK_ERROR
    assert await s.chat("q") == "hello again"
    assert len(ws.sockets[1].sent_of_type("message")) == 1  # went out over the NEW socket
    assert ws.sockets[0].sent_of_type("message") == []


async def test_reconnect_uses_the_same_url_with_a_fresh_token(client, server, open_session, ws):
    new = make_jwt()
    server.on("POST", REFRESH, reply({"access_token": new, "refresh_token": "r2", "token_type": "bearer"}))
    s = await open_session(manifest())

    client.access_token = make_jwt(-60)  # expired by the time we reconnect
    ws.sockets[0].drop()
    await reconnected(s, ws)

    first, second = ws.connect_calls
    assert second.url == first.url
    assert second.headers["Authorization"] == f"Bearer {new}"


async def test_request_in_flight_fails_with_network_error_instead_of_hanging(open_session, ws):
    s = await open_session(manifest())
    s.max_reconnect_attempts = 1
    task = asyncio.create_task(s.chat("long question"))
    await wait_until(lambda: ws.last.sent_of_type("message"))

    ws.sockets[0].push({"type": "chunk", "msg": ws.sockets[0].sent_of_type("message")[0]["msg"], "chunk": "partial"})
    ws.sockets[0].drop()

    with pytest.raises(SletClientError) as exc:  # a truncated answer is never returned as success
        await asyncio.wait_for(task, 2)
    assert exc.value.status == 599


async def test_chat_started_during_reconnect_waits_and_then_succeeds(open_session, ws):
    s = await open_session(manifest(), responder=answer_with("patience paid off"))
    s.reconnect_delay = 0.05
    ws.plan(OSError("still down"))  # first reconnect attempt fails, second one works

    ws.sockets[0].drop()
    await wait_until(lambda: not s._reconnect_event.is_set())

    task = asyncio.create_task(s.chat("hurry"))
    await asyncio.sleep(0.02)
    assert not task.done()  # parked on the reconnect event, not failed

    assert await asyncio.wait_for(task, 2) == "patience paid off"
    assert len(ws.connect_calls) == 3  # initial + failed + successful


async def test_each_failed_attempt_is_reported_and_retried(open_session, ws):
    s = await open_session(manifest())
    errors = []
    s.on_error = errors.append
    ws.plan(OSError("a"), OSError("b"))

    ws.sockets[0].drop()
    await reconnected(s, ws)

    assert len(ws.connect_calls) == 4
    assert len(errors) == 3  # the drop itself + two failed attempts
    assert "attempt 1 failed" in errors[1].message and "attempt 2 failed" in errors[2].message


async def test_only_one_listener_runs_after_a_reconnect(open_session, ws):
    s = await open_session(manifest())
    got = []
    s.on_message = lambda text, thinking, msg_id: got.append(text)

    ws.sockets[0].drop()
    await reconnected(s, ws)

    ws.sockets[1].push_many({"type": "chunk", "msg": "m", "chunk": "once"}, {"type": "end_of_answer", "msg": "m"})
    await wait_until(lambda: got)
    await asyncio.sleep(0.02)
    assert got == ["once"]


async def test_reconnect_after_a_previous_manual_state_re_enables_reconnects(open_session, ws):
    s = await open_session(manifest())
    ws.sockets[0].drop()
    await reconnected(s, ws)
    assert s._manual_disconnect is False

    ws.sockets[1].drop()  # a second outage works the same way
    await reconnected(s, ws, sockets=3)


# ===================================================== state cleanup on connection loss


async def test_unsolicited_stream_is_terminated_with_an_error(open_session, ws):
    s = await open_session(manifest())
    s.stream_unsolicited = True
    outcome = {}

    def on_stream(msg_id, gen):
        async def drain():
            try:
                outcome["items"] = [i async for i in gen]
            except SletClientError as e:
                outcome["error"] = e

        outcome["task"] = asyncio.create_task(drain())

    s.on_incoming_stream = on_stream
    ws.sockets[0].push({"type": "chunk", "msg": "m", "chunk": "half a sent"})
    await wait_until(lambda: "task" in outcome)

    ws.sockets[0].drop()
    await asyncio.wait_for(outcome["task"], 2)

    assert outcome["error"].status == 599 and "items" not in outcome


async def test_half_received_buffered_message_is_discarded_not_delivered(open_session, ws):
    s = await open_session(manifest())
    delivered = []
    s.on_message = lambda *a: delivered.append(a)

    ws.sockets[0].push({"type": "chunk", "msg": "m", "chunk": "partial"})
    await wait_until(lambda: "m" in s._unsolicited_buffers)
    ws.sockets[0].drop()
    await reconnected(s, ws)
    assert s._unsolicited_buffers == {}

    ws.sockets[1].push({"type": "end_of_answer", "msg": "m"})  # the tail of the lost message
    await asyncio.sleep(0.03)
    assert delivered == []


# ================================================================ giving up


async def test_gives_up_after_max_attempts(open_session, ws, logger):
    s = await open_session(manifest())
    s.max_reconnect_attempts = 2
    errors = []
    s.on_error = errors.append
    ws.plan(OSError("a"), OSError("b"))

    ws.sockets[0].drop()
    await wait_until(lambda: len(ws.connect_calls) == 3 and s._reconnect_event.is_set())

    assert s._is_connected is False
    assert "Maximum attempts reached" in errors[-1].message
    assert logger.has("error", "Reconnect loop failed")
    with pytest.raises(SletClientError, match="not connected"):
        await s.chat("anyone there?")


async def test_authentication_failure_stops_retrying_immediately(client, server, open_session, ws):
    server.on("POST", REFRESH, error_reply(401, ErrorCode.TOKEN_REFRESH_ERROR, "refresh token revoked"))
    s = await open_session(manifest())
    s.max_reconnect_attempts = 5
    errors = []
    s.on_error = errors.append

    client.access_token = make_jwt(-60)  # forces a refresh, which is refused
    ws.sockets[0].drop()
    await wait_until(lambda: s._reconnect_event.is_set() and len(errors) >= 2)
    await asyncio.sleep(0.03)

    assert len(ws.connect_calls) == 1  # never even got as far as another handshake
    assert len(server.calls("POST", REFRESH)) == 1
    assert s._is_connected is False


async def test_manual_disconnect_never_triggers_a_reconnect(open_session, ws):
    s = await open_session(manifest())
    errors = []
    s.on_error = errors.append

    await s.disconnect()
    await asyncio.sleep(0.05)

    assert len(ws.sockets) == 1 and errors == []
    assert s._reconnect_event.is_set()


async def test_late_listener_failure_after_manual_disconnect_is_ignored(open_session, ws):
    """Guard for the race where the socket dies at the very moment ``disconnect()`` runs."""
    from slet_sdk.schemas.errors import NetworkError

    s = await open_session(manifest())
    errors = []
    s.on_error = errors.append
    s._manual_disconnect = True

    await s._on_listener_failure(NetworkError(message="late failure"))
    await asyncio.sleep(0.03)

    assert len(ws.sockets) == 1 and errors == []
