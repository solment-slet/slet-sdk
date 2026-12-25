"""AgentSession: connect, chat/stream, structured output, files, triggers, unsolicited messages, callbacks."""
from __future__ import annotations

import asyncio
import io
import types

import pytest
from pydantic import BaseModel

from _fakes import answer_with, manifest, model_cfg, reply, wait_until
from slet_sdk.aelite.agent import AgentSession, StructuredResponse, TextDelta, ThinkingDelta
from slet_sdk.aelite.types import StreamMode
from slet_sdk.exceptions import SletClientError
from slet_sdk.schemas import ErrorCode

UPLOAD = "/aelite/v1/upload/"


class Weather(BaseModel):
    city: str
    temp: int


# ===================================================================== connect


async def test_connect_builds_url_and_marks_session_connected(open_session, ws):
    s = await open_session(manifest(), stream_mode=StreamMode.message)
    call = ws.connect_calls[0]
    assert call.path == "/aelite/v1/agents/ws/thread-1"
    assert call.query == {
        "stream_mode": ["message"], "device": ["test-device"], "device_id": [s.device_id],
    }
    assert s._is_connected is True


async def test_device_is_omitted_when_empty(open_session, ws):
    await open_session(manifest(), device=None)
    assert "device" not in ws.connect_calls[0].query


async def test_invalid_stream_mode_is_rejected_at_construction(open_session):
    with pytest.raises(ValueError):
        await open_session(manifest(), stream_mode="loud", connect=False)


async def test_rejected_handshake_raises_and_notifies_on_error(client, open_session, ws):
    from _fakes import ws_rejection

    client.refresh_token = None  # no retry
    ws.plan(ws_rejection(403))
    s = await open_session(manifest(), connect=False)
    errors = []
    s.on_error = errors.append

    with pytest.raises(SletClientError) as exc:
        await s.connect()

    assert exc.value.status == 403 and exc.value.error == ErrorCode.WEBSOCKET_ERROR
    assert errors == [exc.value]
    assert s._is_connected is False


async def test_network_failure_on_connect_is_reported_and_reraised(open_session, ws):
    ws.plan(OSError("no route to host"))
    s = await open_session(manifest(), connect=False)
    errors = []
    s.on_error = errors.append
    with pytest.raises(OSError):
        await s.connect()
    assert len(errors) == 1 and isinstance(errors[0], OSError)


async def test_chat_before_connect_raises_network_error(open_session):
    s = await open_session(manifest(), connect=False)
    with pytest.raises(SletClientError) as exc:
        await s.chat("hello")
    assert exc.value.status == 599


async def test_disconnect_fails_pending_requests_and_stops_the_listener(open_session, ws):
    s = await open_session(manifest())
    task = asyncio.create_task(s.chat("never answered"))
    await wait_until(lambda: ws.last.sent_of_type("message"))

    await s.disconnect()

    with pytest.raises(SletClientError) as exc:
        await task
    assert exc.value.status == 599 and "Disconnected by client" in exc.value.message
    assert ws.last.closed and s._is_connected is False
    assert s._response_queues == {}
    with pytest.raises(SletClientError):
        await s.chat("again")


# ============================================================= chat / stream


async def test_chat_returns_joined_text_and_sends_expected_frame(open_session, ws):
    s = await open_session(manifest(), responder=answer_with("Hel", "lo", "!"))
    assert await s.chat("hi there") == "Hello!"

    frame = ws.last.sent_of_type("message")[0]
    assert set(frame) == {"type", "msg", "text"}
    assert frame["text"] == "hi there" and len(frame["msg"]) == 36  # uuid4


async def test_stream_yields_typed_items_in_order(open_session):
    s = await open_session(manifest(), responder=answer_with("A", "B", thinking="hmm"))
    items = [i async for i in s.stream("q")]
    assert items == [ThinkingDelta("hmm"), TextDelta("A"), TextDelta("B")]


async def test_chat_with_thinking_splits_the_two_channels(open_session):
    s = await open_session(manifest(), responder=answer_with("answer", thinking="let me think"))
    assert await s.chat_with_thinking("q") == ("answer", "let me think")


async def test_non_streamed_event_variants_are_understood(open_session, ws):
    def responder(payload, sock):
        if payload["type"] == "message":
            m = payload["msg"]
            sock.push({"type": "thinking_response", "msg": m, "payload": "deep thought"})
            sock.push({"type": "response", "msg": m, "payload": "whole answer"})
            sock.push({"type": "end_of_answer", "msg": m})

    s = await open_session(manifest(), responder=responder)
    assert await s.chat_with_thinking("q") == ("whole answer", "deep thought")


async def test_queue_is_cleaned_up_after_each_request(open_session):
    s = await open_session(manifest(), responder=answer_with("x"))
    await s.chat("1")
    await s.chat("2")
    assert s._response_queues == {}


async def test_concurrent_chats_are_routed_by_msg_id(open_session):
    def echo(payload, sock):
        if payload["type"] == "message":
            sock.push({"type": "chunk", "msg": payload["msg"], "chunk": "echo:" + payload["text"]})
            sock.push({"type": "end_of_answer", "msg": payload["msg"]})

    s = await open_session(manifest(), responder=echo)
    results = await asyncio.gather(*(s.chat(f"q{i}") for i in range(5)))
    assert results == [f"echo:q{i}" for i in range(5)]


async def test_interleaved_events_do_not_mix_between_requests(open_session, ws):
    s = await open_session(manifest())
    t1 = asyncio.create_task(s.chat("one"))
    t2 = asyncio.create_task(s.chat("two"))
    await wait_until(lambda: len(ws.last.sent_of_type("message")) == 2)
    m1, m2 = (f["msg"] for f in ws.last.sent_of_type("message"))

    ws.last.push_many(
        {"type": "chunk", "msg": m2, "chunk": "B1"},
        {"type": "chunk", "msg": m1, "chunk": "A1"},
        {"type": "end_of_answer", "msg": m1},
        {"type": "chunk", "msg": m2, "chunk": "B2"},
        {"type": "end_of_answer", "msg": m2},
    )
    assert (await t1, await t2) == ("A1", "B1B2")


# ----------------------------------------------------------- structured output


async def test_structured_response_with_json_schema_dict(open_session, ws):
    schema = {"type": "object", "properties": {"city": {"type": "string"}}}
    s = await open_session(manifest(), responder=answer_with("ignored", structured={"city": "Oslo"}))
    result = await s.chat("weather?", response_schema=schema)
    assert result == {"city": "Oslo"}
    assert ws.last.sent_of_type("message")[0]["response_schema"] == schema


async def test_structured_response_with_pydantic_class(open_session, ws):
    s = await open_session(manifest(), responder=answer_with(structured={"city": "Oslo", "temp": -3}))
    result = await s.chat("weather?", response_schema=Weather)
    assert result == Weather(city="Oslo", temp=-3)
    assert ws.last.sent_of_type("message")[0]["response_schema"] == Weather.model_json_schema()


async def test_structured_stream_yields_one_structured_item(open_session):
    s = await open_session(manifest(), responder=answer_with(structured={"a": 1}))
    items = [i async for i in s.stream("q", response_schema={"type": "object"})]
    assert items == [StructuredResponse(data={"a": 1})]


async def test_missing_structured_response_is_a_protocol_error(open_session):
    s = await open_session(manifest(), responder=answer_with("just text"))
    with pytest.raises(SletClientError) as exc:
        await s.chat("q", response_schema={"type": "object"})
    assert exc.value.error == ErrorCode.PROTOCOL_ERROR
    assert "without a structured response" in exc.value.message


async def test_structured_response_that_violates_the_pydantic_model(open_session):
    from pydantic import ValidationError

    s = await open_session(manifest(), responder=answer_with(structured={"city": "Oslo"}))
    with pytest.raises(ValidationError):
        await s.chat("q", response_schema=Weather)


async def test_chat_with_thinking_and_schema(open_session):
    s = await open_session(manifest(), responder=answer_with(thinking="t", structured={"city": "X", "temp": 1}))
    value, thinking = await s.chat_with_thinking("q", response_schema=Weather)
    assert value == Weather(city="X", temp=1) and thinking == "t"


async def test_bad_schema_type_is_rejected_before_anything_is_sent(open_session, ws):
    s = await open_session(manifest())
    with pytest.raises(TypeError, match="response_schema must be"):
        await s.chat("q", response_schema=42)  # type: ignore[arg-type]
    assert ws.last.sent_of_type("message") == []


# ----------------------------------------------------------------------- errors


async def test_server_error_event_raises_in_chat_and_hits_on_server_error(open_session):
    def responder(payload, sock):
        if payload["type"] == "message":
            sock.push(
                {
                    "type": "error",
                    "msg": payload["msg"],
                    "payload": {"status": 429, "error": "too_many_requests", "message": "slow down"},
                }
            )

    s = await open_session(manifest(), responder=responder)
    seen = []
    s.on_server_error = lambda err, msg_id: seen.append((err.status, err.message, msg_id))

    with pytest.raises(SletClientError) as exc:
        await s.chat("q")

    assert (exc.value.status, exc.value.error, exc.value.message) == (429, "too_many_requests", "slow down")
    assert len(seen) == 1 and seen[0][:2] == (429, "slow down") and seen[0][2]


async def test_malformed_error_payload_becomes_protocol_error(open_session):
    def responder(payload, sock):
        if payload["type"] == "message":
            sock.push({"type": "error", "msg": payload["msg"], "payload": {"unexpected": True}})

    s = await open_session(manifest(), responder=responder)
    with pytest.raises(SletClientError) as exc:
        await s.chat("q")
    assert exc.value.error == ErrorCode.PROTOCOL_ERROR
    assert "Malformed error payload" in exc.value.message


async def test_one_failing_request_does_not_affect_a_concurrent_one(open_session, ws):
    s = await open_session(manifest())
    good = asyncio.create_task(s.chat("good"))
    bad = asyncio.create_task(s.chat("bad"))
    await wait_until(lambda: len(ws.last.sent_of_type("message")) == 2)
    m_good, m_bad = (f["msg"] for f in ws.last.sent_of_type("message"))

    ws.last.push_many(
        {"type": "error", "msg": m_bad, "payload": {"status": 500, "error": "boom", "message": "x"}},
        {"type": "chunk", "msg": m_good, "chunk": "fine"},
        {"type": "end_of_answer", "msg": m_good},
    )
    assert await good == "fine"
    with pytest.raises(SletClientError):
        await bad


async def test_exception_while_processing_an_event_fails_that_request(open_session, monkeypatch):
    s = await open_session(manifest(), responder=answer_with("x"))
    errors = []
    s.on_error = errors.append

    async def boom(*a, **k):
        raise RuntimeError("kaput")

    monkeypatch.setattr(s, "_route_end", boom)
    with pytest.raises(SletClientError) as exc:
        await s.chat("q")
    assert "Failed to process event 'end_of_answer'" in exc.value.message
    assert errors and errors[0].error == ErrorCode.PROTOCOL_ERROR


# ------------------------------------------------------------------------ files


async def test_files_are_uploaded_and_referenced(open_session, server, ws):
    server.on("POST", UPLOAD, reply({"file_id": "f-1"}), reply({"file_id": "f-2"}))
    s = await open_session(manifest(), responder=answer_with("ok"))

    assert await s.chat("see attachments", files=["plain text", b"\x00\x01"]) == "ok"

    frame = ws.last.sent_of_type("message")[0]
    assert frame["attachments"] == [{"ref": "upload:f-1"}, {"ref": "upload:f-2"}]
    assert len(server.calls("POST", UPLOAD)) == 2


async def test_upload_file_str_bytes_and_filelike(open_session, server):
    server.on("POST", UPLOAD, reply({"file_id": "f"}))
    s = await open_session(manifest(), connect=False)

    await s.upload_file("héllo")
    await s.upload_file(b"\x01")
    sync_file = types.SimpleNamespace(read=lambda: b"%PDF", name="/tmp/dir/report.pdf")
    await s.upload_file(sync_file)

    class AsyncFile:
        name = "notes.txt"

        async def read(self):
            return b"async data"

    await s.upload_file(AsyncFile())
    await s.upload_file(io.BytesIO(b"anonymous"))

    parts = [r.multipart() for r in server.calls("POST", UPLOAD)]
    assert (parts[0]["file"].filename, parts[0]["file"].content_type) == ("text.txt", "text/plain")
    assert parts[0]["file"].body == "héllo".encode()
    assert parts[0]["mime_type"].body == b"text/plain"
    assert (parts[1]["file"].filename, parts[1]["file"].content_type) == ("file.bin", "application/octet-stream")
    assert (parts[2]["file"].filename, parts[2]["file"].content_type) == ("report.pdf", "application/pdf")
    assert (parts[3]["file"].filename, parts[3]["file"].body) == ("notes.txt", b"async data")
    assert parts[4]["file"].filename == "upload.bin"


async def test_unsupported_file_type_aborts_before_the_message_is_sent(open_session, ws):
    s = await open_session(manifest())
    with pytest.raises(TypeError, match="Unsupported file type: int"):
        await s.chat("q", files=[123])
    assert ws.last.sent_of_type("message") == []


# ---------------------------------------------------------------------- trigger


async def test_trigger_sends_event_and_returns_msg_id(open_session, ws):
    s = await open_session(manifest())
    msg_id = await s.trigger("daily_report", {"day": "mon"}, response_schema=Weather)
    frame = ws.last.sent_of_type("trigger")[0]
    assert frame == {
        "type": "trigger",
        "msg": msg_id,
        "name": "daily_report",
        "payload": {"day": "mon"},
        "response_schema": Weather.model_json_schema(),
    }


async def test_trigger_defaults_to_empty_payload_and_no_schema(open_session, ws):
    s = await open_session(manifest())
    await s.trigger("ping")
    frame = ws.last.sent_of_type("trigger")[0]
    assert frame["payload"] == {} and "response_schema" not in frame


async def test_trigger_requires_a_connection(open_session):
    s = await open_session(manifest(), connect=False)
    with pytest.raises(ConnectionError):
        await s.trigger("ping")


async def test_answer_to_a_trigger_arrives_via_on_message(open_session, ws):
    s = await open_session(manifest())
    got = []
    s.on_message = lambda text, thinking, msg_id: got.append((text, thinking, msg_id))

    msg_id = await s.trigger("daily")
    ws.last.push_many(
        {"type": "thinking", "msg": msg_id, "chunk": "plan"},
        {"type": "chunk", "msg": msg_id, "chunk": "Good "},
        {"type": "chunk", "msg": msg_id, "chunk": "morning"},
        {"type": "end_of_answer", "msg": msg_id},
    )
    await wait_until(lambda: got)
    assert got == [("Good morning", "plan", msg_id)]


# -------------------------------------------------------- unsolicited messages


async def test_unsolicited_messages_are_buffered_per_msg_id(open_session, ws):
    s = await open_session(manifest())
    got = []
    s.on_message = lambda text, thinking, msg_id: got.append((msg_id, text, thinking))

    ws.last.push_many(
        {"type": "chunk", "msg": "a", "chunk": "A1 "},
        {"type": "chunk", "msg": "b", "chunk": "B1 "},
        {"type": "thinking", "msg": "a", "chunk": "ta"},
        {"type": "chunk", "msg": "a", "chunk": "A2"},
        {"type": "end_of_answer", "msg": "a"},
        {"type": "chunk", "msg": "b", "chunk": "B2"},
        {"type": "end_of_answer", "msg": "b"},
    )
    await wait_until(lambda: len(got) == 2)
    assert got == [("a", "A1 A2", "ta"), ("b", "B1 B2", "")]
    assert s._unsolicited_buffers == {}


async def test_structured_unsolicited_answer_uses_its_own_callback(open_session, ws):
    s = await open_session(manifest())
    texts, structured = [], []
    s.on_message = lambda *a: texts.append(a)
    s.on_structured_response = lambda data, msg_id: structured.append((data, msg_id))

    ws.last.push_many(
        {"type": "structured_response", "msg": "m", "payload": {"k": 1}},
        {"type": "end_of_answer", "msg": "m"},
    )
    await wait_until(lambda: structured)
    assert structured == [({"k": 1}, "m")] and texts == []


async def test_unsolicited_streaming_mode_hands_out_one_generator_per_msg(open_session, ws):
    s = await open_session(manifest())
    s.stream_unsolicited = True
    collected: dict[str, list] = {}
    tasks = []

    def on_stream(msg_id, gen):
        async def drain():
            collected[msg_id] = [item async for item in gen]

        tasks.append(asyncio.create_task(drain()))

    s.on_incoming_stream = on_stream
    ws.last.push_many(
        {"type": "chunk", "msg": "a", "chunk": "x"},
        {"type": "chunk", "msg": "b", "chunk": "y"},
        {"type": "structured_response", "msg": "a", "payload": {"z": 1}},
        {"type": "end_of_answer", "msg": "a"},
        {"type": "end_of_answer", "msg": "b"},
    )
    await wait_until(lambda: len(tasks) == 2)
    await asyncio.gather(*tasks)
    assert collected == {
        "a": [TextDelta("x"), StructuredResponse({"z": 1})],
        "b": [TextDelta("y")],
    }


async def test_unsolicited_event_without_msg_is_reported_and_dropped(open_session, ws):
    s = await open_session(manifest())
    errors = []
    s.on_error = errors.append
    ws.last.push({"type": "chunk", "chunk": "orphan"})
    await wait_until(lambda: errors)
    assert errors[0].error == ErrorCode.PROTOCOL_ERROR and "without msg" in errors[0].message


async def test_error_for_an_unsolicited_message_discards_its_buffer(open_session, ws):
    s = await open_session(manifest())
    seen = []
    s.on_server_error = lambda err, msg_id: seen.append((err.message, msg_id))
    ws.last.push_many(
        {"type": "chunk", "msg": "m", "chunk": "partial"},
        {"type": "error", "msg": "m", "payload": {"status": 500, "error": "boom", "message": "failed"}},
    )
    await wait_until(lambda: seen)
    assert seen == [("failed", "m")] and s._unsolicited_buffers == {}


# ---------------------------------------------------------- misc. server events


async def test_tool_start_and_model_changed_callbacks(open_session, ws):
    s = await open_session(manifest())
    tools, models = [], []
    s.on_tool_start = lambda name, msg_id: tools.append((name, msg_id))
    s.on_model_change = lambda provider, chain, source: models.append((provider, chain, source))

    ws.last.push_many(
        {"type": "tool_start", "msg": "m1", "payload": {"name": "search"}},
        {"type": "model_changed", "payload": {"provider": "p", "models": ["a", "b"]}},
        {"type": "model_changed", "payload": {"provider": "q", "models": ["c"], "source": "client"}},
    )
    await wait_until(lambda: len(models) == 2)
    assert tools == [("search", "m1")]
    assert models == [("p", ["a", "b"], "server"), ("q", ["c"], "client")]


async def test_unknown_and_confirmation_events_are_ignored_silently(open_session, ws, logger):
    s = await open_session(manifest(), responder=answer_with("still works"))
    errors = []
    s.on_error = errors.append
    ws.last.push_many({"type": "stream_mode_changed", "mode": "message"}, {"type": "from_the_future"})
    assert await s.chat("q") == "still works"
    assert errors == []
    assert logger.has("debug", "Unknown event type")


@pytest.mark.parametrize(
    "garbage, fragment",
    [("this is not json", "not valid JSON"), ("[1, 2, 3]", "unknown format"), ('{"no_type": 1}', "unknown format")],
)
async def test_garbage_frames_are_reported_but_do_not_kill_the_listener(open_session, ws, garbage, fragment):
    s = await open_session(manifest(), responder=answer_with("alive"))
    errors = []
    s.on_error = errors.append

    ws.last.push(garbage)
    await wait_until(lambda: errors)

    assert errors[0].error == ErrorCode.PROTOCOL_ERROR and fragment in errors[0].message
    assert await s.chat("q") == "alive"


# --------------------------------------------------------------------- callbacks


async def test_exception_in_sync_callback_goes_to_on_error_as_callback_error(open_session, ws):
    s = await open_session(manifest(), responder=answer_with("ok"))
    errors = []
    s.on_error = errors.append

    def bad(*args):
        raise ValueError("callback broke")

    s.on_tool_start = bad
    ws.last.push({"type": "tool_start", "msg": "m", "payload": {"name": "t"}})
    await wait_until(lambda: errors)

    assert errors[0].status == 600 and errors[0].error == ErrorCode.CALLBACK_ERROR
    assert "callback broke" in errors[0].message
    assert await s.chat("q") == "ok"  # listener survived


async def test_async_callbacks_are_supported(open_session, ws):
    s = await open_session(manifest())
    got = []

    async def on_message(text, thinking, msg_id):
        await asyncio.sleep(0)
        got.append(text)

    s.on_message = on_message
    ws.last.push_many({"type": "chunk", "msg": "m", "chunk": "hey"}, {"type": "end_of_answer", "msg": "m"})
    await wait_until(lambda: got)
    assert got == ["hey"]


async def test_broken_on_error_callback_cannot_crash_the_session(open_session, ws):
    s = await open_session(manifest(), responder=answer_with("ok"))

    def bad_on_error(err):
        raise RuntimeError("handler of errors is broken too")

    s.on_error = bad_on_error
    ws.last.push("not json")
    assert await s.chat("q") == "ok"


# -------------------------------------------------------------- runtime settings


async def test_set_models_sends_chain_with_keys_in_a_dedicated_event(open_session, ws):
    s = await open_session(manifest())
    await s.set_models([model_cfg(model="primary", api_key="sk-1"), model_cfg(model="backup", api_key="sk-2")])
    frame = ws.last.sent_of_type("set_models")[0]
    assert [m["model"] for m in frame["models"]] == ["primary", "backup"]
    assert [m["api_key"] for m in frame["models"]] == ["sk-1", "sk-2"]
    assert "sk-1" not in ws.connect_calls[0].url  # never in the query string


@pytest.mark.parametrize("mode", [StreamMode.silent, "message"])
async def test_set_stream_mode_event(open_session, ws, mode):
    s = await open_session(manifest())
    await s.set_stream_mode(mode)
    assert ws.last.sent_of_type("set_stream_mode")[0]["mode"] == StreamMode(mode).value


async def test_runtime_settings_require_a_connection(open_session):
    s = await open_session(manifest(), connect=False)
    with pytest.raises(ConnectionError):
        await s.set_models([model_cfg()])
    with pytest.raises(ConnectionError):
        await s.set_stream_mode(StreamMode.tokens)