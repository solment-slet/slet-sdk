"""AeliteResource.connect / get_session_from_*: session-tree building and thread-id mapping."""
from __future__ import annotations

import uuid

import pytest

from _fakes import (
    agent_info,
    agent_with_manifest,
    dump,
    manifest,
    reply,
    thread_create_response,
    thread_info,
    thread_with_manifest,
    ws_rejection,
)
from slet_sdk.aelite.agent import AgentSession
from slet_sdk.exceptions import SletClientError

AGENTS = "/aelite/v1/agents/"
THREADS = "/aelite/v1/threads/"


def family() -> "manifest":
    """root -> child -> grandchild, plus a sibling."""
    return manifest(
        "root",
        sub_agents=[
            manifest("child", sub_agents=[manifest("grandchild")]),
            manifest("sibling"),
        ],
    )


def ws_paths(ws) -> list[str]:
    return [c.path for c in ws.connect_calls]


# ------------------------------------------------------------------- connect()


async def test_connect_by_uuid_fetches_manifest_and_opens_root(client, server, ws, track):
    tid = uuid.uuid4()
    server.on("GET", f"{THREADS}{tid}", reply(dump(thread_with_manifest(manifest("root"), id=tid))))

    session = track(await client.aelite.connect(tid))

    assert isinstance(session, AgentSession)
    assert session.thread_id == str(tid) and session.manifest.id == "root"
    assert ws_paths(ws) == [f"/aelite/v1/agents/ws/{tid}"]
    assert ws.connect_calls[0].query["stream_mode"] == ["tokens"]


async def test_connect_accepts_uuid_as_string(client, server, ws, track):
    tid = uuid.uuid4()
    server.on("GET", f"{THREADS}{tid}", reply(dump(thread_with_manifest(manifest(), id=tid))))
    session = track(await client.aelite.connect(str(tid)))
    assert session.thread_id == str(tid)


async def test_connect_with_manifest_does_not_touch_http(client, server, ws, track):
    track(await client.aelite.connect("any-thread-id", manifest=manifest()))
    assert server.requests == []
    assert ws_paths(ws) == ["/aelite/v1/agents/ws/any-thread-id"]


async def test_device_and_stream_mode_reach_the_websocket_url(client, ws, track):
    track(
        await client.aelite.connect(
            "t1", manifest=manifest(), device="Kitchen speaker", stream_mode="message"
        )
    )
    query = ws.connect_calls[0].query
    assert query["device"] == ["Kitchen speaker"]
    assert query["stream_mode"] == ["message"]


async def test_connect_sends_bearer_token_in_handshake(client, ws, track):
    track(await client.aelite.connect("t1", manifest=manifest()))
    assert ws.connect_calls[0].headers["Authorization"] == f"Bearer {client.access_token}"


# ---------------------------------------------------------------- session tree


async def test_sub_agents_get_derived_thread_ids(client, ws, track):
    root = track(await client.aelite.connect("T", manifest=family()))

    assert sorted(ws_paths(ws)) == sorted(
        [
            "/aelite/v1/agents/ws/T",
            "/aelite/v1/agents/ws/T_child",
            "/aelite/v1/agents/ws/T_child_grandchild",
            "/aelite/v1/agents/ws/T_sibling",
        ]
    )
    assert set(root.sub) == {"child", "sibling"}
    assert set(root.sub["child"].sub) == {"grandchild"}
    assert root.sub["child"].thread_id == "T_child"
    assert root.sub["child"].sub["grandchild"].thread_id == "T_child_grandchild"


async def test_sub_agents_reachable_as_attributes(client, track):
    root = track(await client.aelite.connect("T", manifest=family()))
    assert root.child is root.sub["child"]
    assert root.child.grandchild.thread_id == "T_child_grandchild"
    with pytest.raises(AttributeError, match="Sub-agent 'ghost' not found"):
        root.ghost


async def test_recursion_false_opens_only_the_root(client, ws, track):
    root = track(await client.aelite.connect("T", manifest=family(), recursion=False))
    assert root.sub == {}
    assert ws_paths(ws) == ["/aelite/v1/agents/ws/T"]


async def test_disconnect_all_closes_every_socket(client, ws):
    root = await client.aelite.connect("T", manifest=family())
    await root.disconnect_all()
    assert len(ws.sockets) == 4 and all(s.closed for s in ws.sockets)


async def test_sub_agent_manifests_are_passed_down(client, track):
    root = track(await client.aelite.connect("T", manifest=family()))
    assert root.child.manifest.id == "child"
    assert root.child.grandchild.manifest.id == "grandchild"


# ------------------------------------------------------------ explicit id maps


async def test_explicit_session_id_map_is_used_verbatim(client, ws, track):
    ids = {"root": "r-1", "child": "c-9", "grandchild": "g-3", "sibling": "s-2"}
    root = track(await client.aelite.connect(ids, manifest=family()))
    assert root.thread_id == "r-1"
    assert root.child.thread_id == "c-9"
    assert root.sibling.thread_id == "s-2"


async def test_missing_agent_in_id_map_is_reported(client, track):
    with pytest.raises(ValueError, match="No session_id found for agent 'child'"):
        track(await client.aelite.connect({"root": "r"}, manifest=family()))


async def test_thread_create_response_supplies_its_session_ids(client, ws, track):
    created = thread_create_response(session_ids={"root": "R", "child": "C"})
    m = manifest("root", sub_agents=[manifest("child")])
    root = track(await client.aelite.connect(created, manifest=m))
    assert (root.thread_id, root.child.thread_id) == ("R", "C")


async def test_plain_thread_info_derives_ids_from_thread_id(client, track):
    info = thread_info()
    m = manifest("root", sub_agents=[manifest("child")])
    root = track(await client.aelite.connect(info, manifest=m))
    assert root.thread_id == str(info.id)
    assert root.child.thread_id == f"{info.id}_child"


async def test_unsupported_session_id_type(client):
    with pytest.raises(TypeError, match="session_id must be"):
        await client.aelite.connect(12345, manifest=manifest())  # type: ignore[arg-type]


def test_collect_thread_ids(client):
    ids = client.aelite._collect_thread_ids(family(), "T")
    assert ids == {
        "root": "T",
        "child": "T_child",
        "grandchild": "T_child_grandchild",
        "sibling": "T_sibling",
    }


# ------------------------------------------------------------ get_session_from_*


async def test_get_session_from_manifest_creates_agent_then_thread_then_connects(client, server, ws, track):
    agent = agent_info()
    thread = thread_create_response()
    server.on("POST", AGENTS, reply(dump(agent), status=201))
    server.on("POST", THREADS, reply(dump(thread), status=201))
    m = manifest()

    session = track(await client.aelite.get_session_from_manifest(m, title="Chat"))

    assert [r.path for r in server.requests] == [AGENTS, THREADS]
    thread_body = server.requests[1].json
    assert thread_body["agent_id"] == str(agent.id) and "manifest" not in thread_body
    assert thread_body["title"] == "Chat"
    assert session.thread_id == str(thread.id)
    assert session.manifest is m
    assert ws_paths(ws) == [f"/aelite/v1/agents/ws/{thread.id}"]


async def test_get_session_from_agent_id_loads_manifest_from_the_new_thread(client, server, ws, track):
    agent_id = uuid.uuid4()
    thread = thread_create_response()
    server.on("POST", THREADS, reply(dump(thread), status=201))
    server.on("GET", f"{THREADS}{thread.id}", reply(dump(thread_with_manifest(manifest("loaded"), id=thread.id))))

    session = track(await client.aelite.get_session_from_agent(agent_id))

    assert session.manifest.id == "loaded"
    assert server.requests[0].json["agent_id"] == str(agent_id)


async def test_get_session_from_agent_with_manifest_skips_the_fetch(client, server, track):
    stored = agent_with_manifest(manifest("embedded"))
    thread = thread_create_response()
    server.on("POST", THREADS, reply(dump(thread), status=201))

    session = track(await client.aelite.get_session_from_agent(stored))

    assert session.manifest.id == "embedded"
    assert [r.method for r in server.requests] == ["POST"]


async def test_get_session_from_agent_rejects_bad_types(client):
    with pytest.raises(TypeError, match="UUID or AgentInfo"):
        await client.aelite.get_session_from_agent("nope")  # type: ignore[arg-type]


async def test_get_session_from_thread_accepts_info_and_uuid(client, server, ws, track):
    info = thread_info()
    by_info = track(await client.aelite.get_session_from_thread(info, manifest=manifest()))
    by_uuid = track(await client.aelite.get_session_from_thread(info.id, manifest=manifest()))
    assert by_info.thread_id == by_uuid.thread_id == str(info.id)


async def test_get_session_from_thread_rejects_bad_types(client):
    with pytest.raises(TypeError, match="UUID or ThreadInfo"):
        await client.aelite.get_session_from_thread("nope")  # type: ignore[arg-type]


# --------------------------------------------------------------------- failures


async def test_rejected_handshake_surfaces_as_client_error_with_status(client, server, ws):
    server.on("POST", "/identify/v1/refresh", reply({
        "access_token": "x.y.z", "refresh_token": "r", "token_type": "bearer"}))
    ws.plan(ws_rejection(403), ws_rejection(403))
    with pytest.raises(SletClientError) as exc:
        await client.aelite.connect("T", manifest=manifest())
    assert exc.value.status == 403
    assert exc.value.error == "websocket_error"


async def test_unreachable_server_during_connect_propagates(client, ws):
    ws.plan(OSError("network unreachable"))
    with pytest.raises(OSError):
        await client.aelite.connect("T", manifest=manifest())
