"""Aelite REST resources: agents and threads (routes, bodies, return types)."""
from __future__ import annotations

import uuid
from uuid import UUID

import pytest

from _fakes import (
    Reply,
    agent_info,
    agent_with_manifest,
    dump,
    error_reply,
    manifest,
    reply,
    thread_create_response,
    thread_info,
    thread_with_manifest,
)
from slet_sdk.aelite.manifest import AgentManifest
from slet_sdk.aelite.schemas.agents import AgentInfo, AgentInfoWithManifest
from slet_sdk.aelite.schemas.threads import (
    MessageSchema,
    ThreadCreate,
    ThreadInfo,
    ThreadPermissions,
    ThreadUpdate,
    ThreadWithHistory,
    ThreadWithManifest,
)
from slet_sdk.exceptions import SletClientError

AGENTS = "/aelite/v1/agents/"
THREADS = "/aelite/v1/threads/"


# ================================================================== agents


async def test_create_agent_posts_manifest_and_returns_agent_info(client, server):
    info = agent_info()
    server.on("POST", AGENTS, reply(dump(info), status=201))
    m = manifest(system_prompt="hello")

    result = await client.aelite.agents.create_agent(m)

    assert isinstance(result, AgentInfo) and result.id == info.id
    sent = server.requests[0]
    assert sent.auth == f"Bearer {client.access_token}"
    # the wire format must be a valid manifest again, API key included
    rebuilt = AgentManifest.model_validate(sent.json)
    assert rebuilt.system_prompt == "hello"
    assert rebuilt.models[0].api_key == "sk-test"


async def test_update_agent_puts_to_agent_url(client, server):
    aid = uuid.uuid4()
    server.on("PUT", f"{AGENTS}{aid}", reply(dump(agent_info(id=aid, version="2"))))
    result = await client.aelite.agents.update_agent(aid, manifest())
    assert (result.id, result.version) == (aid, "2")


async def test_delete_agent_returns_none(client, server):
    aid = uuid.uuid4()
    server.on("DELETE", f"{AGENTS}{aid}", Reply(status=204))
    assert await client.aelite.agents.delete_agent(aid) is None


async def test_list_agents_unwraps_the_envelope(client, server):
    items = [agent_info(), agent_info()]
    server.on("GET", AGENTS, reply({"agents": [dump(i) for i in items]}))
    result = await client.aelite.agents.list_agents()
    assert [a.id for a in result] == [i.id for i in items]


async def test_list_agents_empty(client, server):
    server.on("GET", AGENTS, reply({"agents": []}))
    assert await client.aelite.agents.list_agents() == []


async def test_get_agent_returns_manifest(client, server):
    m = manifest(system_prompt="stored")
    stored = agent_with_manifest(m)
    server.on("GET", f"{AGENTS}{stored.id}", reply(dump(stored)))
    result = await client.aelite.agents.get_agent(stored.id)
    assert isinstance(result, AgentInfoWithManifest)
    assert result.manifest.system_prompt == "stored"


async def test_get_agent_not_found(client, server):
    aid = uuid.uuid4()
    server.on("GET", f"{AGENTS}{aid}", error_reply(404, "resource_not_found", "no such agent"))
    with pytest.raises(SletClientError) as exc:
        await client.aelite.agents.get_agent(aid)
    assert exc.value.status == 404 and exc.value.message == "no such agent"


async def test_create_agent_rejects_malformed_server_answer(client, server):
    server.on("POST", AGENTS, reply({"id": "not-a-uuid"}, status=201))
    with pytest.raises(SletClientError) as exc:
        await client.aelite.agents.create_agent(manifest())
    assert exc.value.message == "Response does not match schema"


# ================================================================= threads


async def test_create_thread_from_manifest(client, server):
    resp = thread_create_response()
    server.on("POST", THREADS, reply(dump(resp), status=201))
    m = manifest()

    result = await client.aelite.threads.create_thread(manifest=m, title="T")

    assert result.session_ids == {"root": str(resp.id)}
    body = server.requests[0].json
    assert body["title"] == "T"
    assert "agent_id" not in body and "permissions" not in body
    assert AgentManifest.model_validate(body["manifest"]).id == "root"


@pytest.mark.parametrize("as_info", [False, True], ids=["uuid", "AgentInfo"])
async def test_create_thread_from_agent(client, server, as_info):
    agent = agent_info()
    server.on("POST", THREADS, reply(dump(thread_create_response()), status=201))
    await client.aelite.threads.create_thread(agent=agent if as_info else agent.id)
    body = server.requests[0].json
    assert body["agent_id"] == str(agent.id)
    assert "manifest" not in body


async def test_create_thread_sends_permissions(client, server):
    server.on("POST", THREADS, reply(dump(thread_create_response()), status=201))
    perms = ThreadPermissions(connect="public")
    await client.aelite.threads.create_thread(agent=uuid.uuid4(), permissions=perms)
    assert server.requests[0].json["permissions"]["connect"] == "public"


async def test_create_thread_with_payload_object(client, server):
    server.on("POST", THREADS, reply(dump(thread_create_response()), status=201))
    agent_id = uuid.uuid4()
    await client.aelite.threads.create_thread(payload=ThreadCreate(agent_id=agent_id, title="P"))
    # payload goes through ``body=`` so ``None`` fields are dropped
    assert server.requests[0].json == {"title": "P", "agent_id": str(agent_id)}


async def test_create_thread_requires_a_source(client):
    with pytest.raises(ValueError, match="Either agent_id or manifest"):
        await client.aelite.threads.create_thread(title="only a title")


async def test_create_thread_rejects_wrong_agent_type(client):
    with pytest.raises(ValueError, match="agent_id"):
        await client.aelite.threads.create_thread(agent="not-a-uuid")  # type: ignore[arg-type]


def test_thread_create_payload_validation():
    with pytest.raises(ValueError, match="Either agent_id or manifest"):
        ThreadCreate()
    with pytest.raises(ValueError, match="not both"):
        ThreadCreate(agent_id=uuid.uuid4(), manifest=manifest())
    with pytest.raises(ValueError):
        ThreadCreate(manifest=manifest(), title="x" * 129)


def test_thread_update_payload_validation():
    with pytest.raises(ValueError, match="At least one"):
        ThreadUpdate()
    with pytest.raises(ValueError, match="not both"):
        ThreadUpdate(agent_id=uuid.uuid4(), manifest=manifest())
    assert ThreadUpdate(manifest=manifest()).manifest is not None


async def test_update_thread_title(client, server):
    tid = uuid.uuid4()
    server.on("PUT", f"{THREADS}{tid}", reply(dump(thread_info(id=tid, title="New"))))
    result = await client.aelite.threads.update_thread(tid, title="New")
    assert isinstance(result, ThreadInfo) and result.title == "New"
    assert server.requests[0].json["title"] == "New"


async def test_update_thread_rebind_to_other_agent(client, server):
    tid, aid = uuid.uuid4(), uuid.uuid4()
    server.on("PUT", f"{THREADS}{tid}", reply(dump(thread_info(id=tid))))
    await client.aelite.threads.update_thread(tid, agent_id=aid)
    assert server.requests[0].json["agent_id"] == str(aid)


async def test_update_thread_permissions(client, server):
    tid = uuid.uuid4()
    server.on("PUT", f"{THREADS}{tid}", reply(dump(thread_info(id=tid))))
    await client.aelite.threads.update_thread(tid, permissions=ThreadPermissions(read_history="public"))
    assert server.requests[0].json["permissions"]["read_history"] == "public"


async def test_update_thread_with_payload_object_can_carry_a_manifest(client, server):
    tid = uuid.uuid4()
    server.on("PUT", f"{THREADS}{tid}", reply(dump(thread_info(id=tid))))
    await client.aelite.threads.update_thread(tid, payload=ThreadUpdate(manifest=manifest("changed")))
    assert server.requests[0].json["manifest"]["id"] == "changed"


async def test_update_thread_requires_some_change(client):
    with pytest.raises(ValueError):
        await client.aelite.threads.update_thread(uuid.uuid4())


async def test_delete_thread(client, server):
    tid = uuid.uuid4()
    server.on("DELETE", f"{THREADS}{tid}", Reply(status=204))
    assert await client.aelite.threads.delete_thread(tid) is None


async def test_list_threads(client, server):
    items = [thread_info(), thread_info()]
    server.on("GET", THREADS, reply({"threads": [dump(i) for i in items]}))
    result = await client.aelite.threads.list_threads()
    assert [t.id for t in result] == [i.id for i in items]


async def test_get_thread_with_and_without_manifest(client, server):
    with_m, without = uuid.uuid4(), uuid.uuid4()
    server.on("GET", f"{THREADS}{with_m}", reply(dump(thread_with_manifest(manifest(), id=with_m))))
    server.on("GET", f"{THREADS}{without}", reply(dump(thread_with_manifest(None, id=without))))

    a = await client.aelite.threads.get_thread(with_m)
    b = await client.aelite.threads.get_thread(without)

    assert isinstance(a, ThreadWithManifest) and a.manifest.id == "root"
    assert b.manifest is None  # e.g. caller lacks ``read_manifest``


async def test_get_thread_with_history(client, server):
    tid = uuid.uuid4()
    payload = dump(thread_info(id=tid))
    payload["messages"] = [
        {"id": "1", "role": "user", "content": "hi", "created_at": "2026-01-02T03:04:05Z"},
        {
            "id": "2",
            "role": "assistant",
            "content": "",
            "created_at": "2026-01-02T03:04:06Z",
            "tool_calls": [{"id": "c1", "name": "ping", "args": {"x": 1}}],
        },
        {
            "id": "3",
            "role": "tool",
            "content": "pong",
            "created_at": "2026-01-02T03:04:07Z",
            "tool_call_id": "c1",
            "tool_name": "ping",
        },
    ]
    server.on("GET", f"{THREADS}{tid}/history", reply(payload))

    result = await client.aelite.threads.get_thread_with_history(tid)

    assert isinstance(result, ThreadWithHistory)
    assert [m.role for m in result.messages] == ["user", "assistant", "tool"]
    assert isinstance(result.messages[0], MessageSchema) and result.messages[0].tool_calls == []
    assert result.messages[1].tool_calls[0].args == {"x": 1}
    assert (result.messages[2].tool_call_id, result.messages[2].tool_name) == ("c1", "ping")


async def test_thread_ids_may_be_given_as_uuid_objects(client, server):
    tid = UUID("12345678-1234-5678-1234-567812345678")
    server.on("DELETE", f"{THREADS}12345678-1234-5678-1234-567812345678", Reply(status=204))
    await client.aelite.threads.delete_thread(tid)
    assert not server.unmatched
