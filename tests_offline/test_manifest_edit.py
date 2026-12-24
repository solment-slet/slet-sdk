"""Partial manifest updates: diff/apply, edit_manifest() and the minimal manifest."""
from __future__ import annotations

import uuid

import pytest

from _fakes import dump, error_reply, manifest, reply, thread_with_manifest
from slet_sdk.aelite.exceptions import ManifestNotAvailableError
from slet_sdk.aelite.manifest import AgentManifest, TriggerConfig
from slet_sdk.aelite.manifest_patch import PatchError, PatchOp, diff, patch_manifest
from slet_sdk.aelite.schemas.manifest import ConnectionManifest
from slet_sdk.aelite.tools import tool

THREADS = "/aelite/v1/threads/"


@tool
def search(query: str) -> str:
    """Search."""
    return query


@tool
def extra(x: int) -> str:
    """Extra."""
    return str(x)


def base() -> AgentManifest:
    return manifest(
        "root",
        tools=[search],
        sub_agents=[manifest("child", tools=[search])],
        triggers=[TriggerConfig(name="daily", type="client_event", condition="c", action_prompt="go")],
    )


def server_patches(server, tid, stored: dict):
    """PATCH route that applies the operations the way the server does."""
    def _patch(request):
        ops = [PatchOp.model_validate(o) for o in request.json["ops"]]
        stored.update(patch_manifest(dict(stored), ops))
        return reply({"manifest": stored, "manifest_version": "2", "agent_status": "skipped"})

    server.on("PATCH", f"{THREADS}{tid}/manifest", _patch)


def serve_thread(server, tid, m):
    server.on("GET", f"{THREADS}{tid}", reply(dump(thread_with_manifest(m, id=tid, manifest_version="1"))))


# ------------------------------------------------------------------ diff / apply


def test_diff_roundtrip_addresses_items_by_key():
    before = dump(base())
    after = dump(base())
    after["system_prompt"] = "new"
    after["tools"][0]["timeout"] = 7
    after["triggers"] = []
    ops = diff(before, after)
    assert {(o.op, ".".join(o.path)) for o in ops} == {
        ("set", "system_prompt"), ("set", "tools.search.timeout"), ("remove", "triggers.daily"),
    }
    assert patch_manifest(before, ops) == after


def test_same_ops_keep_the_differences_of_another_manifest():
    agent = dump(manifest("root", tools=[search, extra]))
    ops = [PatchOp(op="set", path=["tools", "search", "timeout"], value=9)]
    result = patch_manifest(agent, ops)
    assert [t["name"] for t in result["tools"]] == ["search", "extra"]


@pytest.mark.parametrize("op", [
    PatchOp(op="set", path=["id"], value="x"),
    PatchOp(op="set", path=["permissions", "view_manifest"], value="public"),
    PatchOp(op="set", path=["tools", "search", "name"], value="x"),
    PatchOp(op="set", path=["sistem_prompt"], value="typo"),
    PatchOp(op="remove", path=["tools", "missing"]),
])
def test_bad_operations_are_rejected(op):
    with pytest.raises(PatchError):
        patch_manifest(dump(base()), [op])


def test_validation_errors_do_not_echo_values():
    op = PatchOp(op="set", path=["models"], value=[{"api_key": "sk-SECRET"}])
    with pytest.raises(PatchError) as e:
        patch_manifest(dump(base()), [op])
    assert "sk-SECRET" not in str(e.value)


def test_minimal_manifest_has_no_secrets():
    dumped = ConnectionManifest.from_manifest(base()).model_dump_json()
    for secret in ("api_key", "base_url", "system_prompt", "Search."):
        assert secret not in dumped


# ------------------------------------------------------------------ edit_manifest


async def test_edit_sends_only_changes_and_updates_the_session_tree(client, server, track):
    tid = uuid.uuid4()
    m = base()
    serve_thread(server, tid, m)
    server_patches(server, tid, dump(m))
    session = track(await client.aelite.connect(tid))
    old_child = session.sub["child"]

    async with session.edit_manifest(agent="if_allowed") as edit:
        edit.manifest.system_prompt = "brief"
        edit.manifest.tools.append(extra)
        edit.manifest.sub_agents = [manifest("new")]

    body = server.calls("PATCH")[0].json
    assert body["base_version"] == "1" and body["agent"] == "if_allowed"
    assert len(body["ops"]) == 4  # prompt, +tool, -child, +new
    assert session.manifest.system_prompt == "brief"
    assert list(session.sub) == ["new"] and not old_child._is_connected
    assert session.sub["new"].thread_id == f"{tid}_new"
    assert "extra" in session._registered_tools
    assert edit.result.manifest_version == "2"


async def test_sub_agent_edit_is_sent_to_the_root_thread(client, server, track):
    tid = uuid.uuid4()
    m = base()
    serve_thread(server, tid, m)
    server_patches(server, tid, dump(m))
    session = track(await client.aelite.connect(tid))

    async with session.sub["child"].edit_manifest() as edit:
        edit.manifest.tools.clear()

    assert server.calls("PATCH")[0].json["ops"] == [
        {"op": "remove", "path": ["sub_agents", "child", "tools", "search"], "value": None}
    ]
    assert session.sub["child"].manifest.tools == []


async def test_nothing_is_sent_without_changes_or_after_an_error(client, server):
    tid = uuid.uuid4()
    serve_thread(server, tid, base())

    async with client.aelite.threads.edit_manifest(tid) as edit:
        pass
    assert edit.result.manifest_version == "1"

    with pytest.raises(RuntimeError):
        async with client.aelite.threads.edit_manifest(tid) as edit:
            edit.manifest.system_prompt = "x"
            raise RuntimeError
    assert not server.calls("PATCH")


async def test_edit_requires_a_readable_manifest(client, server):
    tid = uuid.uuid4()
    serve_thread(server, tid, None)
    with pytest.raises(ManifestNotAvailableError):
        async with client.aelite.threads.edit_manifest(tid):
            pass


@pytest.mark.parametrize("hidden", ["manifest", "thread"])
async def test_connect_falls_back_to_the_minimal_manifest(client, server, ws, track, hidden):
    tid = uuid.uuid4()
    if hidden == "manifest":
        serve_thread(server, tid, None)
    else:
        server.on("GET", f"{THREADS}{tid}", error_reply(404, "resource_not_found"))
    info = {"manifest_version": "1", "manifest": ConnectionManifest.from_manifest(base()).model_dump(mode="json")}
    server.on("GET", f"{THREADS}{tid}/connection", reply(info))

    session = track(await client.aelite.connect(tid))
    session.register_tools([search])

    assert list(session.sub) == ["child"] and "search" in session._registered_tools