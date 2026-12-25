"""AgentSession: client-tool registration/conformance, tool-call dispatch, local MCP stdio servers."""
from __future__ import annotations

import asyncio
import sys
import textwrap
import threading

import pytest

from _fakes import answer_with, manifest, wait_until
from slet_sdk.aelite.tools import ToolBelt, tool
from slet_sdk.exceptions import SletClientError
from slet_sdk.schemas import ErrorCode


@tool
def search(query: str, limit: int = 5) -> str:
    """Search something."""
    return "declared"


def declared_manifest(*extra):
    return manifest(tools=[search, *extra])


def call(ws, name, args=None, call_id="c1"):
    ws.last.push(
        {"type": "client_tool_call", "payload": {"name": name, "args": args or {}, "tool_call_id": call_id}}
    )


def results(ws):
    return [f["payload"] for f in ws.last.sent_of_type("client_tool_result")]


# ============================================================== registration


async def test_register_functions_and_belts(open_session):
    s = await open_session(manifest(), connect=False)
    belt = ToolBelt("b")

    @belt.tool
    def from_belt():
        """Belt tool."""

    @tool(name="renamed")
    def original_name():
        """Renamed."""

    def undecorated(x):
        return x

    s.register_tools([belt, original_name, undecorated])
    assert set(s._registered_tools) == {"from_belt", "renamed", "undecorated"}


async def test_no_manifest_means_no_conformance_warnings(open_session, logger):
    s = await open_session(None, connect=False)
    s.register_tools([search])
    assert logger.messages("warning") == []


async def test_matching_implementation_is_silent(open_session, logger):
    s = await open_session(declared_manifest(), connect=False)

    @tool(name="search")
    def impl(query: str, limit: int = 5) -> str:
        """Local search."""

    s.register_tools([impl])
    assert logger.messages("warning") == []


async def test_declared_but_unimplemented_tool_is_flagged(open_session, logger):
    s = await open_session(declared_manifest(), connect=False)
    s.register_tools([])
    # register_tools() itself stays silent: more batches may follow
    assert not logger.has("warning", "no local implementation")

    s._warn_missing_tools()
    assert logger.has("warning", "'search'", "no local implementation")


async def test_registered_but_undeclared_tool_is_flagged(open_session, logger):
    s = await open_session(declared_manifest(), connect=False)

    @tool
    def stray():
        """Not in the manifest."""

    s.register_tools([search, stray])
    assert logger.has("warning", "'stray'", "never call it")


async def test_missing_extra_and_mistyped_parameters_are_flagged(open_session, logger):
    s = await open_session(declared_manifest(), connect=False)

    @tool(name="search")
    def impl(query: int, colour: str = "red") -> str:  # no `limit`, extra `colour`, query is int
        """Local search."""

    s.register_tools([impl])
    assert logger.has("warning", "declares parameter(s) ['limit']")
    assert logger.has("warning", "not declared in the manifest", "['colour']")
    assert logger.has("warning", "parameter 'query'", "type 'str'", "expects 'int'")


async def test_required_parameter_with_local_default_is_flagged(open_session, logger):
    s = await open_session(declared_manifest(), connect=False)

    @tool(name="search")
    def impl(query: str = "x", limit: int = 5) -> str:
        """Local search."""

    s.register_tools([impl])
    assert logger.has("warning", "parameter 'query'", "required, but the local implementation has a default")


async def test_undecorated_function_skips_conformance(open_session, logger):
    s = await open_session(declared_manifest(), connect=False)

    def search(anything, goes):  # same name as the declared tool, no metadata
        return 1

    s.register_tools([search])
    assert logger.messages("warning") == []
    assert s._registered_tools["search"] is search


async def test_re_registration_overwrites_with_a_warning(open_session, logger):
    s = await open_session(None, connect=False)

    @tool(name="x")
    def first():
        """First."""
        return 1

    @tool(name="x")
    def second():
        """Second."""
        return 2

    s.register_tools([first])
    s.register_tools([second])
    assert s._registered_tools["x"] is second
    assert logger.has("warning", "re-registered")


# ================================================================= dispatching


async def test_async_tool_is_called_and_result_is_sent_back(open_session, ws):
    s = await open_session(manifest())

    @tool
    async def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    s.register_tools([add])
    call(ws, "add", {"a": 2, "b": 3}, call_id="call-7")
    await wait_until(lambda: results(ws))

    assert ws.last.sent_of_type("client_tool_result")[0] == {
        "type": "client_tool_result",
        "payload": {"tool_call_id": "call-7", "result": "5"},
    }


async def test_sync_tool_runs_off_the_event_loop_thread(open_session, ws):
    s = await open_session(manifest())
    seen: list[str] = []

    @tool
    def blocking() -> str:
        """Blocking tool."""
        seen.append(threading.current_thread().name)
        return "done"

    s.register_tools([blocking])
    call(ws, "blocking")
    await wait_until(lambda: results(ws))

    assert results(ws)[0]["result"] == "done"
    assert seen and seen[0] != threading.current_thread().name


@pytest.mark.parametrize(
    "value, expected",
    [
        ("plain", "plain"),
        (None, "null"),
        ({"a": 1, "b": [1, 2]}, '{"a": 1, "b": [1, 2]}'),
        ({"city": "Москва"}, '{"city": "Москва"}'),  # no \u escapes
        ([1, "x"], '[1, "x"]'),
        (3.5, "3.5"),
    ],
)
async def test_tool_results_are_serialised_to_text(open_session, value, expected):
    s = await open_session(manifest(), connect=False)
    assert s._serialize_tool_result(value) == expected


async def test_unserialisable_results_fall_back_to_str(open_session):
    s = await open_session(manifest(), connect=False)

    class Thing:
        def __str__(self):
            return "<thing>"

    assert s._serialize_tool_result({"t": Thing()}) == '{"t": "<thing>"}'


async def test_unknown_tool_returns_an_error_result(open_session, ws, logger):
    s = await open_session(manifest())
    call(ws, "ghost", call_id="c9")
    await wait_until(lambda: results(ws))
    assert results(ws)[0] == {
        "tool_call_id": "c9",
        "result": "Error: Tool 'ghost' not registered on client.", "status": "not_implemented",
    }
    assert logger.has("warning", "not registered on client")


async def test_failing_tool_reports_error_text_and_notifies_on_error(open_session, ws):
    s = await open_session(manifest())
    errors = []
    s.on_error = errors.append

    @tool
    def explode() -> str:
        """Explodes."""
        raise RuntimeError("kaboom")

    s.register_tools([explode])
    call(ws, "explode")
    await wait_until(lambda: results(ws))

    assert results(ws)[0]["result"] == "Error executing tool 'explode': kaboom"
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)


async def test_wrong_arguments_produce_an_error_result(open_session, ws):
    s = await open_session(manifest())

    @tool
    def needs_x(x: int) -> int:
        """Needs x."""
        return x

    s.register_tools([needs_x])
    call(ws, "needs_x", {"y": 1})
    await wait_until(lambda: results(ws))
    assert results(ws)[0]["result"].startswith("Error executing tool 'needs_x'")


async def test_tool_calls_are_handled_concurrently(open_session, ws):
    s = await open_session(manifest())
    gate = asyncio.Event()

    @tool
    async def slow() -> str:
        """Waits for the gate."""
        await gate.wait()
        return "slow-done"

    @tool
    async def fast() -> str:
        """Immediate."""
        return "fast-done"

    s.register_tools([slow, fast])
    call(ws, "slow", call_id="s")
    call(ws, "fast", call_id="f")
    await wait_until(lambda: len(results(ws)) == 1)
    assert results(ws)[0] == {"tool_call_id": "f", "result": "fast-done"}  # not blocked by the slow one

    gate.set()
    await wait_until(lambda: len(results(ws)) == 2)
    assert results(ws)[1]["tool_call_id"] == "s"


async def test_full_round_trip_tool_call_inside_a_chat(open_session, ws):
    """chat() -> server asks for a tool -> client answers -> server finishes the answer."""
    state: dict = {}

    def server_logic(payload, sock):
        if payload["type"] == "message":
            state["msg"] = payload["msg"]
            sock.push(
                {
                    "type": "client_tool_call",
                    "payload": {"name": "temp", "args": {"city": "Oslo"}, "tool_call_id": "t1"},
                }
            )
        elif payload["type"] == "client_tool_result":
            sock.push({"type": "chunk", "msg": state["msg"], "chunk": f"It is {payload['payload']['result']} degrees"})
            sock.push({"type": "end_of_answer", "msg": state["msg"]})

    s = await open_session(manifest(), responder=server_logic)

    @tool
    def temp(city: str) -> int:
        """Temperature."""
        return -3 if city == "Oslo" else 20

    s.register_tools([temp])
    assert await asyncio.wait_for(s.chat("how cold is Oslo?"), 2) == "It is -3 degrees"


# ===================================================================== MCP

MCP_SERVER = textwrap.dedent(
    """
    import json, sys
    print("starting up, this line is not JSON", flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        if req["method"] == "die":
            sys.exit(0)
        if req["method"] == "fail":
            out = {"jsonrpc": "2.0", "id": req["id"], "error": {"message": "nope"}}
        else:
            out = {"jsonrpc": "2.0", "id": req["id"], "result": {"echo": req["params"], "method": req["method"]}}
        print(json.dumps(out), flush=True)
    """
)


async def register_echo_server(session, server_id="echo"):
    await session.register_mcp_server(server_id, sys.executable, ["-u", "-c", MCP_SERVER])


def mcp_results(ws):
    return [f["payload"] for f in ws.last.sent_of_type("mcp_result")]


async def test_mcp_call_is_forwarded_to_the_local_process(open_session, ws):
    s = await open_session(manifest())
    await register_echo_server(s)

    ws.last.push(
        {
            "type": "mcp_call",
            "payload": {
                "server_id": "echo",
                "method": "tools/list",
                "params": {"x": 1},
                "call_id": "k1",
                "pod_id": "pod-A",
            },
        }
    )
    await wait_until(lambda: mcp_results(ws), timeout=10)

    assert mcp_results(ws) == [
        {"call_id": "k1", "result": {"echo": {"x": 1}, "method": "tools/list"}, "pod_id": "pod-A"}
    ]


async def test_mcp_error_response_is_passed_through(open_session, ws):
    s = await open_session(manifest())
    await register_echo_server(s)
    ws.last.push({"type": "mcp_call", "payload": {"server_id": "echo", "method": "fail", "call_id": "k"}})
    await wait_until(lambda: mcp_results(ws), timeout=10)
    assert mcp_results(ws)[0]["result"] == {"message": "nope"}


async def test_mcp_call_for_unknown_server(open_session, ws, logger):
    s = await open_session(manifest())
    ws.last.push({"type": "mcp_call", "payload": {"server_id": "ghost", "method": "m", "call_id": "k"}})
    await wait_until(lambda: mcp_results(ws))
    assert "not registered on client" in mcp_results(ws)[0]["result"]["error"]["message"]
    assert logger.has("warning", "ghost")


async def test_mcp_call_fails_cleanly_when_the_process_dies(open_session, ws):
    s = await open_session(manifest())
    await register_echo_server(s)
    ws.last.push({"type": "mcp_call", "payload": {"server_id": "echo", "method": "die", "call_id": "k"}})
    await wait_until(lambda: mcp_results(ws), timeout=10)
    assert "stdout closed" in mcp_results(ws)[0]["result"]["error"]["message"]


async def test_duplicate_mcp_registration_is_refused(open_session):
    s = await open_session(manifest(), connect=False)
    await register_echo_server(s)
    with pytest.raises(SletClientError) as exc:
        await register_echo_server(s)
    assert exc.value.error == ErrorCode.CALLBACK_ERROR and "already registered" in exc.value.message


async def test_unregister_stops_the_process(open_session):
    s = await open_session(manifest(), connect=False)
    await register_echo_server(s)
    proc = s._mcp_stdio_servers["echo"].process
    assert proc.returncode is None

    await s.unregister_mcp_server("echo")

    assert proc.returncode is not None and "echo" not in s._mcp_stdio_servers
    await s.unregister_mcp_server("echo")  # second call is a harmless no-op
    await s.unregister_mcp_server("never-registered")


async def test_disconnect_stops_all_mcp_processes(open_session):
    s = await open_session(manifest())
    await register_echo_server(s, "a")
    await register_echo_server(s, "b")
    procs = [e.process for e in s._mcp_stdio_servers.values()]

    await s.disconnect()

    assert all(p.returncode is not None for p in procs) and s._mcp_stdio_servers == {}