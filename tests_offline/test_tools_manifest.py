"""Client-tool declarations (@tool / ToolBelt) and AgentManifest validation."""
from __future__ import annotations

from typing import Annotated

import pytest
from pydantic import ValidationError

from _fakes import manifest, model_cfg
from slet_sdk.aelite.manifest import (
    AgentManifest,
    BroadcastConfig,
    BroadcastMode,
    ConcurrencyConfig,
    ModelConfig,
    ModelRotationPolicy,
    SequentialExecutionConfig,
    ToolConfig,
)
from slet_sdk.aelite.tools import ToolBelt, tool


# ------------------------------------------------------------------------ @tool


def test_bare_decorator_attaches_metadata_and_keeps_function_callable():
    @tool
    def add(a: int, b: int = 2) -> int:
        """Adds numbers."""
        return a + b

    assert add(1) == 3
    assert add._tool_name == "add"
    assert add._tool_description == "Adds numbers."
    assert add._is_client_tool is True
    assert add._tool_params["a"] == {"type": "int", "description": None, "required": True, "default": None}
    assert add._tool_params["b"]["required"] is False and add._tool_params["b"]["default"] == 2


def test_decorator_with_options():
    cfg = BroadcastConfig(mode=BroadcastMode.first)

    @tool(name="custom", description="  Custom tool.  ", timeout=5, broadcast=cfg)
    def f(x: str):
        return x

    assert f._tool_name == "custom"
    assert f._tool_description == "Custom tool."
    assert f._tool_extra == {"timeout": 5, "broadcast": cfg}


def test_annotated_descriptions_and_supported_types():
    @tool
    def f(
        s: Annotated[str, "a string"],
        i: int,
        x: float,
        flag: bool = False,
    ):
        """Doc."""

    p = f._tool_params
    assert p["s"]["description"] == "a string"
    assert [p[k]["type"] for k in ("s", "i", "x", "flag")] == ["str", "int", "float", "bool"]


def test_unannotated_parameter_defaults_to_str():
    @tool
    def f(thing):
        """Doc."""

    assert f._tool_params["thing"]["type"] == "str"


def test_description_is_mandatory():
    with pytest.raises(ValueError, match="no description"):

        @tool
        def nodoc(x: int):
            pass


def test_unsupported_parameter_type_is_rejected():
    with pytest.raises(TypeError, match="unsupported type"):

        @tool
        def bad(items: list[str]):
            """Doc."""


# --------------------------------------------------------------------- ToolBelt


def test_belt_collects_tools_in_order():
    belt = ToolBelt("kitchen")

    @belt.tool
    def one():
        """One."""

    @belt.tool(name="two", description="Second.")
    def second():
        pass

    assert len(belt) == 2
    assert [f._tool_name for f in belt] == ["one", "two"]
    assert "kitchen" in repr(belt) and "two" in repr(belt)


def test_duplicate_name_on_same_belt_is_rejected_but_ok_across_belts():
    a, b = ToolBelt("a"), ToolBelt("b")

    @a.tool
    def ping():
        """Ping."""

    with pytest.raises(ValueError, match="already registered"):

        @a.tool(name="ping")
        def other():
            """Other."""

    @b.tool
    def ping():  # noqa: F811
        """Ping."""

    assert len(a) == len(b) == 1


# ---------------------------------------------------------------- manifest tools


def test_manifest_flattens_functions_and_belts_into_client_tool_configs():
    belt = ToolBelt()

    @belt.tool(timeout=7)
    def from_belt(q: str):
        """From belt."""

    @tool
    def standalone(n: int = 1):
        """Standalone."""

    m = manifest(tools=[belt, standalone, ToolConfig(name="web", type="server")])

    by_name = {t.name: t for t in m.tools}
    assert set(by_name) == {"from_belt", "standalone", "web"}
    assert by_name["from_belt"].type == "client" and by_name["from_belt"].timeout == 7
    assert by_name["from_belt"].params["q"].required is True
    assert by_name["standalone"].params["n"].default == 1
    assert by_name["web"].type == "server"


def test_client_tool_defaults_to_the_origin_device():
    @tool
    def f():
        """Doc."""

    cfg = manifest(tools=[f]).tools[0]
    assert cfg.broadcast is None
    assert cfg.effective_routing().default == "origin"


def test_duplicate_tool_names_after_flattening_are_rejected():
    belt = ToolBelt()

    @belt.tool
    def same():
        """Doc."""

    @tool(name="same")
    def other():
        """Doc."""

    with pytest.raises(ValidationError, match="Duplicate tool name"):
        manifest(tools=[belt, other])


def test_client_tool_timeout_must_be_below_processing_timeout_in_sequential_mode():
    @tool(timeout=100)
    def slow():
        """Doc."""

    seq = ConcurrencyConfig(mode="sequential", sequential=SequentialExecutionConfig(processing_timeout=100))
    with pytest.raises(ValidationError, match="strictly"):
        manifest(tools=[slow], concurrency=seq)

    ok = ConcurrencyConfig(mode="sequential", sequential=SequentialExecutionConfig(processing_timeout=101))
    assert manifest(tools=[slow], concurrency=ok).tools[0].timeout == 100

    # parallel mode has no processing_timeout constraint
    assert manifest(tools=[slow], concurrency=ConcurrencyConfig(mode="parallel")).tools


def test_server_tool_timeout_is_not_checked_against_processing_timeout():
    seq = ConcurrencyConfig(mode="sequential", sequential=SequentialExecutionConfig(processing_timeout=10))
    m = manifest(tools=[ToolConfig(name="srv", type="server", timeout=500)], concurrency=seq)
    assert m.tools[0].timeout == 500


def test_tool_config_timeout_must_be_positive():
    with pytest.raises(ValidationError):
        ToolConfig(name="x", type="client", timeout=0)


# ----------------------------------------------------------- manifest generalities


def test_manifest_json_round_trip_preserves_tools_and_subagents():
    @tool
    def ping(x: int):
        """Ping."""

    m = manifest(tools=[ping], sub_agents=[manifest("child")])
    again = AgentManifest.model_validate(m.model_dump(mode="json"))
    assert again.id == "root"
    assert [t.name for t in again.tools] == ["ping"]
    assert again.sub_agents[0].id == "child"


def test_empty_models_are_allowed_when_client_override_is_on_by_default():
    m = AgentManifest(id="x", models=[])
    assert m.model_rotation.allow_client_override is True


def test_empty_models_without_client_override_are_rejected():
    with pytest.raises(ValidationError, match="no way to obtain a models chain"):
        AgentManifest(
            id="x",
            models=[],
            model_rotation=ModelRotationPolicy(allow_client_override=False),
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"temperature": 2.5},
        {"temperature": -0.1},
        {"top_p": 1.5},
        {"api_key": ""},
        {"model": ""},
        {"base_url": "short"},
    ],
)
def test_model_config_bounds(overrides):
    with pytest.raises(ValidationError):
        model_cfg(**overrides)


def test_model_config_dump_contains_api_key_for_set_models():
    """``set_models`` ships the key over the wire, so the dump must keep it."""
    assert model_cfg(api_key="sk-secret").model_dump(mode="json")["api_key"] == "sk-secret"


def test_manifest_requires_id():
    with pytest.raises(ValidationError):
        AgentManifest(models=[model_cfg()])