from typing import Literal

from pydantic import BaseModel, Field

from slet_sdk.aelite.manifest import AgentManifest, Components, ToolParam
from slet_sdk.aelite.manifest_patch import PatchOp

AgentUpdateMode = Literal["skip", "if_allowed", "required"]
AgentUpdateStatus = Literal["skipped", "updated", "forbidden", "no_source_agent", "conflict"]


# --- Partial updates ---


class AgentManifestPatchRequest(BaseModel):
    ops: list[PatchOp] = Field(min_length=1, max_length=500)
    base_version: str | None = None


class ThreadManifestPatchRequest(AgentManifestPatchRequest):
    agent: AgentUpdateMode = "skip"


class ThreadManifestPatchResponse(BaseModel):
    manifest_version: str
    manifest: AgentManifest
    agent_status: AgentUpdateStatus = "skipped"
    agent_version: str | None = None


# --- Minimal manifest: enough to connect, nothing secret ---


class ConnectionTool(BaseModel):
    name: str
    type: Literal["client"] = "client"
    params: dict[str, ToolParam] = Field(default_factory=dict)


class ConnectionMCPServer(BaseModel):
    """A stdio MCP server the client has to launch (``register_mcp_server``)."""

    id: str


class ConnectionManifest(BaseModel):
    id: str
    tools: list[ConnectionTool] = Field(default_factory=list)
    mcp_servers: list[ConnectionMCPServer] = Field(default_factory=list)
    sub_agents: list["ConnectionManifest"] = Field(default_factory=list)
    #: Lets a session serve calls of tools registered on a donor agent.
    inherit_tools_from: list[str] = Field(default_factory=list)
    allow_client_override: bool = False
    requires_client_models: bool = False
    #: Voice settings (TTS, STT): a guest's device needs them too, no secrets.
    components: Components | None = None

    @classmethod
    def from_manifest(cls, manifest: AgentManifest) -> "ConnectionManifest":
        override = manifest.model_rotation.allow_client_override
        return cls(
            id=manifest.id,
            tools=[
                ConnectionTool(
                    name=t.name,
                    # Only what conformance checks need: no descriptions or defaults.
                    params={
                        name: ToolParam(type=p.type, required=p.required)
                        for name, p in t.params.items()
                    },
                )
                for t in manifest.tools
                if t.type == "client"
            ],
            mcp_servers=[
                ConnectionMCPServer(id=s.id)
                for s in manifest.mcp_servers
                if s.transport.type == "stdio"
            ],
            sub_agents=[cls.from_manifest(s) for s in manifest.sub_agents],
            inherit_tools_from=list(manifest.inherit_tools_from),
            allow_client_override=override,
            requires_client_models=override and not manifest.models,
            components=manifest.components,
        )


class ThreadConnectionInfo(BaseModel):
    #: With ``?agent=``: what to append to the thread id to reach that agent.
    session_suffix: str | None = None
    manifest_version: str
    manifest: ConnectionManifest