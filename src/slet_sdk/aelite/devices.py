"""
Devices: how a client describes itself, how tool calls are routed between
devices and who is allowed to control whose devices.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Tools the server creates for the model. These names cannot be used in a
#: manifest that has device features enabled.
DEVICE_META_TOOLS = (
    "list_devices",
    "describe_device_tool",
    "call_device_tool",
    "call_device_tools",
)
#: Argument added to selectable client tools.
TARGETS_ARG = "devices"


class Device(BaseModel):
    """Identity of the physical device a session runs on.

    ``id`` must be stable between restarts: the server remembers an offline
    device by it. It is scoped to the signed-in user, so two users may use
    the same id.
    """

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.\-]+$")
    name: str = Field(min_length=1, max_length=64)
    kind: str | None = Field(default=None, max_length=32)
    location: str | None = Field(default=None, max_length=64)
    tags: list[str] = Field(default_factory=list, max_length=16)


class DeviceSelector(BaseModel):
    """Matches devices. Given fields are combined with AND."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    name: str | None = Field(default=None, description="Case-insensitive glob, e.g. 'tv*'.")
    kind: str | None = None
    location: str | None = None
    tags: list[str] = Field(default_factory=list, description="All listed tags are required.")

    @model_validator(mode="after")
    def _not_empty(self):
        if not (self.id or self.name or self.kind or self.location or self.tags):
            raise ValueError("Empty DeviceSelector. Use devices='*' to match every device.")
        return self


class AccessRule(BaseModel):
    """Lets ``grant_to`` control devices of ``devices_of``.

    A user can always use their own devices. Without a matching rule nobody
    (the thread owner included) can see or control another user's device.
    Rules are additive.

    Both fields take user ids, ``"owner"`` (the thread owner) or ``"*"``
    (every user of the thread).
    """

    model_config = ConfigDict(extra="forbid")

    grant_to: list[int] | Literal["owner", "*"] = Field(description="Who gets the access.")
    devices_of: list[int] | Literal["owner", "*"] = Field(
        default="owner", description="Whose devices the rule opens."
    )
    devices: list[DeviceSelector] | Literal["*"] = Field(description="Which of them.")
    tools: list[str] | Literal["*"] = Field(description="What can be done with them.")


class RoutingConfig(BaseModel):
    """Which devices a client tool call goes to."""

    model_config = ConfigDict(extra="forbid")

    default: Literal["origin", "all"] = Field(
        default="origin",
        description="'origin' - only the device the request came from.",
    )
    selectable: bool = Field(
        default=True, description="Add the `devices` argument so the model can choose."
    )
    allow_all: bool = Field(default=True, description="Allow devices=['all'].")


class DeviceToolsConfig(BaseModel):
    """Client-only tools: declared by a device itself, not by the manifest."""

    model_config = ConfigDict(extra="forbid")

    trust_management: bool = Field(
        default=False,
        description=(
            "Let the agent list, approve and revoke the user's trusted devices "
            "by chat. Offered only on a trusted device. Independent of 'enabled'."
        ),
    )
    enabled: bool = False
    call_mode: Literal["single", "batch"] = Field(
        default="single",
        description=(
            "'single' - call_device_tool, one tool per call (better for small "
            "models). 'batch' - call_device_tools, several calls at once."
        ),
    )
    schemas: Literal["inline", "on_demand"] = "inline"
    max_tools_per_device: int = Field(default=30, ge=1, le=100)
    max_description_chars: int = Field(default=300, ge=20, le=2000)
    default_timeout: float = Field(default=15, gt=0)
    max_timeout: float = Field(default=60, gt=0)
    max_result_chars: int = Field(default=4000, ge=100)
    max_results: int = Field(default=20, ge=1, le=100)
    max_batch_calls: int = Field(default=10, ge=1, le=50)
    max_parallel_per_device: int = Field(default=2, ge=1)
    offline_ttl: int = Field(default=86400, ge=0, description="Seconds an offline device is listed.")


class DevicePromptConfig(BaseModel):
    """Contents of the {devices} and {popular_device_tools} placeholders."""

    model_config = ConfigDict(extra="forbid")

    detail: Literal["devices", "tools", "schemas"] = "tools"
    sort: Literal["popular", "recent", "name"] = "popular"
    max_devices: int = Field(default=10, ge=1)
    max_chars: int = Field(default=4000, ge=100)
    popular_limit: int = Field(default=5, ge=1, le=50)
    popular_window_days: int = Field(default=7, ge=1, le=90)