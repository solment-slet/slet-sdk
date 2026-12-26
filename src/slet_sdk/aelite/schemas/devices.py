from pydantic import BaseModel, Field


class TrustThisDevice(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    tags: list[str] = Field(default_factory=list, max_length=16)
    step_up_token: str


class TrustRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)


class ApproveRequest(BaseModel):
    code: str = Field(min_length=6, max_length=6)
    tags: list[str] = Field(default_factory=list, max_length=16)
    can_manage: bool = False


class DeviceUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=64)
    tags: list[str] | None = Field(default=None, max_length=16)
    can_manage: bool | None = None


class TrustRequestInfo(BaseModel):
    """A new device waiting for approval: show ``code`` to the user."""

    code: str
    expires_in: int


class TrustedDeviceInfo(BaseModel):
    id: str
    name: str
    tags: list[str]
    can_manage: bool
    current: bool = False
