"""Where the device trust secret is kept on the client."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Protocol


class DeviceStore(Protocol):
    def load(self) -> str | None: ...
    def save(self, secret: str) -> None: ...
    def clear(self) -> None: ...


class MemoryDeviceStore:
    """Forgets the trust when the process exits. The default."""

    def __init__(self) -> None:
        self._secret: str | None = None

    def load(self) -> str | None:
        return self._secret

    def save(self, secret: str) -> None:
        self._secret = secret

    def clear(self) -> None:
        self._secret = None


class FileDeviceStore:
    """Keeps the secret in a file readable only by the current OS user."""

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path).expanduser()

    def load(self) -> str | None:
        try:
            return json.loads(self.path.read_text()).get("secret")
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def save(self, secret: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"secret": secret}, f)

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)
