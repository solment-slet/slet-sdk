"""Error schemas, SletClientError and auth payload validation."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from slet_sdk.exceptions import SletClientError
from slet_sdk.schemas import ErrorCode, ErrorResponse
from slet_sdk.schemas.auth import UserLogin, UserRegister
from slet_sdk.schemas.errors import (
    ApiKeyLimitExceeded,
    CallbackError,
    NetworkError,
    ProtocolError,
    SchemaValidationError,
    TooManyAttempts,
    TooManyRequests,
    Unauthorized,
)


# ------------------------------------------------------------------ ErrorResponse


def test_extra_is_omitted_from_dump_when_none():
    err = ErrorResponse(status=400, error="bad_request", message="x")
    assert "extra" not in err.model_dump()
    with_extra = ErrorResponse(status=400, error="bad_request", message="x", extra={"a": 1})
    assert with_extra.model_dump()["extra"] == {"a": 1}


def test_predefined_errors_have_sensible_defaults():
    assert (Unauthorized().status, Unauthorized().error) == (401, ErrorCode.UNAUTHORIZED)
    net = NetworkError()
    assert (net.status, net.error) == (599, ErrorCode.NETWORK_ERROR)
    assert CallbackError(message="boom").status == 600
    assert ProtocolError(message="boom").error == ErrorCode.PROTOCOL_ERROR


def test_errors_with_typed_extra():
    limit = ApiKeyLimitExceeded(limit=5, current_count=5)
    assert limit.status == 409
    assert limit.extra.limit == 5 and limit.extra.current_count == 5

    invalid = SchemaValidationError(field="email", detail="bad")
    assert invalid.status == 422
    assert invalid.extra.field == "email"

    many = TooManyRequests(retry_after=12)
    assert many.status == 429 and many.extra.retry_after == 12
    assert TooManyAttempts().error == ErrorCode.TOO_MANY_ATTEMPTS
    assert TooManyAttempts().extra.retry_after == 60


def test_typed_extra_cannot_be_overridden_by_caller():
    err = TooManyRequests(retry_after=5, extra={"retry_after": 999})
    assert err.extra.retry_after == 5


# ----------------------------------------------------------------- SletClientError


def test_client_error_copies_fields_and_message():
    err = SletClientError(
        ErrorResponse(status=404, error="resource_not_found", message="gone", trace_id="t-1", extra={"k": "v"})
    )
    assert (err.status, err.error, err.message) == (404, "resource_not_found", "gone")
    assert (err.trace_id, err.extra) == ("t-1", {"k": "v"})
    assert str(err.args[0]) == "gone"


def test_to_dict_full_and_compact():
    err = SletClientError(ErrorResponse(status=500, error=ErrorCode.INTERNAL_SERVER_ERROR, message="oops"))
    full = err.to_dict()
    assert set(full) == {"status", "error", "message", "extra", "trace_id"}
    compact = err.to_dict(stringify_error=True)
    assert compact == {"status": 500, "error": "internal_server_error", "message": "oops"}

    rich = SletClientError(
        ErrorResponse(status=500, error="x", message="m", extra={"a": 1}, trace_id="tid")
    ).to_dict(stringify_error=True)
    assert rich["extra"] == {"a": 1} and rich["trace_id"] == "tid"


def test_client_error_str_contains_class_and_payload():
    text = str(SletClientError(NetworkError(message="down")))
    assert text.startswith("SletClientError") and "down" in text and "599" in text


# ------------------------------------------------------------------- auth payloads


@pytest.mark.parametrize(
    "password, fragment",
    [
        ("Sh0rt", "at least 8"),
        ("alllowercase1", "uppercase"),
        ("ALLUPPERCASE1", "lowercase"),
        ("NoDigitsHere", "digit"),
        ("A1a" + "x" * 200, "more than 200"),
    ],
)
def test_register_rejects_weak_passwords(password, fragment):
    with pytest.raises(ValidationError) as exc:
        UserRegister(name="Ann", email="ann@example.com", password=password)
    assert fragment in str(exc.value)


def test_register_accepts_strong_password_and_normalises_email():
    u = UserRegister(name="Ann", email="  Ann@Example.COM ", password="Secret123")
    assert u.email == "ann@example.com"


def test_login_normalises_email_and_validates_format():
    assert UserLogin(email="Ann@Example.com", password="x").email == "ann@example.com"
    with pytest.raises(ValidationError):
        UserLogin(email="not-an-email", password="x")
