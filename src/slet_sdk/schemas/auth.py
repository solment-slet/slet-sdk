import re

from pydantic import BaseModel, EmailStr, ConfigDict, field_validator
from slet_sdk.schemas import SuccessResponse


class UserRefresh(BaseModel):
    refresh_token: str


class UserRefreshResponse(SuccessResponse):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class UserLogin(BaseModel):
    email: EmailStr
    password: str

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: str):
        return v.lower().strip()


class UserRegister(BaseModel):
    name: str
    email: EmailStr
    password: str

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: str):
        return v.lower().strip()

    @field_validator("password")
    def password_strength(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError("Password must contain at least 8 characters")
        if len(v) > 200:
            raise ValueError("Password cannot contain more than 200 characters")
        if not re.search(r"[A-Z]", v):
            raise ValueError("Password must contain at least one uppercase letter")
        if not re.search(r"[a-z]", v):
            raise ValueError("Password must contain at least one lowercase letter")
        if not re.search(r"[0-9]", v):
            raise ValueError("Password must contain at least one digit")
        return v


def _check_name(value: str) -> str:
    value = " ".join(value.split())
    if not 1 <= len(value) <= 100 or any(c in value for c in "<>"):
        raise ValueError("Name must be 1-100 characters without '<' or '>'")
    return value


class AccountUpdate(BaseModel):
    name: str

    @field_validator("name")
    @classmethod
    def check_name(cls, v: str) -> str:
        return _check_name(v)


class PasswordChange(BaseModel):
    current_password: str
    new_password: str

    @field_validator("new_password")
    def password_strength(cls, v: str) -> str:
        return UserRegister.password_strength(v)


class EmailChange(BaseModel):
    new_email: EmailStr
    password: str

    @field_validator("new_email")
    @classmethod
    def normalize_email(cls, v: str):
        return v.lower().strip()


class StepUpRequest(BaseModel):
    password: str


class StepUpResponse(BaseModel):
    step_up_token: str
    expires_in: int


class UserInfo(BaseModel):
    """
    Информация о пользователе
    """

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str


class UserAuthResponse(UserRefreshResponse):
    """
    Ответ на авторизацию (вход/регистрация)
    """

    user: UserInfo


class UserLoginResponse(UserAuthResponse):
    """
    Ответ на авторизацию (вход)
    """


class UserRegisterResponse(UserAuthResponse):
    """
    Ответ на регистрацию (регистрация)
    """

    status: int = 201
