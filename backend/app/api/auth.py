import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.config import settings
from app.core.rate_limit import enforce_auth_rate_limit
from app.core.security import (
    create_access_token,
    generate_refresh_token,
    hash_password,
    hash_token,
    verify_dummy_password,
    verify_password,
)
from app.db.session import get_db
from app.models.refresh_token import RefreshToken
from app.models.user import User
from app.schemas.auth import (
    AuthTokenResponse,
    RefreshRequest,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)

router = APIRouter(prefix="/api/v1/auth", tags=["Auth"])

_REFRESH_COOKIE_NAME = "refresh_token"
_REFRESH_COOKIE_PATH = "/api/v1/auth"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """Normalize SQLite naive UTC datetimes to timezone-aware UTC for safe comparison."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _set_refresh_cookie(response: Response, raw_token: str) -> None:
    response.set_cookie(
        key=_REFRESH_COOKIE_NAME,
        value=raw_token,
        max_age=int(settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS) * 86400,
        httponly=True,
        secure=settings.cookie_secure_flag,
        samesite="lax",
        path=_REFRESH_COOKIE_PATH,
    )


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(
        key=_REFRESH_COOKIE_NAME,
        httponly=True,
        secure=settings.cookie_secure_flag,
        samesite="lax",
        path=_REFRESH_COOKIE_PATH,
    )


def _issue_session_tokens(
    db: Session,
    user: User,
    response: Response,
    family_id: Optional[str] = None,
) -> AuthTokenResponse:
    now = _utcnow()
    raw_refresh = generate_refresh_token()
    refresh_record = RefreshToken(
        user_id=user.id,
        token_hash=hash_token(raw_refresh),
        family_id=family_id or str(uuid.uuid4()),
        expires_at=now + timedelta(days=int(settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS)),
    )
    db.add(refresh_record)
    db.commit()

    access_token, expires_in = create_access_token(user.id, user.email)
    _set_refresh_cookie(response, raw_refresh)
    return AuthTokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=expires_in,
        user=UserResponse.model_validate(user),
    )


def _unauthorized_clearing_cookie(detail: str) -> JSONResponse:
    resp = JSONResponse(
        status_code=status.HTTP_401_UNAUTHORIZED,
        content={"detail": detail},
    )
    _clear_refresh_cookie(resp)
    return resp


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_auth_rate_limit)],
)
def register_user(
    payload: UserRegisterRequest,
    response: Response,
    db: Session = Depends(get_db),
):
    existing = db.query(User).filter(User.email == payload.email).first()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        )

    user = User(
        email=payload.email,
        full_name=payload.full_name,
        password_hash=hash_password(payload.password),
        is_active=True,
    )
    db.add(user)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        )

    return _issue_session_tokens(db, user, response)


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    dependencies=[Depends(enforce_auth_rate_limit)],
)
def login_user(
    payload: UserLoginRequest,
    response: Response,
    db: Session = Depends(get_db),
):
    now = _utcnow()
    user = db.query(User).filter(User.email == payload.email).first()
    if user is None:
        verify_dummy_password(payload.password)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    locked_until = _ensure_utc(user.locked_until)
    if locked_until is not None:
        if locked_until > now:
            raise HTTPException(
                status_code=status.HTTP_423_LOCKED,
                detail="Account temporarily locked due to too many failed attempts",
            )
        # Expired lockout: reset counter before password verification so 1 typo doesn't re-lock
        user.failed_login_attempts = 0
        user.locked_until = None

    if not verify_password(payload.password, user.password_hash):
        user.failed_login_attempts = (user.failed_login_attempts or 0) + 1
        if user.failed_login_attempts >= settings.MAX_FAILED_LOGIN_ATTEMPTS:
            user.locked_until = now + timedelta(minutes=int(settings.ACCOUNT_LOCKOUT_MINUTES))
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    user.failed_login_attempts = 0
    user.locked_until = None
    return _issue_session_tokens(db, user, response)


@router.post(
    "/refresh",
    response_model=AuthTokenResponse,
    dependencies=[Depends(enforce_auth_rate_limit)],
)
def refresh_session(
    request: Request,
    response: Response,
    payload: Optional[RefreshRequest] = Body(default=None),
    db: Session = Depends(get_db),
):
    raw_token = request.cookies.get(_REFRESH_COOKIE_NAME) or (
        payload.refresh_token if payload else None
    )
    if not raw_token:
        return _unauthorized_clearing_cookie("Missing refresh token")

    token_digest = hash_token(raw_token)
    record = db.query(RefreshToken).filter(RefreshToken.token_hash == token_digest).first()
    if record is None:
        return _unauthorized_clearing_cookie("Invalid refresh token")

    now = _utcnow()
    if record.revoked_at is not None:
        # Token reuse detected: revoke the entire token family immediately.
        (
            db.query(RefreshToken)
            .filter(
                RefreshToken.family_id == record.family_id,
                RefreshToken.revoked_at.is_(None),
            )
            .update({"revoked_at": now}, synchronize_session=False)
        )
        db.commit()
        return _unauthorized_clearing_cookie("Refresh token reuse detected; session revoked")

    expires_at = _ensure_utc(record.expires_at)
    if expires_at is None or expires_at <= now:
        record.revoked_at = now
        db.commit()
        return _unauthorized_clearing_cookie("Refresh token expired")

    user = db.query(User).filter(User.id == record.user_id).first()
    if user is None or not user.is_active:
        record.revoked_at = now
        db.commit()
        return _unauthorized_clearing_cookie("Invalid or inactive user account")

    claimed = (
        db.query(RefreshToken)
        .filter(RefreshToken.id == record.id, RefreshToken.revoked_at.is_(None))
        .update({"revoked_at": now}, synchronize_session=False)
    )
    if claimed != 1:
        db.query(RefreshToken).filter(
            RefreshToken.family_id == record.family_id,
            RefreshToken.revoked_at.is_(None),
        ).update({"revoked_at": now}, synchronize_session=False)
        db.commit()
        return _unauthorized_clearing_cookie("Refresh token reuse detected; session revoked")

    return _issue_session_tokens(db, user, response, family_id=record.family_id)


@router.post("/logout")
def logout_user(
    request: Request,
    response: Response,
    payload: Optional[RefreshRequest] = Body(default=None),
    db: Session = Depends(get_db),
):
    raw_token = request.cookies.get(_REFRESH_COOKIE_NAME) or (
        payload.refresh_token if payload else None
    )
    if raw_token:
        record = (
            db.query(RefreshToken)
            .filter(RefreshToken.token_hash == hash_token(raw_token))
            .first()
        )
        if record is not None and record.revoked_at is None:
            record.revoked_at = _utcnow()
            db.commit()

    _clear_refresh_cookie(response)
    return {"message": "Logged out"}


@router.post("/logout-all")
def logout_all_sessions(
    response: Response,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    now = _utcnow()
    revoked_count = (
        db.query(RefreshToken)
        .filter(
            RefreshToken.user_id == current_user.id,
            RefreshToken.revoked_at.is_(None),
        )
        .update({"revoked_at": now}, synchronize_session=False)
    )
    db.commit()
    _clear_refresh_cookie(response)
    return {"message": "All sessions revoked", "revoked_count": revoked_count}


@router.get("/me", response_model=UserResponse)
def get_me(current_user: User = Depends(get_current_user)):
    return current_user
