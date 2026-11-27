import base64
import binascii
import hashlib
import hmac
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Tuple

import jwt

from app.config import settings

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_MAXMEM = 64 * 1024 * 1024

_JWT_ISSUER = "ai-research-assistant"
_JWT_AUDIENCE = "ai-research-api"


def hash_password(password: str) -> str:
    """Hash a plaintext password using stdlib scrypt with a 16-byte CSPRNG salt."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be a non-empty string.")

    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
        maxmem=_SCRYPT_MAXMEM,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    hash_b64 = base64.b64encode(derived).decode("ascii")
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${hash_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    if not isinstance(password, str) or not password or len(password) > 128:
        return False
    if not isinstance(stored_hash, str) or not stored_hash:
        return False

    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False

    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        if n <= 1 or (n & (n - 1)) != 0 or n > 2**18:
            return False
        if r < 1 or r > 32 or p < 1 or p > 8:
            return False

        salt = base64.b64decode(parts[4].encode("ascii"), validate=True)
        expected = base64.b64decode(parts[5].encode("ascii"), validate=True)
        if not salt or not expected:
            return False

        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
            maxmem=_SCRYPT_MAXMEM,
        )
    except (ValueError, TypeError, binascii.Error):
        return False

    return hmac.compare_digest(derived, expected)


# Precomputed dummy hash to equalize scrypt work when an email is unknown.
_DUMMY_PASSWORD_HASH = hash_password("TimingProtection#DummyPassword99")


def verify_dummy_password(password: str) -> None:
    """Run scrypt verification against a dummy hash to mitigate account enumeration timing leaks."""
    if not isinstance(password, str):
        candidate = ""
    elif len(password) > 128:
        return
    else:
        candidate = password
    verify_password(candidate, _DUMMY_PASSWORD_HASH)


def validate_password_strength(password: str) -> None:
    """Enforce baseline password length and character class requirements."""
    if not isinstance(password, str):
        raise ValueError("Password must be a string.")
    if len(password) < 10:
        raise ValueError("Password must be at least 10 characters long.")
    if len(password) > 128:
        raise ValueError("Password must be at most 128 characters long.")
    if not any(ch.isupper() for ch in password):
        raise ValueError("Password must contain at least one uppercase letter.")
    if not any(ch.islower() for ch in password):
        raise ValueError("Password must contain at least one lowercase letter.")
    if not any(ch.isdigit() for ch in password):
        raise ValueError("Password must contain at least one digit.")


def create_access_token(user_id: str, email: str) -> Tuple[str, int]:
    """Create a signed HS256 JWT access token and return (token, expires_in_seconds)."""
    if settings.JWT_ALGORITHM != "HS256":
        raise ValueError("Only HS256 JWT algorithm is supported.")

    expires_in = int(settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES) * 60
    now = datetime.now(timezone.utc)
    payload: Dict[str, Any] = {
        "sub": str(user_id),
        "email": email,
        "type": "access",
        "jti": str(uuid.uuid4()),
        "iss": _JWT_ISSUER,
        "aud": _JWT_AUDIENCE,
        "iat": now,
        "exp": now + timedelta(seconds=expires_in),
    }
    token = jwt.encode(
        payload,
        settings.get_effective_jwt_secret(),
        algorithm="HS256",
    )
    return token, expires_in


def decode_access_token(token: str) -> Dict[str, Any]:
    """Decode and strictly verify an HS256 JWT access token."""
    if not token or not isinstance(token, str):
        raise ValueError("Missing access token.")

    try:
        payload = jwt.decode(
            token,
            settings.get_effective_jwt_secret(),
            algorithms=["HS256"],
            audience=_JWT_AUDIENCE,
            issuer=_JWT_ISSUER,
            options={"require": ["exp", "iat", "iss", "aud", "sub", "jti"]},
        )
    except (jwt.PyJWTError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError("Invalid or expired access token.") from exc

    if payload.get("type") != "access" or not isinstance(payload.get("sub"), str) or not payload["sub"]:
        raise ValueError("Invalid access token claims.")

    return payload


def generate_refresh_token() -> str:
    """Generate a high-entropy CSPRNG refresh token."""
    return secrets.token_urlsafe(48)


def hash_token(raw_token: str) -> str:
    """Compute a deterministic SHA-256 hex digest for storing opaque tokens."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
