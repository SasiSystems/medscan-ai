"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
JWT Security Utilities

Author: Sasidhar A
"""

import uuid
from datetime import datetime, timedelta, timezone
from jose import JWTError, jwt

from backend.core.config import settings

SECRET_KEY = settings.SECRET_KEY
ALGORITHM = settings.ALGORITHM
ACCESS_TOKEN_EXPIRE_MINUTES = settings.ACCESS_TOKEN_EXPIRE_MINUTES
REFRESH_TOKEN_EXPIRE_DAYS = settings.REFRESH_TOKEN_EXPIRE_DAYS


def create_access_token(data: dict, expires_delta: timedelta | None = None) -> str:
    """
    Create a signed JWT Access Token with claims:
    sub, email, role, jti, iat, exp, type.
    """
    now = datetime.now(timezone.utc)
    expire = now + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))

    payload = {
        "sub": str(data.get("sub")),
        "email": data.get("email"),
        "role": str(data.get("role")),
        "jti": str(uuid.uuid4()),
        "iat": int(now.timestamp()),
        "exp": expire,
        "type": "access",
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def create_refresh_token(data: dict, expires_delta: timedelta | None = None) -> str:
    """
    Create a signed JWT Refresh Token with extended claims:
    sub, email, role, jti, iat, exp, type.
    """
    now = datetime.now(timezone.utc)
    expire = now + (expires_delta or timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS))

    payload = {
        "sub": str(data.get("sub")),
        "email": data.get("email"),
        "role": str(data.get("role")),
        "jti": str(uuid.uuid4()),
        "iat": int(now.timestamp()),
        "exp": expire,
        "type": "refresh",
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def verify_token(token: str) -> dict | None:
    """
    Decode and verify a JWT token signature and expiration.
    Returns payload dict if valid, None if invalid or expired.
    """
    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
        )
        return payload
    except JWTError:
        return None
