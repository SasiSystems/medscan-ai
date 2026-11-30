"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Authentication Business Logic Service

Author: Sasidhar A
"""

import uuid
from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from backend.core.config import settings
from backend.core.logging import logger
from backend.models.user import User
from backend.schemas.auth import LoginRequest, RegisterRequest
from backend.schemas.token import TokenResponse
from backend.utils.jwt import create_access_token, create_refresh_token, verify_token
from backend.utils.password import hash_password, verify_password


def get_user_by_email(db: Session, email: str) -> User | None:
    """
    Retrieve user record by email (case-insensitive & trimmed).
    """
    clean_email = email.strip().lower()
    return db.query(User).filter(User.email == clean_email).first()


def register_user(db: Session, register_in: RegisterRequest) -> User:
    """
    Register a new user after verifying unique email address.
    """
    clean_email = register_in.email.strip().lower()
    existing_user = get_user_by_email(db, email=clean_email)
    if existing_user:
        logger.warning(f"USER_REGISTRATION_FAILED | Email already exists: {clean_email}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A user with this email address already exists.",
        )

    hashed = hash_password(register_in.password)
    user = User(
        full_name=register_in.full_name.strip(),
        email=clean_email,
        password_hash=hashed,
        role=register_in.role,
        phone=register_in.phone.strip() if register_in.phone else None,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    logger.info(f"USER_REGISTERED | User ID: {user.id} | Email: {user.email} | Role: {user.role}")
    return user


def authenticate_user(db: Session, login_in: LoginRequest) -> User:
    """
    Authenticate user with email and password credentials.
    Generic error message to prevent user enumeration attacks.
    """
    clean_email = login_in.email.strip().lower()
    user = get_user_by_email(db, email=clean_email)

    invalid_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid email or password credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if not user:
        logger.warning(f"LOGIN_FAILED | User not found: {clean_email}")
        raise invalid_exception

    if not verify_password(login_in.password, user.password_hash):
        logger.warning(f"LOGIN_FAILED | Incorrect password for user: {clean_email}")
        raise invalid_exception

    if not user.is_active:
        logger.warning(f"LOGIN_FAILED | User account inactive: {clean_email}")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive. Please contact system administrator.",
        )

    logger.info(f"LOGIN_SUCCESS | User ID: {user.id} | Email: {user.email}")
    return user


def create_tokens_for_user(user: User) -> TokenResponse:
    """
    Generate signed Access Token and Refresh Token for a valid user.
    """
    token_data = {
        "sub": str(user.id),
        "email": user.email,
        "role": user.role.value if hasattr(user.role, "value") else str(user.role),
    }

    access_token = create_access_token(data=token_data)
    refresh_token = create_refresh_token(data=token_data)

    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


def refresh_token_service(db: Session, refresh_token_str: str) -> TokenResponse:
    """
    Validate refresh token and perform token rotation (issuing new access & refresh tokens).
    """
    payload = verify_token(refresh_token_str)
    if not payload or payload.get("type") != "refresh":
        logger.warning("TOKEN_REFRESH_FAILED | Invalid or expired refresh token")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id_str = payload.get("sub")
    try:
        user_id = uuid.UUID(str(user_id_str))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid user ID in refresh token.",
        )

    user = db.query(User).filter(User.id == user_id).first()

    if not user or not user.is_active:
        logger.warning(f"TOKEN_REFRESH_FAILED | User {user_id} not found or inactive")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User associated with this refresh token is invalid or inactive.",
        )

    logger.info(f"TOKEN_REFRESH_SUCCESS | User ID: {user.id} | Rotation Completed")
    return create_tokens_for_user(user)
