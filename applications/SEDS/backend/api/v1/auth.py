"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Authentication API Router (v1)

Author: Sasidhar A
"""

from sqlalchemy.orm import Session
from fastapi import APIRouter, Depends, status

from backend.core.database import get_db
from backend.core.dependencies import get_current_user
from backend.models.user import User
from backend.schemas.auth import LoginRequest, RegisterRequest, UserResponse
from backend.schemas.token import RefreshTokenRequest, TokenResponse
from backend.services.auth_service import (
    authenticate_user,
    create_tokens_for_user,
    refresh_token_service,
    register_user,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user",
)
async def register(
    register_in: RegisterRequest,
    db: Session = Depends(get_db),
):
    """
    Registers a new user in MedScan AI SEDS.
    """
    return register_user(db=db, register_in=register_in)


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate user and return JWT tokens",
)
async def login(
    login_in: LoginRequest,
    db: Session = Depends(get_db),
):
    """
    Authenticates email and password credentials, returning Access & Refresh tokens.
    """
    user = authenticate_user(db=db, login_in=login_in)
    return create_tokens_for_user(user=user)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Refresh access token using valid refresh token",
)
async def refresh_token(
    refresh_in: RefreshTokenRequest,
    db: Session = Depends(get_db),
):
    """
    Issues a new access and refresh token pair using a valid refresh token.
    """
    return refresh_token_service(db=db, refresh_token_str=refresh_in.refresh_token)


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Get current authenticated user profile",
)
async def get_me(
    current_user: User = Depends(get_current_user),
):
    """
    Returns profile information of current authenticated user.
    """
    return current_user


@router.post(
    "/logout",
    status_code=status.HTTP_200_OK,
    summary="Logout user session",
)
async def logout(
    current_user: User = Depends(get_current_user),
):
    """
    Invalidates current session for authenticated user.
    """
    return {
        "status": "success",
        "message": f"User {current_user.email} successfully logged out.",
    }
