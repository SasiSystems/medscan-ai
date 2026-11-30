"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Authentication Request / Response Schemas

Author: Sasidhar A
"""

from uuid import UUID
from pydantic import BaseModel, EmailStr, Field
from backend.models.user import UserRole


class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=150)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=100)
    role: UserRole = UserRole.DOCTOR
    phone: str | None = None


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class UserResponse(BaseModel):
    id: UUID
    full_name: str
    email: EmailStr
    role: UserRole
    phone: str | None = None
    is_verified: bool
    is_superuser: bool
    is_active: bool

    model_config = {
        "from_attributes": True
    }
