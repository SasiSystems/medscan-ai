"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
JWT Token Schemas

Author: Sasidhar A
"""

from pydantic import BaseModel


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class RefreshTokenRequest(BaseModel):
    refresh_token: str
