"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
User Repository

Author: Sasidhar A
"""

from typing import Optional
import uuid
from sqlalchemy.orm import Session

from backend.models.user import User
from backend.repositories.base_repository import BaseRepository


class UserRepository(BaseRepository[User]):
    def __init__(self, db: Session):
        super().__init__(User, db)

    def get_by_email(self, email: str) -> Optional[User]:
        clean_email = email.strip().lower()
        return self.db.query(User).filter(User.email == clean_email, User.is_active == True).first()
