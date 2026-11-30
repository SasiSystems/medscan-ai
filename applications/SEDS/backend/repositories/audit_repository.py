"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Audit Log Repository

Author: Sasidhar A
"""

from typing import List, Optional
import uuid
from sqlalchemy.orm import Session

from backend.models.audit_log import AuditAction, AuditLog
from backend.repositories.base_repository import BaseRepository


class AuditRepository(BaseRepository[AuditLog]):
    def __init__(self, db: Session):
        super().__init__(AuditLog, db)

    def log_action(
        self,
        user_id: Optional[uuid.UUID],
        action: AuditAction,
        resource_type: str,
        resource_id: Optional[uuid.UUID] = None,
        description: Optional[str] = None,
        ip_address: Optional[str] = None,
    ) -> AuditLog:
        return self.create(
            {
                "user_id": user_id,
                "action": action,
                "resource_type": resource_type,
                "resource_id": resource_id,
                "description": description,
                "ip_address": ip_address,
            }
        )
