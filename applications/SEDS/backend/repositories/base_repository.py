"""
MedScan AI
Smart Esophageal Diagnosis System (SEDS)
Base Repository Pattern Implementation

Author: Sasidhar A
"""

from typing import Generic, List, Optional, Type, TypeVar
import uuid
from sqlalchemy.orm import Session

from backend.models.base import BaseModel

ModelType = TypeVar("ModelType", bound=BaseModel)


class BaseRepository(Generic[ModelType]):
    """
    Generic Base Repository encapsulating common SQLAlchemy CRUD operations.
    """

    def __init__(self, model: Type[ModelType], db: Session):
        self.model = model
        self.db = db

    def get_by_id(self, id: uuid.UUID) -> Optional[ModelType]:
        """
        Get record by primary key ID.
        """
        return self.db.query(self.model).filter(self.model.id == id, self.model.is_active == True).first()

    def get_all(self, skip: int = 0, limit: int = 100) -> List[ModelType]:
        """
        Get all active records with pagination.
        """
        return self.db.query(self.model).filter(self.model.is_active == True).offset(skip).limit(limit).all()

    def create(self, obj_in: dict) -> ModelType:
        """
        Create and persist a new record.
        """
        db_obj = self.model(**obj_in)
        self.db.add(db_obj)
        self.db.commit()
        self.db.refresh(db_obj)
        return db_obj

    def update(self, db_obj: ModelType, obj_in: dict) -> ModelType:
        """
        Update an existing record.
        """
        for field, value in obj_in.items():
            if hasattr(db_obj, field) and value is not None:
                setattr(db_obj, field, value)
        self.db.commit()
        self.db.refresh(db_obj)
        return db_obj

    def soft_delete(self, id: uuid.UUID) -> bool:
        """
        Soft-delete a record by setting is_active = False.
        """
        db_obj = self.get_by_id(id)
        if db_obj:
            db_obj.is_active = False
            self.db.commit()
            return True
        return False
