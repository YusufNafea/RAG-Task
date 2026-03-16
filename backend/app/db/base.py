"""
Shared SQLAlchemy declarative Base.
Imported by both db/database.py and models/database.py to avoid circular imports.
"""
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass
