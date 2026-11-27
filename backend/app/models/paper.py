import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, String, Integer, Text, DateTime, JSON, ForeignKey, UniqueConstraint
from sqlalchemy.orm import relationship
from app.db.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Paper(Base):
    __tablename__ = "papers"
    __table_args__ = (
        UniqueConstraint("owner_id", "file_hash", name="uq_papers_owner_file_hash"),
    )

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    owner_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(Text, nullable=False)
    authors = Column(JSON, default=list, nullable=False)
    year = Column(Integer, nullable=True)
    venue = Column(String(255), nullable=True)
    abstract = Column(Text, nullable=True)
    field = Column(String(100), nullable=True)
    file_path = Column(String(500), nullable=False)
    file_hash = Column(String(64), index=True, nullable=True)
    total_pages = Column(Integer, default=0)
    status = Column(String(20), default="processing")
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    owner = relationship("User", back_populates="papers")
    chunks = relationship(
        "Chunk",
        back_populates="paper",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
