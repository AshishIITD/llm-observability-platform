"""
database.py — SQLAlchemy models and DB setup for storing all LLM traces.
"""
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import os
from datetime import datetime

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./observability.db")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class LLMTrace(Base):
    """A single LLM call trace record."""
    __tablename__ = "llm_traces"

    id = Column(Integer, primary_key=True, index=True)
    trace_id = Column(String, index=True, unique=True)
    function_name = Column(String, index=True)
    provider = Column(String, index=True)          # e.g., "openai", "anthropic", "google"
    model = Column(String, index=True)             # e.g., "gpt-4o", "claude-sonnet"
    prompt = Column(Text)
    response = Column(Text)
    prompt_tokens = Column(Integer)
    completion_tokens = Column(Integer)
    total_tokens = Column(Integer)
    latency_ms = Column(Float)
    cost_usd = Column(Float)
    quality_score = Column(Float, nullable=True)   # LLM-as-judge 0.0-1.0
    timestamp = Column(DateTime, default=datetime.utcnow)
    tags = Column(String, nullable=True)           # JSON-encoded tag list


def create_tables():
    Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
