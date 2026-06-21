"""Database models (SQLAlchemy ORM) and Pydantic schemas."""
from sqlalchemy import Column, String, Float, Integer, Text, DateTime, Boolean, JSON
from sqlalchemy.orm import DeclarativeBase
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
import uuid


class Base(DeclarativeBase):
    pass


class TraceRecord(Base):
    __tablename__ = "llm_traces"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    session_id = Column(String, index=True)
    user_id = Column(String, index=True, nullable=True)

    # Request
    model = Column(String, index=True)
    provider = Column(String)
    prompt = Column(Text)
    system_prompt = Column(Text, nullable=True)
    temperature = Column(Float, nullable=True)

    # Response
    response = Column(Text)
    finish_reason = Column(String, nullable=True)

    # Metrics
    latency_ms = Column(Float)
    prompt_tokens = Column(Integer)
    completion_tokens = Column(Integer)
    total_tokens = Column(Integer)
    cost_usd = Column(Float)

    # Quality
    quality_score = Column(Float, nullable=True)
    quality_evaluated = Column(Boolean, default=False)

    # Meta
    tags = Column(JSON, default=list)
    error = Column(Text, nullable=True)
    is_error = Column(Boolean, default=False)
    app_name = Column(String, nullable=True)


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class TraceCreate(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    user_id: Optional[str] = None
    model: str
    provider: str
    prompt: str
    system_prompt: Optional[str] = None
    temperature: Optional[float] = None
    response: str
    finish_reason: Optional[str] = None
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    tags: list[str] = []
    error: Optional[str] = None
    is_error: bool = False
    app_name: Optional[str] = None


class TraceOut(TraceCreate):
    id: str
    timestamp: datetime
    quality_score: Optional[float] = None
    quality_evaluated: bool = False

    class Config:
        from_attributes = True


class MetricsSummary(BaseModel):
    total_traces: int
    total_cost_usd: float
    avg_latency_ms: float
    p95_latency_ms: float
    avg_quality_score: Optional[float]
    error_rate: float
    traces_last_24h: int
    cost_last_7d: float
    top_models: list[dict]


class AlertConfig(BaseModel):
    latency_threshold_ms: float = 3000.0
    error_rate_threshold: float = 0.05
    quality_threshold: float = 0.6
    cost_daily_limit_usd: float = 10.0
