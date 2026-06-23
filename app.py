"""
FastAPI trace collector — receives traces from the SDK and persists to PostgreSQL.
Also serves the metrics aggregation API for the dashboard.
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from sqlalchemy import create_engine, text, func, desc
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
import numpy as np
import os
from loguru import logger

from models import Base, TraceRecord, TraceCreate, TraceOut, MetricsSummary
from pricing import calculate_cost

DB_URL = os.getenv("DATABASE_URL", "sqlite:///./observability.db")
if "sqlite" in DB_URL:
    engine = create_engine(DB_URL, connect_args={"check_same_thread": False})
else:
    engine = create_engine(DB_URL, pool_size=10, max_overflow=20)



@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    logger.info("LLM Observability Collector started")
    yield


app = FastAPI(
    title="LLM Observability Collector",
    description="Self-hosted LLM tracing & evaluation platform. By Ashish Singh.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def get_db():
    with Session(engine) as session:
        yield session


@app.get("/health")
def health():
    with Session(engine) as db:
        count = db.query(func.count(TraceRecord.id)).scalar()
    return {"status": "healthy", "total_traces": count}


@app.post("/traces", response_model=TraceOut, status_code=201)
def create_trace(trace: TraceCreate):
    record = TraceRecord(**trace.model_dump())
    with Session(engine) as db:
        db.add(record)
        db.commit()
        db.refresh(record)
        return TraceOut.model_validate(record)


@app.get("/traces", response_model=list[TraceOut])
def list_traces(
    limit: int = Query(50, le=500),
    offset: int = 0,
    model: str = None,
    session_id: str = None,
    tag: str = None,
    is_error: bool = None,
    since_hours: int = None,
):
    with Session(engine) as db:
        q = db.query(TraceRecord)
        if model:
            q = q.filter(TraceRecord.model == model)
        if session_id:
            q = q.filter(TraceRecord.session_id == session_id)
        if is_error is not None:
            q = q.filter(TraceRecord.is_error == is_error)
        if since_hours:
            cutoff = datetime.utcnow() - timedelta(hours=since_hours)
            q = q.filter(TraceRecord.timestamp >= cutoff)
        traces = q.order_by(desc(TraceRecord.timestamp)).offset(offset).limit(limit).all()
        return [TraceOut.model_validate(t) for t in traces]


@app.get("/traces/{trace_id}", response_model=TraceOut)
def get_trace(trace_id: str):
    with Session(engine) as db:
        t = db.query(TraceRecord).filter(TraceRecord.id == trace_id).first()
        if not t:
            raise HTTPException(404, "Trace not found")
        return TraceOut.model_validate(t)


@app.get("/metrics/summary", response_model=MetricsSummary)
def get_summary():
    with Session(engine) as db:
        all_traces = db.query(TraceRecord).all()
        if not all_traces:
            return MetricsSummary(
                total_traces=0, total_cost_usd=0, avg_latency_ms=0,
                p95_latency_ms=0, avg_quality_score=None, error_rate=0,
                traces_last_24h=0, cost_last_7d=0, top_models=[],
            )

        latencies = [t.latency_ms for t in all_traces if t.latency_ms]
        costs = [t.cost_usd for t in all_traces if t.cost_usd]
        quality = [t.quality_score for t in all_traces if t.quality_score is not None]
        errors = sum(1 for t in all_traces if t.is_error)

        cutoff_24h = datetime.utcnow() - timedelta(hours=24)
        cutoff_7d = datetime.utcnow() - timedelta(days=7)
        recent = sum(1 for t in all_traces if t.timestamp >= cutoff_24h)
        cost_7d = sum(t.cost_usd for t in all_traces if t.timestamp >= cutoff_7d and t.cost_usd)

        # Top models by usage
        model_counts: dict[str, int] = {}
        for t in all_traces:
            model_counts[t.model] = model_counts.get(t.model, 0) + 1
        top_models = [{"model": m, "count": c} for m, c in
                      sorted(model_counts.items(), key=lambda x: -x[1])[:5]]

        return MetricsSummary(
            total_traces=len(all_traces),
            total_cost_usd=round(sum(costs), 4),
            avg_latency_ms=round(np.mean(latencies), 2) if latencies else 0,
            p95_latency_ms=round(np.percentile(latencies, 95), 2) if latencies else 0,
            avg_quality_score=round(np.mean(quality), 4) if quality else None,
            error_rate=round(errors / len(all_traces), 4),
            traces_last_24h=recent,
            cost_last_7d=round(cost_7d, 4),
            top_models=top_models,
        )


@app.get("/metrics/timeseries")
def get_timeseries(hours: int = 24, bucket_minutes: int = 60):
    """Return latency and cost bucketed by time for charting."""
    with Session(engine) as db:
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        traces = db.query(TraceRecord).filter(TraceRecord.timestamp >= cutoff).all()

    if not traces:
        return {"buckets": []}

    from collections import defaultdict
    import math

    buckets: dict[int, list] = defaultdict(list)
    for t in traces:
        bucket = math.floor(t.timestamp.timestamp() / (bucket_minutes * 60))
        buckets[bucket].append(t)

    result = []
    for bucket_key in sorted(buckets.keys()):
        ts = datetime.utcfromtimestamp(bucket_key * bucket_minutes * 60)
        group = buckets[bucket_key]
        lats = [t.latency_ms for t in group if t.latency_ms]
        result.append({
            "timestamp": ts.isoformat(),
            "count": len(group),
            "avg_latency_ms": round(np.mean(lats), 2) if lats else 0,
            "total_cost_usd": round(sum(t.cost_usd for t in group if t.cost_usd), 6),
            "error_count": sum(1 for t in group if t.is_error),
        })
    return {"buckets": result}
