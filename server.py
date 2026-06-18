"""
server.py — FastAPI backend exposing trace data and triggering drift alerts.
"""
from fastapi import FastAPI, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from database import get_db, LLMTrace, create_tables
from typing import Optional
import json

create_tables()
app = FastAPI(title="LLM Observability Platform API")

QUALITY_DRIFT_THRESHOLD = 0.65  # Alert if avg quality drops below this
DRIFT_WINDOW_SIZE = 100          # Rolling window size for drift detection


@app.get("/traces")
def get_traces(
    limit: int = Query(50, le=500),
    provider: Optional[str] = None,
    model: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Get recent LLM call traces, optionally filtered by provider/model."""
    q = db.query(LLMTrace).order_by(desc(LLMTrace.timestamp))
    if provider:
        q = q.filter(LLMTrace.provider == provider)
    if model:
        q = q.filter(LLMTrace.model == model)
    traces = q.limit(limit).all()
    return [
        {
            "trace_id": t.trace_id,
            "function_name": t.function_name,
            "provider": t.provider,
            "model": t.model,
            "latency_ms": t.latency_ms,
            "total_tokens": t.total_tokens,
            "cost_usd": t.cost_usd,
            "quality_score": t.quality_score,
            "timestamp": str(t.timestamp),
        }
        for t in traces
    ]


@app.get("/metrics/summary")
def get_summary(db: Session = Depends(get_db)):
    """Aggregate metrics: total cost, avg latency, avg quality by model."""
    results = db.query(
        LLMTrace.model,
        func.count(LLMTrace.id).label("calls"),
        func.avg(LLMTrace.latency_ms).label("avg_latency_ms"),
        func.sum(LLMTrace.cost_usd).label("total_cost_usd"),
        func.avg(LLMTrace.quality_score).label("avg_quality"),
    ).group_by(LLMTrace.model).all()

    return [
        {
            "model": r.model,
            "calls": r.calls,
            "avg_latency_ms": round(r.avg_latency_ms or 0, 2),
            "total_cost_usd": round(r.total_cost_usd or 0, 4),
            "avg_quality": round(r.avg_quality or 0, 3),
        }
        for r in results
    ]


@app.get("/alerts/drift")
def check_quality_drift(db: Session = Depends(get_db)):
    """
    Drift detection: checks if the rolling average quality score
    over the last DRIFT_WINDOW_SIZE queries has dropped below threshold.
    """
    recent = (
        db.query(LLMTrace.quality_score)
        .filter(LLMTrace.quality_score.isnot(None))
        .order_by(desc(LLMTrace.timestamp))
        .limit(DRIFT_WINDOW_SIZE)
        .all()
    )
    if not recent:
        return {"drift_detected": False, "message": "Not enough data yet."}

    scores = [r[0] for r in recent]
    avg_quality = sum(scores) / len(scores)
    drift = avg_quality < QUALITY_DRIFT_THRESHOLD

    return {
        "drift_detected": drift,
        "avg_quality_score": round(avg_quality, 3),
        "threshold": QUALITY_DRIFT_THRESHOLD,
        "window_size": len(scores),
        "alert": f"⚠️ Quality drift detected! Avg={avg_quality:.3f} below threshold={QUALITY_DRIFT_THRESHOLD}" if drift else None,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
