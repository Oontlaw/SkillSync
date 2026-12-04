"""
Work-specific anomaly detection and burnout detection.

Uses Isolation Forest on work feature vectors from ml/work_features.py.
Saves per-org calibrated models (`work_anomaly_{org_id}.joblib`).
"""

import os
from datetime import datetime, timedelta

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from database import BehavioralAnomaly, Task, Worker, WorkerIdentity, db
from ml import model_path
from ml.work_features import all_work_feature_vectors, work_feature_vector_for_worker

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
WORK_ANOMALY_THRESHOLD = -0.15  # legacy fallback

BURNOUT_SIGNALS = {
    "late_ratio_threshold": 0.4,
    "miss_acceleration_threshold": 0.3,
    "score_trend_negative": -0.2,
    "streak_collapse": True,
}


def _severity_float(severity_str: str) -> float:
    """Map severity label to 0-100 scale consistent with community BehavioralAnomaly."""
    mapping = {"high": 70.0, "medium": 40.0, "low": 20.0, "none": 0.0}
    return mapping.get(severity_str, 0.0)


def _discord_id_for_worker(worker_id: int) -> str:
    worker = db.session.get(Worker, worker_id)
    if worker and worker.discord_id:
        return worker.discord_id
    return f"work_{worker_id}"


def train(
    org_id: int, days: int = 30, min_tasks: int = 3, contamination: float = 0.1
) -> dict:
    """Train per-org quantile-calibrated Isolation Forest on 15-dim work vectors."""
    X, worker_ids = all_work_feature_vectors(org_id, days=days, min_tasks=min_tasks)

    if X.shape[0] < 3:
        return {
            "status": "skipped",
            "reason": f"Only {X.shape[0]} workers with sufficient data (need >=3)",
            "org_id": org_id,
        }

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = IsolationForest(
        n_estimators=100, contamination=contamination, random_state=42
    )
    model.fit(X_scaled)
    scores = model.decision_function(X_scaled)
    threshold = float(np.quantile(scores, contamination))
    anomalies = int(np.sum(scores <= threshold))

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(
        {"version": 2, "model": model, "scaler": scaler, "threshold": threshold},
        model_path("work_anomaly", org_id),
    )

    return {
        "status": "trained",
        "org_id": org_id,
        "workers": X.shape[0],
        "anomalies_found": anomalies,
        "threshold": round(threshold, 4),
    }


def predict(worker_id: int, org_id: int, days: int = 30) -> dict:
    """Score a worker for anomalous work behaviour."""
    mpath = model_path("work_anomaly", org_id)
    if not os.path.exists(mpath):
        return {
            "worker_id": worker_id,
            "error": "Model not trained for this org",
            "is_anomaly": False,
        }

    loaded = joblib.load(mpath)
    is_v2 = isinstance(loaded, dict) and loaded.get("version") == 2
    model = loaded["model"] if is_v2 else loaded
    scaler = loaded.get("scaler") if is_v2 else None
    threshold = float(loaded.get("threshold", WORK_ANOMALY_THRESHOLD)) if is_v2 else WORK_ANOMALY_THRESHOLD

    fv = work_feature_vector_for_worker(worker_id, org_id, days=days)
    if not is_v2 and fv.shape[0] > 10:
        fv_in = fv[:10].reshape(1, -1)
    else:
        fv_in = scaler.transform(fv.reshape(1, -1)) if scaler is not None else fv.reshape(1, -1)

    score = float(model.decision_function(fv_in)[0])
    is_anomaly = score <= threshold

    if is_anomaly and score <= threshold - 0.12:
        severity = "high"
    elif is_anomaly and score <= threshold - 0.05:
        severity = "medium"
    elif is_anomaly:
        severity = "low"
    else:
        severity = "none"

    return {
        "worker_id": worker_id,
        "anomaly_score": round(score, 4),
        "is_anomaly": bool(is_anomaly),
        "severity": severity,
        "features": fv.tolist(),
    }


def run_org_scan(org_id: int) -> list:
    """Scan org workers idempotently — never re-deduct points for an already-open anomaly."""
    identities = WorkerIdentity.query.filter_by(org_id=org_id, is_active=True).all()
    worker_ids = [i.worker_id for i in identities if i.worker_id]

    results = []
    for wid in worker_ids:
        try:
            result = predict(wid, org_id)
            if result.get("is_anomaly"):
                did = _discord_id_for_worker(wid)
                existing = BehavioralAnomaly.query.filter_by(
                    discord_id=did,
                    anomaly_type="work_anomaly",
                    cleared_at=None,
                ).first()
                if existing:
                    existing.severity = _severity_float(result["severity"])
                    result["anomaly_id"] = existing.id
                    result["deduplicated"] = True
                    results.append(result)
                    continue

                anomaly = BehavioralAnomaly(
                    discord_id=did,
                    guild_id=None,
                    anomaly_type="work_anomaly",
                    severity=_severity_float(result["severity"]),
                    source="work_engine",
                )
                db.session.add(anomaly)
                db.session.flush()

                from work_engine.scoring import award_work_points

                award_work_points(
                    worker_id=wid,
                    reason_key="work_anomaly_detected",
                    source="work_engine",
                    note=f"Work anomaly detected (severity: {result['severity']})",
                    org_id=org_id,
                )

                result["anomaly_id"] = anomaly.id
                results.append(result)
        except Exception as e:
            results.append({"worker_id": wid, "error": str(e)})

    db.session.commit()
    return results


def _had_prior_streak(worker_id: int, now: datetime) -> bool:
    """Return True if worker had >=7 completed tasks in the prior 30-day window."""
    cutoff = now - timedelta(days=30)
    completed_recent = Task.query.filter(
        Task.worker_id == worker_id,
        Task.status == "completed",
        Task.completed_at >= cutoff,
    ).count()
    return completed_recent >= 7


def detect_work_burnout(worker_id: int, org_id: int, days: int = 30) -> dict:
    """Heuristic burnout check using work + consent-gated prior features."""
    fv = work_feature_vector_for_worker(worker_id, org_id, days=days)
    signals = []

    if fv[6] > BURNOUT_SIGNALS["late_ratio_threshold"]:
        signals.append("high_late_ratio")

    if fv[5] > BURNOUT_SIGNALS["miss_acceleration_threshold"]:
        signals.append("miss_acceleration")

    if fv[7] < BURNOUT_SIGNALS["score_trend_negative"]:
        signals.append("declining_score")

    if BURNOUT_SIGNALS["streak_collapse"]:
        streak = int(fv[4] * 30)
        if streak == 0 and _had_prior_streak(worker_id, datetime.utcnow()):
            signals.append("streak_collapse")

    if len(signals) >= 3:
        risk = "high"
    elif len(signals) >= 2:
        risk = "medium"
    elif len(signals) >= 1:
        risk = "low"
    else:
        risk = "none"

    return {
        "worker_id": worker_id,
        "burnout_risk": risk,
        "signals": signals,
        "feature_vector": fv.tolist(),
    }
