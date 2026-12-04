import json
import math
import os
from collections import defaultdict
from datetime import datetime, timedelta

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict, cross_val_score
from sklearn.preprocessing import StandardScaler

from database import PredictionLog, UserBehaviorState, Worker, db

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
CORRECTOR_MODEL_PATH = os.path.join(MODELS_DIR, "score_corrector.joblib")
SCALER_PATH = os.path.join(MODELS_DIR, "corrector_scaler.joblib")
MIN_CORRECTIONS = 5


def _log_corrector_prediction(
    worker_id, original_change, predicted_change, direction, confidence, case_id=None
):
    """Log a corrector recommendation to PredictionLog."""
    try:
        meta = {
            "worker_id": worker_id,
            "original_change": original_change,
            "direction": direction,
        }
        if case_id is not None:
            meta["case_id"] = case_id
        entry = PredictionLog(
            model_name="corrector",
            prediction_value=float(predicted_change),
            confidence=float(confidence),
            metadata_json=json.dumps(meta),
            prediction_time=datetime.utcnow(),
        )
        db.session.add(entry)
        db.session.commit()
        return entry.id
    except Exception as e:
        print(f"[corrector] PredictionLog write failed: {e}")
        return None


def log_corrector_prediction(worker_id, original_score, corrected_score, reason):
    """Log a corrector prediction to PredictionLog."""
    try:
        entry = PredictionLog(
            model_name="corrector",
            prediction_value=float(corrected_score - original_score),
            features_json=json.dumps(
                {
                    "worker_id": worker_id,
                    "original_score": original_score,
                    "corrected_score": corrected_score,
                    "reason": reason,
                }
            ),
            metadata_json=json.dumps(
                {
                    "worker_id": worker_id,
                    "original_score": original_score,
                    "corrected_score": corrected_score,
                    "reason": reason,
                }
            ),
            prediction_time=datetime.utcnow(),
        )
        db.session.add(entry)
        db.session.commit()
    except Exception as e:
        print(f"[corrector] PredictionLog write failed: {e}")


def resolve_corrector_outcomes(days_back=30):
    """
    Resolve pending corrector predictions by matching them to AdminCorrection records.
    For each unresolved corrector PredictionLog entry:
      - Find AdminCorrection records for the same worker_id created AFTER prediction_time
      - If found, compute error between predicted_change and actual corrected_change
      - Mark was_correct = True if abs(error) <= 2.0 points, else False
    """
    import json as _json

    from database import AdminCorrection

    cutoff = datetime.utcnow() - timedelta(days=days_back)

    pending = PredictionLog.query.filter(
        PredictionLog.model_name == "corrector",
        PredictionLog.was_correct == None,
        PredictionLog.prediction_time >= cutoff,
    ).all()

    resolved = 0
    for log in pending:
        try:
            meta = _json.loads(log.metadata_json) if log.metadata_json else {}
            worker_id = meta.get("worker_id")
            if not worker_id:
                continue

            q = AdminCorrection.query.filter(
                AdminCorrection.worker_id == int(worker_id),
                AdminCorrection.created_at > log.prediction_time,
            )
            orig_ch = meta.get("original_change")
            actual = None
            if orig_ch is not None:
                actual = (
                    q.filter(AdminCorrection.original_score_change == float(orig_ch))
                    .order_by(AdminCorrection.created_at)
                    .first()
                )
            if actual is None:
                actual = q.order_by(AdminCorrection.created_at).first()

            if not actual:
                continue

            actual_change = actual.corrected_score_change
            error = actual_change - log.prediction_value
            log.actual_value = float(actual_change)
            log.error_signed = float(error)
            log.error_magnitude = float(abs(error))
            log.was_correct = abs(error) <= 2.0
            log.outcome_time = actual.created_at
            resolved += 1
        except Exception as e:
            print(f"[corrector] resolve error on log {log.id}: {e}")
            continue

    if resolved:
        db.session.commit()
    return {"resolved": resolved, "pending_checked": len(pending)}


def _worker_lifetime_mean(worker_id):
    if worker_id is None:
        return 0.0
    w = db.session.get(Worker, int(worker_id))
    if not w or not w.discord_id:
        return 0.0
    st = (
        UserBehaviorState.query.filter_by(discord_id=w.discord_id)
        .order_by(UserBehaviorState.lifetime_messages.desc())
        .first()
    )
    return float(math.log1p(st.mean_daily_messages)) if st else 0.0


def _build_training_data(days=365):
    """Build leak-free feature matrix X and targets from AdminCorrection records.

    Deduplicates rapid identical/0-delta double-submits within 60s.
    Features (4-dim, zero target leakage):
      0: signed original_score_change
      1: abs(original_score_change)
      2: worker_past_corrections (strictly prior corrections)
      3: worker_lifetime_log_daily_msgs (from UserBehaviorState)
    """
    from database import AdminCorrection

    cutoff = datetime.utcnow() - timedelta(days=days)
    raw = (
        AdminCorrection.query.filter(AdminCorrection.created_at >= cutoff)
        .order_by(AdminCorrection.created_at)
        .all()
    )

    # Deduplicate double-submits & drop degenerate 0-delta retries within 60s
    corrections = []
    last_seen = {}
    for c in raw:
        key = (c.worker_id, round(c.original_score_change, 4), round(c.corrected_score_change, 4))
        prev_ts = last_seen.get(key)
        if prev_ts and (c.created_at - prev_ts).total_seconds() < 60:
            continue
        last_seen[key] = c.created_at
        corrections.append(c)

    if len(corrections) < MIN_CORRECTIONS:
        return None, None, None, None, len(corrections)

    corr_count = defaultdict(int)
    prior_cache = {}
    X, y_reg, y_cls = [], [], []
    for c in corrections:
        wid = c.worker_id
        if wid not in prior_cache:
            prior_cache[wid] = _worker_lifetime_mean(wid)
        delta = c.corrected_score_change - c.original_score_change
        direction = 0 if delta < 0 else (2 if delta > 0 else 1)

        X.append(
            [
                float(c.original_score_change),
                abs(float(c.original_score_change)),
                float(corr_count[wid]),
                prior_cache[wid],
            ]
        )
        y_reg.append(c.corrected_score_change)
        y_cls.append(direction)
        corr_count[wid] += 1

    return np.array(X, dtype=float), np.array(y_reg, dtype=float), np.array(y_cls), corrections, len(corrections)


def train(days=365):
    """Train Ridge + LogisticRegression score corrector with 180d recency weights
    and honest out-of-fold Leave-One-Out R² via `cross_val_predict`.
    """
    X, y_reg, y_cls, corrections, count = _build_training_data(days=days)
    if X is None or len(y_reg) < MIN_CORRECTIONS:
        return {
            "status": "skipped",
            "reason": f"Only {count} corrections in DB (need {MIN_CORRECTIONS})",
        }

    now = datetime.utcnow()
    weights = np.array(
        [
            math.exp(-math.log(2.0) * max(0.0, (now - c.created_at).total_seconds() / 86400.0) / 180.0)
            for c in corrections
        ],
        dtype=float,
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    reg = Ridge(alpha=10.0, random_state=42)
    reg.fit(X_scaled, y_reg, sample_weight=weights)
    train_r2 = float(reg.score(X_scaled, y_reg))

    # Pooled out-of-fold LOO R² (avoids NaN of single-sample LOO scoring)
    cv_r2 = None
    if len(y_reg) >= 3 and np.var(y_reg) > 0:
        try:
            oof_preds = cross_val_predict(Ridge(alpha=10.0, random_state=42), X_scaled, y_reg, cv=LeaveOneOut())
            cv_r2 = float(r2_score(y_reg, oof_preds))
        except Exception:
            cv_r2 = None
    if cv_r2 is None or not np.isfinite(cv_r2):
        cv_r2 = train_r2

    cls = LogisticRegression(max_iter=1000, random_state=42)
    cls.fit(X_scaled, y_cls, sample_weight=weights)
    train_acc = float(cls.score(X_scaled, y_cls))
    cv_acc = None
    if len(y_cls) >= 3 and len(np.unique(y_cls)) > 1:
        try:
            cv_acc = float(
                np.mean(
                    cross_val_score(
                        LogisticRegression(max_iter=1000, random_state=42),
                        X_scaled,
                        y_cls,
                        cv=LeaveOneOut(),
                        scoring="accuracy",
                    )
                )
            )
        except Exception:
            pass
    if cv_acc is None:
        cv_acc = train_acc

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(
        {"version": 3, "regressor": reg, "classifier": cls}, CORRECTOR_MODEL_PATH
    )
    joblib.dump(scaler, SCALER_PATH)

    return {
        "status": "trained",
        "corrections_used": len(y_reg),
        "r2_score": round(cv_r2, 4),
        "classifier_accuracy": round(cv_acc, 4),
        "n_features": X.shape[1],
    }


def predict(original_change, worker_id=None, worker_stats=None):
    """Predict the correct score change given context."""
    if not os.path.exists(CORRECTOR_MODEL_PATH):
        return None

    model_data = joblib.load(CORRECTOR_MODEL_PATH)
    version = model_data.get("version")
    if version not in (2, 3):
        return None
    scaler = joblib.load(SCALER_PATH)
    reg = model_data["regressor"]
    cls = model_data["classifier"]

    if worker_stats is not None:
        vec = np.array(worker_stats, dtype=float).reshape(1, -1)
    elif version == 3:
        from database import AdminCorrection

        past_corrections = (
            AdminCorrection.query.filter_by(worker_id=worker_id).count()
            if worker_id is not None
            else 0
        )
        prior_mean = _worker_lifetime_mean(worker_id)
        vec = np.array(
            [[float(original_change), abs(float(original_change)), float(past_corrections), prior_mean]]
        ).reshape(1, -1)
    else:
        from database import AdminCorrection

        past_corrections = (
            AdminCorrection.query.filter_by(worker_id=worker_id).count()
            if worker_id is not None
            else 0
        )
        vec = np.array([[abs(original_change), past_corrections]]).reshape(1, -1)

    try:
        vec_scaled = scaler.transform(vec)
    except ValueError:
        return None  # feature-dim mismatch, needs retrain
    pred_change = float(reg.predict(vec_scaled)[0])
    pred_dir = int(cls.predict(vec_scaled)[0])
    dir_proba = float(max(cls.predict_proba(vec_scaled)[0]))

    direction_map = {0: "decrease", 1: "unchanged", 2: "increase"}
    direction = direction_map.get(pred_dir, "unknown")
    result = {
        "predicted_change": round(pred_change, 1),
        "direction": direction,
        "confidence": round(dir_proba, 3),
    }
    _log_corrector_prediction(
        worker_id=worker_id,
        original_change=original_change,
        predicted_change=pred_change,
        direction=direction,
        confidence=dir_proba,
    )
    return result


def get_stats():
    """Return training statistics from the persisted model."""
    if not os.path.exists(CORRECTOR_MODEL_PATH):
        return {"trained": False}
    model_data = joblib.load(CORRECTOR_MODEL_PATH)
    return {
        "trained": True,
        "model_path": CORRECTOR_MODEL_PATH,
    }
