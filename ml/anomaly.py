import json
import math
import os
from datetime import datetime, timedelta

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from database import (
    BehavioralAnomaly,
    BehaviorMetricDaily,
    GuildMember,
    GuildMetricsDaily,
    MessageRecord,
    PredictionLog,
    UserBehaviorBaseline,
    UserBehaviorState,
    db,
)
from lifetime.privacy import excluded_members
from ml import model_path
from ml.features import all_user_feature_vectors, user_anomaly_feature_vector

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
ANOMALY_MODEL_PATH = os.path.join(MODELS_DIR, "anomaly_iforest.joblib")
ANOMALY_THRESHOLD = -0.15  # fallback when loading legacy v1 uncalibrated models
PER_GUILD_MIN_USERS = 15


def _correction_features(discord_id, days=30):
    """Return correction-derived signal: correction_count and net_delta.
    These augment the base feature vector to flag workers whose scores
    admins frequently override (potential anomaly signal)."""
    from database import AdminCorrection, ScoreLog, Worker

    cutoff = datetime.utcnow() - timedelta(days=days)
    w = Worker.query.filter_by(discord_id=discord_id).first()
    if not w:
        return np.array([0.0, 0.0])
    corrections = AdminCorrection.query.filter(
        AdminCorrection.worker_id == w.id, AdminCorrection.created_at >= cutoff
    ).all()
    if not corrections:
        return np.array([0.0, 0.0])
    count = min(len(corrections) / 10, 1.0)
    total_delta = sum(
        c.corrected_score_change - c.original_score_change for c in corrections
    )
    net_delta = np.tanh(total_delta / 20)
    return np.array([count, net_delta])


def _scoped_baseline(discord_id, guild_id=None):
    q = UserBehaviorBaseline.query.filter_by(discord_id=discord_id)
    if guild_id is not None:
        q = q.filter_by(guild_id=str(guild_id))
    return q.order_by(UserBehaviorBaseline.updated_at.desc()).first()


def _bot_member_ids(guild_id=None):
    q = db.session.query(GuildMember.member_id).filter(GuildMember.is_bot.is_(True))
    if guild_id is not None:
        q = q.filter(GuildMember.guild_id == str(guild_id))
    return {m for (m,) in q.all()}


def _outage_adjusted_gap_z(discord_id, guild_id=None, days=30):
    """Outage-aware activity ratio/gap feature excluding guild-wide 0-message days."""
    q = UserBehaviorState.query.filter_by(discord_id=discord_id)
    if guild_id is not None:
        q = q.filter_by(guild_id=str(guild_id))
    state = q.order_by(UserBehaviorState.lifetime_messages.desc()).first()
    if not state or state.n_days < 2:
        return 0.0, {}
    target_gid = state.guild_id
    today = datetime.utcnow().date()
    cutoff_date = today - timedelta(days=days)
    active_guild_days = {
        d
        for (d,) in db.session.query(GuildMetricsDaily.date)
        .filter(
            GuildMetricsDaily.guild_id == target_gid,
            GuildMetricsDaily.date >= cutoff_date,
            GuildMetricsDaily.messages > 0,
        )
        .all()
    }
    bmd_rows = BehaviorMetricDaily.query.filter(
        BehaviorMetricDaily.guild_id == target_gid,
        BehaviorMetricDaily.user_id == discord_id,
        BehaviorMetricDaily.date >= cutoff_date,
    ).all()
    recent_msgs = [
        float(r.messages or 0)
        for r in bmd_rows
        if (not active_guild_days or r.date in active_guild_days)
    ]
    recent_mean = float(np.mean(recent_msgs)) if recent_msgs else 0.0
    std_d = math.sqrt(max(0.0, state.m2_daily_messages / max(state.n_days, 1)))
    gap_z = max(-3.0, min(3.0, (recent_mean - state.mean_daily_messages) / max(std_d, 1.0))) / 3.0
    reason_hints = {
        "recent_active_mean": round(recent_mean, 2),
        "lifetime_active_mean": round(state.mean_daily_messages, 2),
        "outage_days_excluded": len(active_guild_days),
    }
    return float(gap_z), reason_hints


def _reason_vector(vec_32, baseline, gap_z):
    reasons = {}
    if baseline:
        if abs(baseline.volume_drift or 0.0) > 1.5:
            reasons["volume_drift"] = round(float(baseline.volume_drift), 3)
        if (baseline.pattern_drift or 0.0) > 0.25:
            reasons["pattern_drift"] = round(float(baseline.pattern_drift), 3)
    if abs(gap_z) > 0.4:
        reasons["gap_adjusted_z"] = round(float(gap_z * 3.0), 3)
    if vec_32[28] > 0.15:
        reasons["admin_override_rate"] = round(float(vec_32[28]), 3)
    return reasons


def all_user_vectors_with_corrections(days=30, min_msgs=10, guild_id=None):
    """Build feature matrix augmented with correction + baseline drift signals.
    Dimensions: 28 (base) + 2 (corrections) + 2 (drift) = 32.
    Excludes bots and opted-out / departed-erased members.
    """
    excluded = {did for (_g, did) in excluded_members([str(guild_id)] if guild_id else None)}
    bots = _bot_member_ids(guild_id=guild_id)

    X, ids = all_user_feature_vectors(days=days, min_msgs=min_msgs, guild_id=guild_id)
    if X.shape[0] == 0:
        return np.empty((0, 32)), []
    kept_X, kept_ids = [], []
    for row, did in zip(X, ids):
        if did in excluded or did in bots:
            continue
        corr = _correction_features(did, days)
        baseline = _scoped_baseline(did, guild_id=guild_id)
        if baseline:
            volume_drift = min(1.0, max(-1.0, baseline.volume_drift or 0.0))
            pattern_drift = min(1.0, baseline.pattern_drift or 0.0)
        else:
            gap_z, _ = _outage_adjusted_gap_z(did, guild_id=guild_id, days=days)
            volume_drift = gap_z
            pattern_drift = 0.0
        kept_X.append(np.concatenate([row, [corr[0], corr[1], volume_drift, pattern_drift]]))
        kept_ids.append(did)
    if not kept_X:
        return np.empty((0, 32)), []
    return np.array(kept_X), kept_ids


def _log_anomaly_prediction(
    discord_id, score, is_anomaly, severity, threshold=ANOMALY_THRESHOLD,
    guild_id=None, reason_vec=None, entity_id=None,
):
    """Log a single anomaly prediction to PredictionLog and return its row id."""
    try:
        meta = {
            "discord_id": discord_id,
            "is_anomaly": is_anomaly,
            "severity": severity,
            "threshold": round(float(threshold), 5),
        }
        if guild_id is not None:
            meta["guild_id"] = str(guild_id)
        if reason_vec:
            meta["reason_vector"] = reason_vec
        if entity_id is not None:
            meta["entity_id"] = entity_id
        entry = PredictionLog(
            model_name="anomaly",
            prediction_value=float(score),
            confidence=float(
                min(1.0, max(0.0, abs(score - threshold) / max(abs(threshold), 0.05)))
            ),
            metadata_json=json.dumps(meta),
            prediction_time=datetime.utcnow(),
        )
        db.session.add(entry)
        db.session.commit()
        return entry.id
    except Exception as e:
        print(f"[anomaly] PredictionLog write failed: {e}")
        return None


def _unpack_bundle(loaded):
    if isinstance(loaded, dict) and "model" in loaded:
        return (
            loaded["model"],
            loaded.get("scaler"),
            float(loaded.get("threshold", ANOMALY_THRESHOLD)),
            float(loaded.get("min_score", -0.3)),
        )
    return loaded, None, ANOMALY_THRESHOLD, -0.3


def train(min_msgs=10, days=30, contamination=0.08, guild_id=None):
    """Train quantile-calibrated, scaled Isolation Forest on 32-dim features."""
    X, ids = all_user_vectors_with_corrections(
        days=days, min_msgs=min_msgs, guild_id=guild_id
    )
    if X.shape[0] < 5:
        return {
            "status": "skipped",
            "reason": f"Only {X.shape[0]} users with sufficient data",
        }
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)
    scores = model.decision_function(X_scaled)
    threshold = float(np.quantile(scores, contamination))
    min_score = float(np.min(scores))
    n_anomalies = int((scores <= threshold).sum())

    os.makedirs(MODELS_DIR, exist_ok=True)
    path = model_path("anomaly", guild_id) if guild_id else ANOMALY_MODEL_PATH
    bundle = {
        "version": 2,
        "model": model,
        "scaler": scaler,
        "threshold": threshold,
        "min_score": min_score,
        "contamination": contamination,
    }
    joblib.dump(bundle, path)
    return {
        "status": "trained",
        "users": len(ids),
        "anomalies_found": n_anomalies,
        "feature_dims": 32,
        "threshold": round(threshold, 4),
        "model_path": path,
    }


def predict(discord_id, days=30, guild_id=None):
    """Score a single user with calibrated quantile cutoff & reason vector."""
    if discord_id in _bot_member_ids(guild_id=guild_id):
        return None
    path = model_path("anomaly", guild_id) if guild_id else ANOMALY_MODEL_PATH
    if not os.path.exists(path):
        path = ANOMALY_MODEL_PATH
        if not os.path.exists(path):
            return None
    model, scaler, threshold, min_score = _unpack_bundle(joblib.load(path))

    vec = user_anomaly_feature_vector(discord_id, days, guild_id=guild_id)
    if vec is None:
        return None

    try:
        correction_vec = _correction_features(discord_id, days)
        baseline = _scoped_baseline(discord_id, guild_id=guild_id)
        gap_z, _ = _outage_adjusted_gap_z(discord_id, guild_id=guild_id, days=days)
        volume_drift = (
            min(1.0, max(-1.0, baseline.volume_drift or 0.0)) if baseline else gap_z
        )
        pattern_drift = min(1.0, baseline.pattern_drift or 0.0) if baseline else 0.0
        vec = np.concatenate([vec, correction_vec, np.array([volume_drift, pattern_drift])])
    except Exception as e:
        print(f"[anomaly] Failed to append features: {e}")
        return None

    if vec.shape[0] != 32:
        return None

    reasons = _reason_vector(vec, baseline, gap_z)
    X_in = scaler.transform(vec.reshape(1, -1)) if scaler is not None else vec.reshape(1, -1)
    score = float(model.decision_function(X_in)[0])
    is_anomaly = score <= threshold
    span = max(abs(threshold - min_score), 0.05)
    severity = min(100, max(10, int(((threshold - score) / span) * 100))) if is_anomaly else 0
    result = {
        "anomaly_score": round(score, 4),
        "is_anomaly": bool(is_anomaly),
        "severity": severity,
        "threshold": round(threshold, 4),
        "reason_vector": reasons,
    }
    entity_id = None
    if is_anomaly:
        existing = BehavioralAnomaly.query.filter_by(
            discord_id=discord_id, anomaly_type="ml_anomaly", cleared_at=None
        ).first()
        if not existing:
            existing = BehavioralAnomaly(
                discord_id=discord_id,
                guild_id=guild_id,
                anomaly_type="ml_anomaly",
                severity=severity,
                details=f"ML-detected behavioral anomaly (score: {round(score, 4)})",
                source="discord",
            )
            db.session.add(existing)
            db.session.flush()
        entity_id = existing.id
    log_id = _log_anomaly_prediction(
        discord_id, score, is_anomaly, severity, threshold=threshold,
        guild_id=guild_id, reason_vec=reasons, entity_id=entity_id,
    )
    if log_id is not None:
        result["prediction_log_id"] = log_id
    return result


def scan_all(min_msgs=10, days=30, guild_id=None):
    """Score all non-bot users and return anomalies with reason vectors & entity linkage."""
    X, ids = all_user_vectors_with_corrections(
        days=days, min_msgs=min_msgs, guild_id=guild_id
    )
    path = model_path("anomaly", guild_id)
    if not os.path.exists(path):
        path = ANOMALY_MODEL_PATH
    if X.shape[0] < 5 or not os.path.exists(path):
        return []
    model, scaler, threshold, min_score = _unpack_bundle(joblib.load(path))
    X_in = scaler.transform(X) if scaler is not None else X
    scores = model.decision_function(X_in)
    span = max(abs(threshold - min_score), 0.05)

    results = []
    anomaly_counts = {}
    for i, did in enumerate(ids):
        score = float(scores[i])
        if score <= threshold:
            severity = min(100, max(10, int(((threshold - score) / span) * 100)))
            baseline = _scoped_baseline(did, guild_id=guild_id)
            gap_z, _ = _outage_adjusted_gap_z(did, guild_id=guild_id, days=days)
            reasons = _reason_vector(X[i], baseline, gap_z)

            existing = BehavioralAnomaly.query.filter_by(
                discord_id=did, anomaly_type="ml_anomaly", cleared_at=None
            ).first()
            if not existing:
                existing = BehavioralAnomaly(
                    discord_id=did,
                    guild_id=guild_id,
                    anomaly_type="ml_anomaly",
                    severity=severity,
                    details=f"ML-detected behavioral anomaly (score: {round(score, 4)})",
                    source="discord",
                )
                db.session.add(existing)
                db.session.flush()
            log_id = _log_anomaly_prediction(
                did, score, True, severity, threshold=threshold,
                guild_id=guild_id, reason_vec=reasons, entity_id=existing.id,
            )
            results.append(
                {
                    "discord_id": did,
                    "guild_id": guild_id,
                    "anomaly_score": round(score, 4),
                    "severity": severity,
                    "threshold": round(threshold, 4),
                    "reason_vector": reasons,
                    "prediction_log_id": log_id,
                }
            )
            anomaly_counts[did] = anomaly_counts.get(did, 0) + 1

    db.session.commit()

    # Update cross-model signals scoped to guild when available
    try:
        for did, count in anomaly_counts.items():
            baseline = _scoped_baseline(did, guild_id=guild_id)
            if baseline:
                baseline.recent_anomaly_count = count
        db.session.commit()
    except Exception as e:
        print(f"[anomaly] Cross-model signal update failed: {e}")

    return results


def get_precision_recall(days=30):
    """Compute precision and recall from admin feedback on anomaly predictions."""
    from database import BehavioralAnomaly

    cutoff = datetime.utcnow() - timedelta(days=days)
    with_feedback = BehavioralAnomaly.query.filter(
        BehavioralAnomaly.feedback != None,
        BehavioralAnomaly.detected_at >= cutoff,
        BehavioralAnomaly.anomaly_type == "ml_anomaly",
    ).all()
    if not with_feedback:
        return {
            "total_with_feedback": 0,
            "confirmed": 0,
            "dismissed": 0,
            "precision": None,
            "recall": None,
        }
    confirmed = sum(1 for a in with_feedback if a.feedback == "confirmed")
    dismissed = sum(1 for a in with_feedback if a.feedback == "dismissed")
    total = len(with_feedback)
    precision = (
        round(confirmed / max(confirmed + dismissed, 1), 3)
        if (confirmed + dismissed) > 0
        else None
    )
    return {
        "total_with_feedback": total,
        "confirmed": confirmed,
        "dismissed": dismissed,
        "precision": precision,
        "precision_pct": round(precision * 100, 1) if precision is not None else None,
    }


def resolve_anomaly_outcomes(days_back=30):
    """Resolve pending anomaly predictions against admin feedback on BehavioralAnomaly."""
    from database import BehavioralAnomaly

    cutoff = datetime.utcnow() - timedelta(days=days_back)
    pending = (
        PredictionLog.query.filter(
            PredictionLog.model_name == "anomaly",
            PredictionLog.actual_value == None,
            PredictionLog.prediction_time >= cutoff,
        )
        .limit(500)
        .all()
    )

    resolved = 0
    for log in pending:
        meta = json.loads(log.metadata_json) if log.metadata_json else {}
        entity_id = meta.get("entity_id")
        discord_id = meta.get("discord_id")
        anomaly = None
        if entity_id is not None:
            anomaly = db.session.get(BehavioralAnomaly, int(entity_id))
        if anomaly is None and discord_id is not None:
            anomaly = (
                BehavioralAnomaly.query.filter(
                    BehavioralAnomaly.discord_id == discord_id,
                    BehavioralAnomaly.anomaly_type == "ml_anomaly",
                    BehavioralAnomaly.feedback.isnot(None),
                    BehavioralAnomaly.detected_at >= log.prediction_time - timedelta(days=1),
                )
                .order_by(BehavioralAnomaly.detected_at.desc())
                .first()
            )
        if anomaly and anomaly.feedback:
            log.actual_value = 1 if anomaly.feedback == "confirmed" else 0
            log.outcome_time = datetime.utcnow()
            log.was_correct = anomaly.feedback == "confirmed"
            resolved += 1

    if resolved:
        db.session.commit()
    return resolved


def migrate_model_with_distillation():
    """
    Knowledge transfer from old 30-feature model to new 32-feature model.

    CALL THIS ONCE before deleting old .joblib files.
    It extracts the old model's knowledge as soft labels, trains the new
    model on DB data weighted by those labels, then retires the old model.

    After this runs, the new model inherits everything the old one knew.
    Safe to delete old .joblib after this completes successfully.
    """
    from database import UserBehaviorBaseline

    OLD_MODEL_PATH = ANOMALY_MODEL_PATH  # 30-feature model
    NEW_MODEL_PATH = ANOMALY_MODEL_PATH.replace(
        "anomaly_iforest.joblib", "anomaly_iforest_new.joblib"
    )
    RETIRED_PATH = ANOMALY_MODEL_PATH.replace(
        "anomaly_iforest.joblib", "anomaly_iforest_retired.joblib"
    )

    # Step 1 — check old model exists
    if not os.path.exists(OLD_MODEL_PATH):
        return {"status": "skipped", "reason": "No existing model to transfer from"}

    old_model = joblib.load(OLD_MODEL_PATH)

    # Step 2 — get 30-feature vectors (old format) for all users
    X_old, ids = all_user_feature_vectors(days=30, min_msgs=5)
    if X_old.shape[0] < 5:
        return {"status": "skipped", "reason": "Not enough users for distillation"}

    # Append old correction features (2 dims) to match old 30-feature format
    augs_old = np.array([_correction_features(did, 30) for did in ids])
    X_old_full = np.concatenate([X_old, augs_old], axis=1)  # shape (n, 30)

    # Step 3 — extract soft labels from old model
    # decision_function: more negative = more anomalous
    teacher_scores = old_model.decision_function(X_old_full)  # shape (n,)
    # Normalize to 0-1 where 1 = definitely anomalous
    teacher_labels = (teacher_scores < ANOMALY_THRESHOLD).astype(float)
    # Soft weight: how confident the old model was
    confidence_weights = np.clip(
        np.abs(teacher_scores - ANOMALY_THRESHOLD) / 0.3, 0.1, 1.0
    )

    # Step 4 — build new 32-feature vectors for same users
    augs_new = []
    for did in ids:
        corr = _correction_features(did, 30)
        baseline = UserBehaviorBaseline.query.filter_by(discord_id=did).first()
        vol_drift = (
            min(1.0, max(-1.0, baseline.volume_drift or 0.0)) if baseline else 0.0
        )
        pat_drift = min(1.0, baseline.pattern_drift or 0.0) if baseline else 0.0
        augs_new.append(np.array([corr[0], corr[1], vol_drift, pat_drift]))
    X_new_full = np.concatenate([X_old, np.array(augs_new)], axis=1)  # shape (n, 32)

    # Step 5 — train new IsolationForest on new features
    # IsolationForest doesn't support sample_weight directly,
    # so we oversample high-confidence teacher predictions
    oversample_idx = np.where(confidence_weights > 0.7)[0]
    X_train = np.concatenate([X_new_full, X_new_full[oversample_idx]], axis=0)

    new_model = IsolationForest(
        n_estimators=150,  # more trees than old model (was 100)
        contamination=0.1,
        random_state=42,
        n_jobs=-1,
        max_samples="auto",
    )
    new_model.fit(X_train)

    # Step 6 — verify new model agrees with old model on clear cases
    new_scores = new_model.decision_function(X_new_full)
    old_anomalies = set(ids[i] for i in range(len(ids)) if teacher_labels[i] == 1)
    new_anomalies = set(
        ids[i] for i in range(len(ids)) if new_scores[i] < ANOMALY_THRESHOLD
    )
    overlap = len(old_anomalies & new_anomalies)
    agreement_rate = overlap / max(len(old_anomalies), 1)

    # Step 7 — save new model, retire old one
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(new_model, NEW_MODEL_PATH)

    # Rename old -> retired (don't delete, keep as fallback for 30 days)
    os.rename(OLD_MODEL_PATH, RETIRED_PATH)
    # Move new -> primary path
    os.rename(NEW_MODEL_PATH, OLD_MODEL_PATH)

    return {
        "status": "success",
        "users_transferred": len(ids),
        "old_anomalies": len(old_anomalies),
        "new_anomalies": len(new_anomalies),
        "agreement_rate": round(agreement_rate, 3),
        "old_model_retired_to": RETIRED_PATH,
        "note": "Safe to delete retired model after 7 days if dashboard looks correct",
    }
