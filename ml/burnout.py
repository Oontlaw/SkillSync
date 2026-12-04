"""
Burnout Detection — Weighted Signal Scoring
Replaces IsolationForest (invalid for small staff counts <50).
Uses deterministic weighted signals that are explainable and stable.
Signals grow in accuracy as UserBehaviorBaseline accumulates data.
"""

import json
import math
import os
from datetime import datetime, timedelta

import numpy as np

from database import (
    BehaviorMetricDaily,
    GuildMember,
    GuildMetricsDaily,
    PredictionLog,
    UserBehaviorState,
    db,
)
from ml.features import guild_calendar_series

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
BURNOUT_MODEL_PATH = os.path.join(MODELS_DIR, "burnout_iforest.joblib")
BURNOUT_THRESHOLD = 0.0  # kept for compatibility

# Signal weights — must sum to 1.0
SIGNAL_WEIGHTS = {
    "anomaly_freq": 0.25,  # most important — ML-detected anomalies
    "volume_drop": 0.20,  # sudden drop in activity vs baseline
    "reversal_rate": 0.15,  # erroneous moderation actions
    "voice_creep": 0.10,  # unusual voice channel hours
    "off_hours_spike": 0.10,  # activity shifting to off-hours vs baseline
    "pattern_drift": 0.10,  # behavioral pattern changed vs long-term
    "correction_rate": 0.10,  # admins frequently correcting this person
}

BURNOUT_FLAG_THRESHOLD = 0.40  # score >= 0.40 = flagged
BURNOUT_DISMISS_COOLDOWN_DAYS = 7
BURNOUT_CONFIRM_RETAIN_DAYS = 7
BURNOUT_REACTIVATION_DELTA = 15


def _parse_signals(raw_signals):
    if not raw_signals:
        return []
    try:
        parsed = json.loads(raw_signals)
        if isinstance(parsed, list):
            return [str(s) for s in parsed]
    except Exception:
        pass
    return [s.strip().strip('"[] ') for s in raw_signals.split(",") if s.strip()]


_SIGNAL_KEY_ALIAS = {
    "frequent_anomalies": "anomaly_freq",
    "volume_volatility": "volume_drop",
    "increasing_reversals": "reversal_rate",
    "voice_creep": "voice_creep",
    "off_hours_pattern": "off_hours_spike",
    "pattern_drift": "pattern_drift",
    "frequent_corrections": "correction_rate",
}


def _effective_signal_weights(days=365):
    """Adjust signal weights using confirmed/dismissed feedback with 180d half-life."""
    from database import BurnoutRisk

    weights = SIGNAL_WEIGHTS.copy()
    now = datetime.utcnow()
    cutoff = now - timedelta(days=days)
    reviewed = BurnoutRisk.query.filter(
        BurnoutRisk.feedback.in_(("confirmed", "dismissed")),
        BurnoutRisk.feedback_at != None,
        BurnoutRisk.feedback_at >= cutoff,
    ).all()

    signal_feedback = {signal: {"confirmed": 0.0, "dismissed": 0.0} for signal in weights}
    for risk in reviewed:
        age_days = max(0.0, (now - risk.feedback_at).total_seconds() / 86400.0)
        decay = math.exp(-math.log(2.0) * age_days / 180.0)
        for raw_sig in _parse_signals(risk.signals):
            key = _SIGNAL_KEY_ALIAS.get(raw_sig, raw_sig)
            if key in signal_feedback:
                signal_feedback[key][risk.feedback] += decay

    for signal, counts in signal_feedback.items():
        total = counts["confirmed"] + counts["dismissed"]
        if total < 1.5:
            continue
        confidence = (counts["confirmed"] - counts["dismissed"]) / total
        weights[signal] = max(0.02, weights[signal] * (1 + confidence * 0.35))

    total_weight = sum(weights.values()) or 1.0
    return {signal: weight / total_weight for signal, weight in weights.items()}


def _correction_rate(worker_id, days=30):
    """Return correction frequency as a burnout signal."""
    from database import AdminCorrection, ScoreLog

    cutoff = datetime.utcnow() - timedelta(days=days)
    corr_count = AdminCorrection.query.filter(
        AdminCorrection.worker_id == worker_id, AdminCorrection.created_at >= cutoff
    ).count()
    action_count = ScoreLog.query.filter(
        ScoreLog.worker_id == worker_id, ScoreLog.created_at >= cutoff
    ).count()
    return min(1.0, corr_count / max(action_count, 1))


def _compute_signal_scores(discord_id, worker_id, days=30):
    """Compute all 7 signal scores for a staff member.
    Returns dict of signal_name -> float (0.0-1.0) and list of triggered signals."""
    from database import (
        BehavioralAnomaly,
        MessageRecord,
        ScoreLog,
        UserBehaviorBaseline,
        VoiceActivity,
    )

    cutoff = datetime.utcnow() - timedelta(days=days)
    signals = {}
    triggered = []

    # 1. anomaly_freq — how many ML anomalies in last 30d
    anomalies = BehavioralAnomaly.query.filter(
        BehavioralAnomaly.discord_id == discord_id,
        BehavioralAnomaly.detected_at >= cutoff,
        BehavioralAnomaly.anomaly_type == "ml_anomaly",
        db.or_(
            BehavioralAnomaly.feedback == None,
            BehavioralAnomaly.feedback != "dismissed",
        ),
    ).all()
    anomaly_weighted_count = sum(
        1.0 if anomaly.feedback == "confirmed" else 0.5 for anomaly in anomalies
    )
    signals["anomaly_freq"] = min(1.0, anomaly_weighted_count / 5.0)
    if signals["anomaly_freq"] >= 0.4:
        triggered.append("frequent_anomalies")

    # 2. volume_drop — active-day & guild-macro normalized via BehaviorMetricDaily + GuildMetricsDaily
    baseline = (
        UserBehaviorBaseline.query.filter_by(discord_id=discord_id)
        .order_by(UserBehaviorBaseline.updated_at.desc())
        .first()
    )
    target_gid = baseline.guild_id if baseline else None
    today = datetime.utcnow().date()
    cutoff_date = today - timedelta(days=days)
    bmd_q = BehaviorMetricDaily.query.filter(
        BehaviorMetricDaily.user_id == discord_id,
        BehaviorMetricDaily.date >= cutoff_date,
    )
    if target_gid:
        bmd_q = bmd_q.filter(BehaviorMetricDaily.guild_id == target_gid)
    bmd_rows = bmd_q.order_by(BehaviorMetricDaily.date.desc()).all()

    state_q = UserBehaviorState.query.filter_by(discord_id=discord_id)
    if target_gid:
        state_q = state_q.filter_by(guild_id=target_gid)
    user_state = state_q.order_by(UserBehaviorState.lifetime_messages.desc()).first()
    base_active_mean = (
        float(baseline.mean_daily_msgs_90d)
        if baseline and baseline.mean_daily_msgs_90d
        else (float(user_state.mean_daily_messages) if user_state and user_state.mean_daily_messages else 0.0)
    )

    if base_active_mean > 0:
        active_day_counts = [float(r.messages) for r in bmd_rows if (r.messages or 0) > 0]
        if active_day_counts:
            recent_active_daily = float(np.mean(active_day_counts))
        else:
            raw_days = (
                db.session.query(
                    db.func.date(MessageRecord.created_at),
                    db.func.count(MessageRecord.id),
                )
                .filter(MessageRecord.discord_id == discord_id, MessageRecord.created_at >= cutoff)
                .group_by(db.func.date(MessageRecord.created_at))
                .all()
            )
            recent_active_daily = float(np.mean([cnt for _, cnt in raw_days])) if raw_days else 0.0

        # Adjust expected baseline by guild-macro shift so server-wide drops do not flag everyone
        macro_ratio = 1.0
        if target_gid:
            g_series = [r for r in guild_calendar_series(target_gid, days=90, include_today=False) if not r["is_gap_day"]]
            if len(g_series) >= 14:
                recent_g = [r["messages"] for r in g_series if r["date"] >= cutoff_date]
                all_g = [r["messages"] for r in g_series]
                if recent_g and np.mean(all_g) > 0:
                    macro_ratio = max(0.25, min(2.0, float(np.mean(recent_g) / np.mean(all_g))))

        expected_daily = base_active_mean * macro_ratio
        drop_ratio = 1.0 - (recent_active_daily / max(expected_daily, 0.1))
        signals["volume_drop"] = max(0.0, min(1.0, drop_ratio))
        if signals["volume_drop"] >= 0.4:
            triggered.append("volume_volatility")
    else:
        signals["volume_drop"] = 0.0

    # 3. reversal_rate — match reversal / reversed / wrongful moderation logs
    reversals = ScoreLog.query.filter(
        ScoreLog.worker_id == worker_id,
        ScoreLog.change < 0,
        db.or_(
            ScoreLog.reason.ilike("%reversal%"),
            ScoreLog.reason.ilike("%reversed%"),
            ScoreLog.reason.ilike("%wrongful%"),
        ),
        ScoreLog.created_at >= cutoff,
    ).count()
    total_actions = ScoreLog.query.filter(
        ScoreLog.worker_id == worker_id,
        ScoreLog.source == "discord",
        ScoreLog.created_at >= cutoff,
    ).count()
    signals["reversal_rate"] = min(1.0, reversals / max(total_actions, 1) * 5)
    if signals["reversal_rate"] >= 0.4:
        triggered.append("increasing_reversals")

    # 4. voice_creep — compare against both session length and lifetime daily voice norm
    voice_sessions = (
        VoiceActivity.query.filter(
            VoiceActivity.discord_id == discord_id,
            VoiceActivity.created_at >= cutoff,
        )
        .with_entities(VoiceActivity.duration_seconds)
        .all()
    )
    if voice_sessions:
        avg_duration = float(np.mean([v[0] for v in voice_sessions if v[0]]))
        dur_ratio = avg_duration / 14400.0
        bmd_vh = [float(r.voice_hours or 0.0) for r in bmd_rows if (r.voice_hours or 0.0) > 0]
        life_vh = (
            float(user_state.lifetime_voice_hours or 0.0) / max(user_state.n_days, 1)
            if user_state and user_state.n_days > 0
            else 0.0
        )
        rel_ratio = ((float(np.mean(bmd_vh)) / max(life_vh, 0.25)) - 1.0) / 2.0 if bmd_vh and life_vh > 0 else 0.0
        signals["voice_creep"] = max(0.0, min(1.0, max(dur_ratio, rel_ratio)))
    else:
        signals["voice_creep"] = 0.0
    if signals["voice_creep"] >= 0.5:
        triggered.append("voice_creep")

    # 5. off_hours_spike — activity drifting to off-hours vs baseline
    if baseline and baseline.off_hours_ratio_90d is not None:
        total_recent = MessageRecord.query.filter(
            MessageRecord.discord_id == discord_id,
            MessageRecord.created_at >= cutoff,
        ).count()
        off_recent = MessageRecord.query.filter(
            MessageRecord.discord_id == discord_id,
            MessageRecord.created_at >= cutoff,
            MessageRecord.hour_of_day != None,
            ~MessageRecord.hour_of_day.between(9, 16),
        ).count()
        current_off_ratio = off_recent / max(total_recent, 1) if total_recent > 0 else float(baseline.off_hours_ratio_7d or 0.0)
        spike = current_off_ratio - baseline.off_hours_ratio_90d
        signals["off_hours_spike"] = max(0.0, min(1.0, spike * 3))
    else:
        signals["off_hours_spike"] = 0.0
    if signals["off_hours_spike"] >= 0.4:
        triggered.append("off_hours_pattern")

    # 6. pattern_drift — combine baseline cosine drift + BehaviorMetricDaily rhythm/cadence signals
    rhythm_drift = 0.0
    for r in bmd_rows:
        if r.extra:
            try:
                ex = json.loads(r.extra) if isinstance(r.extra, str) else r.extra
                sim = ex.get("rhythm_similarity_recent_vs_prior") if isinstance(ex, dict) else None
                if sim is not None:
                    rhythm_drift = max(0.0, 1.0 - float(sim))
                    break
            except (TypeError, ValueError):
                pass
    base_pat = float(baseline.pattern_drift or 0.0) if baseline else 0.0
    signals["pattern_drift"] = min(1.0, max(base_pat, rhythm_drift))
    if signals["pattern_drift"] >= 0.3:
        triggered.append("pattern_drift")

    # 7. correction_rate — admin keeps fixing this person's scores
    signals["correction_rate"] = _correction_rate(worker_id, days)
    if signals["correction_rate"] >= 0.3:
        triggered.append("frequent_corrections")

    return signals, triggered


def _compute_burnout_score(signal_scores, weights=None):
    """Weighted sum of signal scores -> burnout score 0.0-1.0."""
    weights = weights or _effective_signal_weights()
    total = 0.0
    for signal, weight in weights.items():
        total += float(signal_scores.get(signal, 0.0)) * weight
    return round(total, 4)


def _log_burnout_prediction(
    discord_id, worker_id, raw_score, burnout_score, is_flagged, signals
):
    try:
        entry = PredictionLog(
            model_name="burnout",
            prediction_value=float(burnout_score),
            confidence=float(burnout_score),
            metadata_json=json.dumps(
                {
                    "discord_id": discord_id,
                    "worker_id": worker_id,
                    "is_flagged": is_flagged,
                    "raw_score": round(raw_score, 4),
                    "signals": signals,
                    "threshold": BURNOUT_FLAG_THRESHOLD,
                    "method": "weighted_signal_scoring",
                }
            ),
            prediction_time=datetime.utcnow(),
        )
        db.session.add(entry)
        db.session.commit()
    except Exception as e:
        print(f"[burnout] PredictionLog write failed: {e}")


def train(contamination=0.1, days=30):
    """No-op for weighted scoring — kept for API compatibility.
    Returns status indicating weighted scoring is active."""
    return {
        "status": "weighted_scoring_active",
        "method": "deterministic_weighted_signals",
        "note": "IsolationForest replaced — no training needed for weighted scoring",
        "threshold": BURNOUT_FLAG_THRESHOLD,
        "signals": list(SIGNAL_WEIGHTS.keys()),
        "effective_weights": _effective_signal_weights(),
    }


def score_worker(discord_id, days=30, guild_id=None):
    """Score a single worker for burnout risk using weighted signals."""
    from database import BurnoutRisk
    from database import Worker as WorkerModel

    worker = WorkerModel.query.filter_by(discord_id=discord_id).first()
    if not worker:
        return None

    signal_scores, triggered = _compute_signal_scores(discord_id, worker.id, days)
    effective_weights = _effective_signal_weights()
    burnout_score_float = _compute_burnout_score(signal_scores, effective_weights)
    burnout_score_int = int(burnout_score_float * 100)
    is_flagged = burnout_score_float >= BURNOUT_FLAG_THRESHOLD
    suppressed = False
    existing = BurnoutRisk.query.filter_by(discord_id=discord_id).first()
    if is_flagged and existing and existing.feedback == "dismissed":
        cooldown_until = (
            existing.feedback_at + timedelta(days=BURNOUT_DISMISS_COOLDOWN_DAYS)
            if existing.feedback_at
            else None
        )
        cooldown_active = cooldown_until and datetime.utcnow() < cooldown_until
        score_reactivated = burnout_score_int >= (
            float(existing.score or 0) + BURNOUT_REACTIVATION_DELTA
        )
        if cooldown_active and not score_reactivated:
            is_flagged = False
            suppressed = True

    result = {
        "burnout_score": burnout_score_int,
        "burnout_score_float": burnout_score_float,
        "is_flagged": is_flagged,
        "suppressed": suppressed,
        "raw_anomaly_score": burnout_score_float,
        "signals": triggered,
        "signal_scores": signal_scores,
        "effective_weights": effective_weights,
        "threshold": BURNOUT_FLAG_THRESHOLD,
        "method": "weighted_signal_scoring",
    }

    _log_burnout_prediction(
        discord_id=discord_id,
        worker_id=worker.id,
        raw_score=burnout_score_float,
        burnout_score=burnout_score_int,
        is_flagged=is_flagged,
        signals=triggered,
    )

    if is_flagged:
        signals_str = json.dumps(triggered)
        if existing:
            if (
                existing.feedback == "confirmed"
                and existing.feedback_at
                and existing.feedback_at
                < datetime.utcnow() - timedelta(days=BURNOUT_CONFIRM_RETAIN_DAYS)
            ):
                existing.feedback = None
                existing.feedback_at = None
            existing.score = float(burnout_score_int)
            existing.name = worker.name
            existing.signals = signals_str
            existing.anomaly_freq = float(signal_scores.get("anomaly_freq", 0.0))
            existing.volume_volatility = float(signal_scores.get("volume_drop", 0.0))
            existing.reversal_rate = float(signal_scores.get("reversal_rate", 0.0))
            existing.voice_creep = float(signal_scores.get("voice_creep", 0.0))
            existing.detected_at = datetime.utcnow()
            if existing.feedback == "dismissed":
                existing.feedback = None
                existing.feedback_at = None
        else:
            db.session.add(
                BurnoutRisk(
                    worker_id=worker.id,
                    discord_id=discord_id,
                    guild_id=guild_id,
                    name=worker.name,
                    score=float(burnout_score_int),
                    anomaly_freq=float(signal_scores.get("anomaly_freq", 0.0)),
                    volume_volatility=float(signal_scores.get("volume_drop", 0.0)),
                    reversal_rate=float(signal_scores.get("reversal_rate", 0.0)),
                    voice_creep=float(signal_scores.get("voice_creep", 0.0)),
                    signals=signals_str,
                    detected_at=datetime.utcnow(),
                )
            )
        db.session.commit()

        # Slack notification for flagged workers (fire-and-forget)
        try:
            from database import WorkerIdentity
            from services.slack import notify_burnout_flagged

            ident = WorkerIdentity.query.filter_by(discord_id=discord_id).first()
            if ident and ident.worker_id:
                notify_burnout_flagged(
                    worker_name=worker.name,
                    burnout_score=burnout_score_int,
                    signals=triggered,
                    worker_id=ident.worker_id,
                )
        except Exception:
            pass
    elif existing:
        existing.score = float(burnout_score_int)
        existing.name = worker.name
        existing.signals = json.dumps(triggered)
        existing.anomaly_freq = float(signal_scores.get("anomaly_freq", 0.0))
        existing.volume_volatility = float(signal_scores.get("volume_drop", 0.0))
        existing.reversal_rate = float(signal_scores.get("reversal_rate", 0.0))
        existing.voice_creep = float(signal_scores.get("voice_creep", 0.0))
        existing.detected_at = datetime.utcnow()
        db.session.commit()

    # Update cross-model signal in UserBehaviorBaseline
    try:
        from database import UserBehaviorBaseline

        baseline = UserBehaviorBaseline.query.filter_by(discord_id=discord_id).first()
        if baseline:
            baseline.recent_burnout_score = float(burnout_score_float)
            db.session.commit()
    except Exception:
        pass

    return result


def scan_all(days=30):
    """Score ALL non-bot staff members and return flagged workers with full signal data."""
    from database import Worker as WorkerModel

    bot_ids = {
        m
        for (m,) in db.session.query(GuildMember.member_id)
        .filter(GuildMember.is_bot.is_(True))
        .all()
    }
    workers = WorkerModel.query.filter(WorkerModel.discord_id != None).all()
    results = []
    for w in workers:
        if w.discord_id in bot_ids:
            continue
        try:
            result = score_worker(w.discord_id, days=days)
            if result and result["is_flagged"]:
                results.append(
                    {
                        "worker_id": w.id,
                        "discord_id": w.discord_id,
                        "name": w.name,
                        "burnout_score": result["burnout_score"],
                        "raw_score": result["burnout_score_float"],
                        "signals": result["signals"],
                        "signal_scores": result["signal_scores"],
                    }
                )
        except Exception as e:
            print(f"[burnout] scan_all error for {w.name}: {e}")
    return results


def get_precision_recall(days=30):
    from database import BurnoutRisk

    cutoff = datetime.utcnow() - timedelta(days=days)
    with_feedback = BurnoutRisk.query.filter(
        BurnoutRisk.feedback != None,
        BurnoutRisk.detected_at >= cutoff,
    ).all()
    if not with_feedback:
        return {
            "total_with_feedback": 0,
            "confirmed": 0,
            "dismissed": 0,
            "precision": None,
        }
    confirmed = sum(1 for b in with_feedback if b.feedback == "confirmed")
    dismissed = sum(1 for b in with_feedback if b.feedback == "dismissed")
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
        "method": "weighted_signal_scoring",
    }


def resolve_burnout_outcomes(days_back=30):
    """Resolve pending burnout predictions against admin feedback on BurnoutRisk."""
    from database import BurnoutRisk

    cutoff = datetime.utcnow() - timedelta(days=days_back)
    pending = (
        PredictionLog.query.filter(
            PredictionLog.model_name == "burnout",
            PredictionLog.actual_value == None,
            PredictionLog.prediction_time >= cutoff,
        )
        .limit(500)
        .all()
    )
    resolved = 0
    for log in pending:
        meta = json.loads(log.metadata_json) if log.metadata_json else {}
        discord_id = meta.get("discord_id")
        if not discord_id:
            continue
        burnout = BurnoutRisk.query.filter_by(discord_id=discord_id).first()
        if burnout and burnout.feedback:
            log.actual_value = 1 if burnout.feedback == "confirmed" else 0
            log.outcome_time = datetime.utcnow()
            log.was_correct = (
                burnout.feedback == "confirmed" and meta.get("is_flagged")
            ) or (burnout.feedback == "dismissed" and not meta.get("is_flagged"))
            resolved += 1
    if resolved:
        db.session.commit()
    return resolved
