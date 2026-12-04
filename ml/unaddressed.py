"""Unaddressed-ping risk model.

Predicts at send time whether a directed 1:1 ping will end up
unaddressed-after-return. Features use strictly prior chronological
counters plus pingee/pair lifetime priors (`UserBehaviorState`, `PairLifetime`)
and fields from the message itself, evaluated via chronological TimeSeriesSplit.
"""

import json
import math
import os
from collections import defaultdict
from datetime import datetime, timedelta

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from database import (
    GuildMember,
    PairLifetime,
    PingEvent,
    PredictionLog,
    UserBehaviorState,
    db,
)
from lifetime.privacy import excluded_members

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
RISK_MODEL_PATH = os.path.join(MODELS_DIR, "unaddressed_risk.joblib")
MODEL_VERSION = 2
TRAIN_WINDOW_DAYS = 180
MIN_POSITIVES = 5

FEATURE_NAMES = [
    "pinger_prior_unaddressed_rate",  # cumulative, strictly before this ping
    "pinger_prior_count",
    "pair_prior_count",
    "pair_prior_unaddressed_rate",
    "pair_gap_minutes",               # minutes since the pair's previous ping (capped)
    "hour_of_day",
    "requires_response",
    "is_reply",
    "pair_lifetime_ewma_unaddressed",
    "pingee_lifetime_log_msgs",
]


def _build_training_data(days=TRAIN_WINDOW_DAYS):
    """Chronological walk over resolved non-bot pings. Returns X, y, n_pos."""
    cutoff = datetime.utcnow() - timedelta(days=days)
    bots = {
        (g, m)
        for g, m in db.session.query(GuildMember.guild_id, GuildMember.member_id)
        .filter(GuildMember.is_bot.is_(True))
        .all()
    }
    excluded = excluded_members()
    pings = (
        PingEvent.query.filter(
            PingEvent.created_at >= cutoff,
            PingEvent.addressed.isnot(None),
        )
        .order_by(PingEvent.created_at.asc())
        .all()
    )
    pair_priors = {
        (r.guild_id, r.pinger_id, r.pingee_id): float(r.ewma_unaddressed_rate or 0.0)
        for r in PairLifetime.query.filter(PairLifetime.ewma_unaddressed_rate.isnot(None)).all()
    }
    pingee_states = {
        (s.guild_id, s.discord_id): math.log1p(s.mean_daily_messages or 0.0)
        for s in UserBehaviorState.query.all()
    }

    pinger_stats = defaultdict(lambda: [0, 0])   # pinger -> [resolved, unaddressed]
    pair_stats = defaultdict(lambda: [0, 0])     # (guild, a, b) -> [resolved, unaddressed]
    pair_last = {}                               # (guild, a, b) -> last created_at

    X, y = [], []
    for p in pings:
        k_pinger = (p.guild_id, p.pinger_id)
        k_pingee = (p.guild_id, p.pingee_id)
        if k_pinger in bots or k_pingee in bots or k_pinger in excluded or k_pingee in excluded:
            continue
        pair = (p.guild_id, min(p.pinger_id, p.pingee_id), max(p.pinger_id, p.pingee_id))
        p_res, p_un = pinger_stats[k_pinger]
        pr_res, pr_un = pair_stats[pair]
        gap_minutes = 0.0
        last = pair_last.get(pair)
        if last is not None:
            gap_minutes = min((p.created_at - last).total_seconds() / 60.0, 60.0 * 24.0)

        X.append([
            (p_un / p_res) if p_res else 0.0,
            p_res,
            pr_res,
            (pr_un / pr_res) if pr_res else 0.0,
            gap_minutes,
            float(p.created_at.hour),
            1.0 if p.requires_response else 0.0,
            1.0 if (p.ping_type or "") == "reply" else 0.0,
            pair_priors.get((p.guild_id, p.pinger_id, p.pingee_id), 0.0),
            pingee_states.get(k_pingee, 0.0),
        ])
        y.append(0 if p.addressed else 1)

        pinger_stats[k_pinger][0] += 1
        pair_stats[pair][0] += 1
        if p.addressed is False:
            pinger_stats[k_pinger][1] += 1
            pair_stats[pair][1] += 1
        pair_last[pair] = p.created_at

    return np.array(X), np.array(y), int(sum(y))


def train(days=TRAIN_WINDOW_DAYS):
    """Train with chronological TimeSeriesSplit and report honest PR-AUC."""
    X, y, n_pos = _build_training_data(days=days)
    if len(y) < 50 or n_pos < MIN_POSITIVES:
        return {
            "status": "skipped",
            "reason": f"insufficient data: {len(y)} resolved pings, {n_pos} unaddressed",
        }

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=42
            ),
        ),
    ])
    tscv = TimeSeriesSplit(n_splits=5)
    ap_scores = []
    for train_idx, test_idx in tscv.split(X):
        y_tr, y_te = y[train_idx], y[test_idx]
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            continue
        fold_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ])
        fold_pipe.fit(X[train_idx], y_tr)
        probs = fold_pipe.predict_proba(X[test_idx])[:, 1]
        ap_scores.append(float(average_precision_score(y_te, probs)))

    ap = float(np.mean(ap_scores)) if ap_scores else None
    pipe.fit(X, y)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(
        {
            "version": MODEL_VERSION,
            "trained_at": datetime.utcnow().isoformat(),
            "feature_names": FEATURE_NAMES,
            "n_samples": int(len(y)),
            "n_positives": n_pos,
            "cv_average_precision": round(ap, 4) if ap is not None else None,
            "pipeline": pipe,
        },
        RISK_MODEL_PATH,
    )
    return {
        "status": "trained",
        "samples": int(len(y)),
        "positives": n_pos,
        "cv_average_precision": round(ap, 4) if ap is not None else None,
        "n_features": X.shape[1],
    }


def predict(
    guild_id,
    pinger_id,
    pingee_id,
    requires_response=False,
    ping_type="mention",
    at_time=None,
    log_prediction=False,
    message_id=None,
):
    """Predict probability that a directed 1:1 ping goes unaddressed-after-return."""
    if not os.path.exists(RISK_MODEL_PATH):
        return None
    bundle = joblib.load(RISK_MODEL_PATH)
    pipe = bundle.get("pipeline") if isinstance(bundle, dict) else None
    if pipe is None:
        return None

    now = at_time or datetime.utcnow()
    pinger_pings = PingEvent.query.filter(
        PingEvent.guild_id == guild_id,
        PingEvent.pinger_id == pinger_id,
        PingEvent.addressed.isnot(None),
    ).all()
    p_res = len(pinger_pings)
    p_un = sum(1 for p in pinger_pings if p.addressed is False)

    pair_pings = PingEvent.query.filter(
        PingEvent.guild_id == guild_id,
        PingEvent.addressed.isnot(None),
        db.or_(
            db.and_(PingEvent.pinger_id == pinger_id, PingEvent.pingee_id == pingee_id),
            db.and_(PingEvent.pinger_id == pingee_id, PingEvent.pingee_id == pinger_id),
        ),
    ).order_by(PingEvent.created_at.desc()).all()
    pr_res = len(pair_pings)
    pr_un = sum(1 for p in pair_pings if p.addressed is False)
    gap_minutes = (
        min((now - pair_pings[0].created_at).total_seconds() / 60.0, 60.0 * 24.0)
        if pair_pings
        else 0.0
    )

    pair_lt = PairLifetime.query.filter_by(
        guild_id=guild_id, pinger_id=pinger_id, pingee_id=pingee_id
    ).first()
    pingee_st = UserBehaviorState.query.filter_by(
        guild_id=guild_id, discord_id=pingee_id
    ).first()

    vec = [
        (p_un / p_res) if p_res else 0.0,
        float(p_res),
        float(pr_res),
        (pr_un / pr_res) if pr_res else 0.0,
        float(gap_minutes),
        float(now.hour),
        1.0 if requires_response else 0.0,
        1.0 if (ping_type or "") == "reply" else 0.0,
    ]
    n_expected = len(bundle.get("feature_names", FEATURE_NAMES))
    if n_expected >= 10:
        vec.extend([
            float(pair_lt.ewma_unaddressed_rate or 0.0) if pair_lt else 0.0,
            math.log1p(pingee_st.mean_daily_messages or 0.0) if pingee_st else 0.0,
        ])
    prob = float(pipe.predict_proba(np.array([vec], dtype=float))[0][1])

    if log_prediction:
        db.session.add(
            PredictionLog(
                model_name="unaddressed",
                prediction_value=prob,
                confidence=abs(prob - 0.5) * 2.0,
                metadata_json=json.dumps(
                    {
                        "guild_id": guild_id,
                        "pinger_id": pinger_id,
                        "pingee_id": pingee_id,
                        "message_id": message_id,
                    }
                ),
                prediction_time=now,
            )
        )
        db.session.commit()

    return {
        "unaddressed_probability": round(prob, 4),
        "high_risk": prob >= 0.5,
    }


def resolve_unaddressed_outcomes(days_back=30):
    """Resolve logged unaddressed predictions against resolved PingEvents."""
    cutoff = datetime.utcnow() - timedelta(days=days_back)
    pending = PredictionLog.query.filter(
        PredictionLog.model_name == "unaddressed",
        PredictionLog.actual_value.is_(None),
        PredictionLog.prediction_time >= cutoff,
    ).all()
    resolved = 0
    for log in pending:
        meta = json.loads(log.metadata_json) if log.metadata_json else {}
        mid = meta.get("message_id")
        pingee = meta.get("pingee_id")
        if not mid or not pingee:
            continue
        ping = PingEvent.query.filter_by(message_id=mid, pingee_id=pingee).first()
        if ping and ping.addressed is not None:
            actual_un = 1.0 if ping.addressed is False else 0.0
            log.actual_value = actual_un
            log.outcome_time = datetime.utcnow()
            log.was_correct = (float(log.prediction_value or 0.0) >= 0.5) == (actual_un == 1.0)
            resolved += 1
    if resolved:
        db.session.commit()
    return resolved


def get_stats():
    if not os.path.exists(RISK_MODEL_PATH):
        return {"trained": False}
    meta = joblib.load(RISK_MODEL_PATH)
    return {
        "trained": True,
        "version": meta.get("version"),
        "trained_at": meta.get("trained_at"),
        "n_samples": meta.get("n_samples"),
        "n_positives": meta.get("n_positives"),
        "cv_average_precision": meta.get("cv_average_precision"),
        "feature_names": meta.get("feature_names"),
    }
