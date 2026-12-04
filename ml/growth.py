"""
Growth Prediction Module — Lifetime Calendar Series Edition
Trains join/leave regressors per guild over Gap-Padded GuildMetricsDaily
calendar series (never truncated to event-only hours), predicts next-7-day
join/leave totals autoregressively, and detects anomalous growth spikes.
"""

import json
import math
import os
import statistics
from datetime import datetime, timedelta

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ml import model_path
from ml.features import guild_calendar_series

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")


def _build_daily_growth_series(guild_id, days=None):
    """Build daily calendar feature matrix (X, y_join, y_leave, state, series)."""
    series = guild_calendar_series(guild_id, days=days, include_today=False)
    if not series or len(series) < 7:
        return None

    joins = np.array([row["joins"] for row in series], dtype=float)
    leaves = np.array([row["leaves"] for row in series], dtype=float)
    msgs = np.array([row["messages"] for row in series], dtype=float)

    ewma_j = float(joins[0])
    ewma_l = float(leaves[0])
    ewma_m = max(float(msgs[0]), 1.0)
    alpha7 = 1.0 - math.exp(-math.log(2.0) / 7.0)

    X_list = []
    for i, row in enumerate(series):
        dow = row["dow"]
        y_j = float(joins[i - 1]) if i >= 1 else ewma_j
        y_l = float(leaves[i - 1]) if i >= 1 else ewma_l
        avg_m = float(msgs[max(0, i - 7) : i].mean()) if i > 0 else ewma_m
        msg_ratio = math.log1p(avg_m) / max(math.log1p(ewma_m), 1.0)
        X_list.append(
            [
                math.sin(2.0 * math.pi * dow / 7.0),
                math.cos(2.0 * math.pi * dow / 7.0),
                y_j,
                y_l,
                ewma_j,
                ewma_l,
                msg_ratio,
            ]
        )
        ewma_j = (1.0 - alpha7) * ewma_j + alpha7 * float(joins[i])
        ewma_l = (1.0 - alpha7) * ewma_l + alpha7 * float(leaves[i])
        if not row["is_gap_day"]:
            ewma_m = (1.0 - alpha7) * ewma_m + alpha7 * float(msgs[i])

    return {
        "X": np.array(X_list, dtype=float),
        "y_join": joins,
        "y_leave": leaves,
        "series": series,
        "last_state": {
            "yest_join": float(joins[-1]),
            "yest_leave": float(leaves[-1]),
            "ewma_j": ewma_j,
            "ewma_l": ewma_l,
            "ewma_m": ewma_m,
            "avg_m7": float(msgs[-7:].mean()) if len(msgs) >= 7 else float(msgs.mean()),
        },
    }


def _hourly_event_shapes(guild_id, days=90):
    """Hourly join and leave proportions over non-bot events (falls back to uniform)."""
    from database import MemberJoinLeave

    cutoff = datetime.utcnow() - timedelta(days=days)
    rows = (
        MemberJoinLeave.query.filter(
            MemberJoinLeave.guild_id == guild_id,
            MemberJoinLeave.is_bot.is_(False),
            MemberJoinLeave.created_at >= cutoff,
        )
        .with_entities(MemberJoinLeave.event_type, MemberJoinLeave.created_at)
        .all()
    )
    shapes = {}
    for key in ("join", "leave"):
        hist = [0.0] * 24
        for ev_type, ts in rows:
            if ev_type == key and ts is not None:
                hist[ts.hour] += 1.0
        tot = sum(hist)
        shapes[key] = [v / tot for v in hist] if tot > 0 else [1.0 / 24.0] * 24
    return shapes


def train(guild_id, days=None):
    """Train daily join & leave regressor models from lifetime calendar series."""
    data = _build_daily_growth_series(guild_id, days=days)
    if data is None or len(data["y_join"]) < 14:
        n_pts = len(data["y_join"]) if data is not None else 0
        return {
            "status": "skipped",
            "reason": f"Only {n_pts} daily calendar points (need >= 14)",
        }

    X = data["X"]
    shapes = _hourly_event_shapes(guild_id)
    os.makedirs(MODELS_DIR, exist_ok=True)
    results = {}
    for target, y, name in [("join", data["y_join"], "join"), ("leave", data["y_leave"], "leave")]:
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X, y)
        bundle = {
            "version": 2,
            "model": model,
            "hourly_shape": shapes[name],
        }
        joblib.dump(bundle, model_path("growth", guild_id, name))
        score = float(model.score(X, y)) if float(np.var(y)) > 0 else 0.0
        results[name] = {"r2_score": round(score, 3), "samples": len(y)}
    return {"status": "trained", "guild_id": guild_id, **results}


def _log_growth_prediction(guild_id, total_joins, total_leaves, now):
    from database import PredictionLog, db

    target_start = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    target_end = target_start + timedelta(days=7)
    log = PredictionLog(
        model_name="growth",
        prediction_value=float(total_joins - total_leaves),
        features_json=json.dumps(
            {"predicted_joins": int(total_joins), "predicted_leaves": int(total_leaves)}
        ),
        metadata_json=json.dumps(
            {
                "guild_id": guild_id,
                "target_start": target_start.isoformat(),
                "target_end": target_end.isoformat(),
            }
        ),
        prediction_time=now,
    )
    db.session.add(log)
    db.session.commit()


def resolve_outcomes():
    """Resolve matured 7-day growth predictions against non-bot MemberJoinLeave counts."""
    from database import MemberJoinLeave, PredictionLog, db

    now = datetime.utcnow()
    pending = PredictionLog.query.filter(
        PredictionLog.model_name == "growth",
        PredictionLog.actual_value.is_(None),
    ).all()
    resolved = 0
    for log in pending:
        try:
            meta = json.loads(log.metadata_json) if isinstance(log.metadata_json, str) else (log.metadata_json or {})
            gid = meta.get("guild_id")
            t_start = datetime.fromisoformat(meta["target_start"])
            t_end = datetime.fromisoformat(meta["target_end"])
        except Exception:
            continue
        if not gid or t_end > now:
            continue
        events = MemberJoinLeave.query.filter(
            MemberJoinLeave.guild_id == gid,
            MemberJoinLeave.is_bot.is_(False),
            MemberJoinLeave.created_at >= t_start,
            MemberJoinLeave.created_at < t_end,
        ).all()
        joins = sum(1 for e in events if e.event_type == "join")
        leaves = sum(1 for e in events if e.event_type == "leave")
        actual_net = float(joins - leaves)
        log.actual_value = actual_net
        log.outcome_time = now
        log.error_signed = float(log.prediction_value or 0.0) - actual_net
        log.error_magnitude = abs(log.error_signed)
        log.was_correct = log.error_magnitude <= max(abs(actual_net) * 0.25, 3.0)
        resolved += 1
    if resolved:
        db.session.commit()
    return resolved


def predict_next_7d(guild_id, log_prediction=False):
    """Autoregressively predict daily joins/leaves for the next 7 days (168 hours)."""
    from database import MemberJoinLeave

    join_path = model_path("growth", guild_id, "join")
    leave_path = model_path("growth", guild_id, "leave")
    if not os.path.exists(join_path) or not os.path.exists(leave_path):
        return None
    j_loaded = joblib.load(join_path)
    l_loaded = joblib.load(leave_path)
    j_is_v2 = isinstance(j_loaded, dict) and j_loaded.get("version") == 2
    l_is_v2 = isinstance(l_loaded, dict) and l_loaded.get("version") == 2
    join_model = j_loaded["model"] if j_is_v2 else j_loaded
    leave_model = l_loaded["model"] if l_is_v2 else l_loaded
    j_shape = j_loaded.get("hourly_shape", [1.0 / 24.0] * 24) if j_is_v2 else [1.0 / 24.0] * 24
    l_shape = l_loaded.get("hourly_shape", [1.0 / 24.0] * 24) if l_is_v2 else [1.0 / 24.0] * 24

    now = datetime.utcnow()
    lag_cutoff = now - timedelta(hours=24)
    recent_rows = (
        MemberJoinLeave.query.filter(
            MemberJoinLeave.guild_id == guild_id,
            MemberJoinLeave.is_bot.is_(False),
            MemberJoinLeave.created_at >= lag_cutoff,
        )
        .with_entities(MemberJoinLeave.event_type)
        .all()
    )
    lag_joins_24h = sum(1 for r in recent_rows if r.event_type == "join")
    lag_leaves_24h = sum(1 for r in recent_rows if r.event_type == "leave")

    preds = []
    if j_is_v2 and l_is_v2:
        data = _build_daily_growth_series(guild_id, days=None)
        if data is None:
            return None
        st = data["last_state"]
        cur_yj = st["yest_join"]
        cur_yl = st["yest_leave"]
        ewma_j = st["ewma_j"]
        ewma_l = st["ewma_l"]
        msg_ratio = math.log1p(st["avg_m7"]) / max(math.log1p(st["ewma_m"]), 1.0)
        alpha7 = 1.0 - math.exp(-math.log(2.0) / 7.0)

        daily_preds = []
        for day_idx in range(7):
            future_dt = now + timedelta(days=day_idx + 1)
            dow = future_dt.weekday()
            vec = np.array(
                [
                    [
                        math.sin(2.0 * math.pi * dow / 7.0),
                        math.cos(2.0 * math.pi * dow / 7.0),
                        cur_yj,
                        cur_yl,
                        ewma_j,
                        ewma_l,
                        msg_ratio,
                    ]
                ],
                dtype=float,
            )
            dj = max(0, int(round(join_model.predict(vec)[0])))
            dl = max(0, int(round(leave_model.predict(vec)[0])))
            daily_preds.append((dow, dj, dl))
            cur_yj = float(dj)
            cur_yl = float(dl)
            ewma_j = (1.0 - alpha7) * ewma_j + alpha7 * dj
            ewma_l = (1.0 - alpha7) * ewma_l + alpha7 * dl

        for d_idx, (dow, dj, dl) in enumerate(daily_preds):
            for h in range(24):
                pj = int(round(dj * j_shape[h]))
                pl = int(round(dl * l_shape[h]))
                preds.append(
                    {
                        "hour": h,
                        "dow": dow,
                        "offset_hours": d_idx * 24 + h,
                        "predicted_joins": pj,
                        "predicted_leaves": pl,
                    }
                )
        total_joins = sum(x[1] for x in daily_preds)
        total_leaves = sum(x[2] for x in daily_preds)
    else:
        for offset in range(168):
            future_dt = now + timedelta(hours=offset)
            h = future_dt.hour
            dow = future_dt.weekday()
            decay = max(0.0, 1.0 - offset / 24.0)
            vec = np.array(
                [
                    [
                        np.sin(2 * np.pi * h / 24),
                        np.cos(2 * np.pi * h / 24),
                        np.sin(2 * np.pi * dow / 7),
                        np.cos(2 * np.pi * dow / 7),
                        lag_joins_24h * decay,
                        lag_leaves_24h * decay,
                    ]
                ]
            )
            pred_join = max(0, int(round(join_model.predict(vec)[0])))
            pred_leave = max(0, int(round(leave_model.predict(vec)[0])))
            preds.append(
                {
                    "hour": h,
                    "dow": dow,
                    "offset_hours": offset,
                    "predicted_joins": pred_join,
                    "predicted_leaves": pred_leave,
                }
            )
        total_joins = sum(p["predicted_joins"] for p in preds)
        total_leaves = sum(p["predicted_leaves"] for p in preds)

    if log_prediction:
        _log_growth_prediction(guild_id, total_joins, total_leaves, now)

    return {
        "hourly": preds,
        "total_predicted_joins": total_joins,
        "total_predicted_leaves": total_leaves,
        "net_growth": total_joins - total_leaves,
        "lag_joins_used": lag_joins_24h,
        "lag_leaves_used": lag_leaves_24h,
    }


def detect_anomalous_growth(guild_id, days=30, z_threshold=2.5):
    """Detect days with unusually high non-bot join or leave spikes."""
    series = guild_calendar_series(guild_id, days=days, include_today=False)
    if len(series) < 7:
        return []

    join_vals = [row["joins"] for row in series]
    leave_vals = [row["leaves"] for row in series]
    j_mean = statistics.mean(join_vals)
    j_std = max(statistics.stdev(join_vals), 1.0)
    l_mean = statistics.mean(leave_vals)
    l_std = max(statistics.stdev(leave_vals), 1.0)

    anomalies = []
    for row in series:
        reasons = []
        if row["joins"] > j_mean + z_threshold * j_std:
            reasons.append(f"join_spike ({row['joins']} vs avg {j_mean:.1f})")
        if row["leaves"] > l_mean + z_threshold * l_std:
            reasons.append(f"leave_spike ({row['leaves']} vs avg {l_mean:.1f})")
        if reasons:
            anomalies.append(
                {
                    "date": row["date"].isoformat(),
                    "joins": row["joins"],
                    "leaves": row["leaves"],
                    "reasons": reasons,
                }
            )
    return anomalies


def train_all_guilds(days=None):
    """Train growth models for all guilds from full lifetime series."""
    from database import GuildInfo

    guilds = GuildInfo.query.all()
    results = []
    for g in guilds:
        r = train(g.guild_id, days=days)
        results.append({"guild_id": g.guild_id, "name": g.name, **r})
    return results
