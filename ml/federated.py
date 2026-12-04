"""Federated Learning Module — Cross-Guild 7-Day Activity Fade Prediction.

Trains per-guild classifiers on durable weekly BehaviorMetricDaily snapshots
(predicting whether an active member fades >80% in the following 7 days),
aggregates parameters via sqrt-capped FedAvg without sharing raw member rows,
and warm-starts across rounds.
"""

import json
import math
import os
from collections import defaultdict
from datetime import datetime, timedelta

import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from database import BehaviorMetricDaily, GuildMember, MessageRecord, db

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
GLOBAL_MODEL_PATH = os.path.join(MODELS_DIR, "federated_global.joblib")
HISTORY_PATH = os.path.join(MODELS_DIR, "federated_history.json")
CLIENTS_DIR = os.path.join(MODELS_DIR, "federated_clients")

CLIENT_WEIGHT_CAP = 25.0


def _collect_guild_daily_activity(days=None):
    """Gather {(guild_id, user_id): {date: (msgs, pings, off_ratio, cadence_cv)}}
    from BehaviorMetricDaily, falling back to MessageRecord if daily rollups absent.
    """
    bots = {
        (g, m)
        for g, m in db.session.query(GuildMember.guild_id, GuildMember.member_id)
        .filter(GuildMember.is_bot.is_(True))
        .all()
    }
    cutoff_date = (datetime.utcnow() - timedelta(days=days)).date() if days else None

    by_user_day = defaultdict(dict)
    q = BehaviorMetricDaily.query
    if cutoff_date:
        q = q.filter(BehaviorMetricDaily.date >= cutoff_date)
    bmd_rows = q.all()

    covered_guilds = set()
    for row in bmd_rows:
        if (row.guild_id, row.user_id) in bots:
            continue
        msgs = int(row.messages or 0)
        if msgs <= 0:
            continue
        covered_guilds.add(row.guild_id)
        off_ratio = 0.0
        if row.extra:
            try:
                ex = json.loads(row.extra) if isinstance(row.extra, str) else row.extra
                s24 = ex.get("day_hourly_24") if isinstance(ex, dict) else None
                if isinstance(s24, list) and len(s24) == 24:
                    tot = sum(int(v or 0) for v in s24)
                    if tot > 0:
                        off_ratio = sum(int(s24[h] or 0) for h in range(24) if h < 9 or h >= 17) / tot
            except (TypeError, ValueError):
                pass
        by_user_day[row.guild_id].setdefault(row.user_id, {})[row.date] = (
            msgs,
            int(row.pings_sent or 0),
            off_ratio,
            float(row.cadence_cv or 0.0),
        )

    # Raw MessageRecord fallback for guilds not yet rolled into BehaviorMetricDaily
    raw_q = MessageRecord.query
    if cutoff_date:
        raw_q = raw_q.filter(MessageRecord.created_at >= datetime.combine(cutoff_date, datetime.min.time()))
    for gid, uid, hour, created in raw_q.with_entities(
        MessageRecord.guild_id, MessageRecord.discord_id, MessageRecord.hour_of_day, MessageRecord.created_at
    ).all():
        gid = str(gid)
        if gid in covered_guilds or (gid, uid) in bots:
            continue
        d = created.date()
        slot = by_user_day[gid].setdefault(uid, {}).setdefault(d, [0, 0, 0, 0.0])
        slot[0] += 1
        if hour is not None and (hour < 9 or hour >= 17):
            slot[2] += 1
    for gid, users in by_user_day.items():
        if gid in covered_guilds:
            continue
        for uid, days_map in users.items():
            for d, vals in days_map.items():
                tot = vals[0]
                days_map[d] = (tot, 0, (vals[2] / tot) if tot else 0.0, 0.0)

    return by_user_day


def _features_and_target(days=None, test_size=0.25, random_state=None):
    """Build chronological per-guild datasets for 7-day member fade prediction.

    Features (6-dim, strictly <= anchor_date):
      0: log1p(msgs_7d)
      1: log1p(pings_7d)
      2: off_hours_ratio_7d
      3: cadence_cv_latest
      4: active_days_7d / 7.0
      5: log1p(lifetime_active_days_prior)
    Target y:
      1 if member drops below 20% of trailing 7d messages in next 7 days, else 0.
    """
    by_guild = _collect_guild_daily_activity(days=days)
    result = {}

    for gid, users in by_guild.items():
        all_dates = sorted({d for days_map in users.values() for d in days_map})
        if len(all_dates) < 14:
            continue
        max_date = all_dates[-1]
        # Step weekly by default, falling back to 3-day anchors on smaller guilds
        for step_days in (7, 3):
            anchors = []
            cursor = all_dates[0] + timedelta(days=6)
            while cursor + timedelta(days=7) <= max_date:
                anchors.append(cursor)
                cursor += timedelta(days=step_days)
            if len(anchors) < 2:
                samples = []
                continue

            samples = []
            for anchor in anchors:
                prev_start = anchor - timedelta(days=6)
                next_end = anchor + timedelta(days=7)
                for uid, days_map in users.items():
                    prev_rows = [vals for d, vals in days_map.items() if prev_start <= d <= anchor]
                    if not prev_rows:
                        continue
                    msgs_7d = sum(v[0] for v in prev_rows)
                    if msgs_7d < 2:
                        continue
                    pings_7d = sum(v[1] for v in prev_rows)
                    off_mean = float(np.mean([v[2] for v in prev_rows]))
                    cv_latest = float(prev_rows[-1][3])
                    active_7d = len(prev_rows) / 7.0
                    prior_days = sum(1 for d in days_map if d <= anchor)

                    next_msgs = sum(v[0] for d, v in days_map.items() if anchor < d <= next_end)
                    y_fade = 1 if next_msgs < max(1, 0.2 * msgs_7d) else 0
                    samples.append(
                        (
                            anchor,
                            [
                                math.log1p(msgs_7d),
                                math.log1p(pings_7d),
                                off_mean,
                                cv_latest,
                                active_7d,
                                math.log1p(prior_days),
                            ],
                            y_fade,
                        )
                    )
            if len(samples) >= 24:
                break

        if len(samples) < 8:
            continue
        samples.sort(key=lambda item: item[0])
        labels = np.array([s[2] for s in samples], dtype=np.int64)
        if len(np.unique(labels)) < 2:
            continue

        split = max(4, min(len(samples) - 2, int(len(samples) * (1.0 - test_size))))
        y_tr = labels[:split]
        y_te = labels[split:]
        if len(np.unique(y_tr)) < 2:
            continue

        X_all = np.array([s[1] for s in samples], dtype=np.float64)
        result[gid] = {
            "X_train": X_all[:split],
            "y_train": y_tr,
            "X_test": X_all[split:],
            "y_test": y_te,
            "count": len(labels),
        }
    return result


def train_client(X, y, init_coef=None, init_intercept=None):
    """Train stateful warm-started linear classifier on standardized client data."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-3,
        max_iter=300,
        tol=1e-4,
        warm_start=True,
        random_state=42,
    )
    if init_coef is not None and init_intercept is not None:
        model.classes_ = np.array([0, 1])
        model.coef_ = np.array(init_coef, dtype=np.float64, copy=True)
        model.intercept_ = np.array([float(init_intercept)], dtype=np.float64)
        model.partial_fit(X_scaled, y, classes=np.array([0, 1]))
    else:
        model.fit(X_scaled, y)
    return {"model": model, "scaler": scaler}


def fed_avg(clients):
    """Sqrt-capped weighted FedAvg of client coefficients and feature scaler stats."""
    raw_weights = {
        gid: min(math.sqrt(max(c["count"], 1)), CLIENT_WEIGHT_CAP)
        for gid, c in clients.items()
    }
    total_w = sum(raw_weights.values())
    if total_w == 0:
        return None, None, None, None

    first = next(iter(clients.values()))
    coef_shape = first["model"].coef_.shape
    feat_dim = coef_shape[1]
    avg_coef = np.zeros(coef_shape, dtype=np.float64)
    avg_intercept = 0.0
    avg_mean = np.zeros(feat_dim, dtype=np.float64)
    avg_scale = np.zeros(feat_dim, dtype=np.float64)

    for gid, c in clients.items():
        w = raw_weights[gid] / total_w
        avg_coef += w * c["model"].coef_
        avg_intercept += w * c["model"].intercept_[0]
        if c.get("scaler") is not None:
            avg_mean += w * c["scaler"].mean_
            avg_scale += w * c["scaler"].scale_

    avg_scale = np.where(avg_scale > 1e-8, avg_scale, 1.0)
    return avg_coef, avg_intercept, avg_mean, avg_scale


def evaluate_global(global_coef, global_intercept, global_mean, global_scale, clients):
    """Evaluate global model and local client model on chronological held-out test set."""
    results = []
    for gid, c in clients.items():
        X_test, y_test = c["X_test"], c["y_test"]
        y_train = c["y_train"]

        if global_mean is not None and global_scale is not None:
            Xg_test = (X_test - global_mean) / global_scale
        else:
            Xg_test = X_test
        logits = Xg_test @ global_coef.T + global_intercept
        global_preds = (logits.flatten() >= 0).astype(int)

        Xl_test = c["scaler"].transform(X_test) if c.get("scaler") is not None else X_test
        local_preds = c["model"].predict(Xl_test)

        majority = int(y_train.mean() >= 0.5)
        baseline_preds = np.full_like(y_test, majority)
        results.append(
            {
                "guild_id": gid,
                "train_count": len(y_train),
                "test_count": len(y_test),
                "local_accuracy": float(accuracy_score(y_test, local_preds)),
                "global_accuracy": float(accuracy_score(y_test, global_preds)),
                "baseline_accuracy": float(accuracy_score(y_test, baseline_preds)),
            }
        )
    return results


def train_federated(days=None):
    """Full stateful FedAvg round over cross-guild 7-day member fade task."""
    guild_data = _features_and_target(days=days, test_size=0.25)
    if len(guild_data) < 2:
        return {"status": "skipped", "reason": f"Need >=2 guilds with data, got {len(guild_data)}"}

    init_coef, init_intercept = None, None
    if os.path.exists(GLOBAL_MODEL_PATH):
        try:
            prev = joblib.load(GLOBAL_MODEL_PATH)
            prev_model = prev["model"] if isinstance(prev, dict) else prev
            if hasattr(prev_model, "coef_") and prev_model.coef_.shape == (1, 6):
                init_coef = prev_model.coef_
                init_intercept = prev_model.intercept_[0]
        except Exception:
            pass

    clients = {}
    for gid, data in guild_data.items():
        trained = train_client(
            data["X_train"], data["y_train"], init_coef=init_coef, init_intercept=init_intercept
        )
        clients[gid] = {
            "model": trained["model"],
            "scaler": trained["scaler"],
            "count": data["count"],
            "X_train": data["X_train"],
            "y_train": data["y_train"],
            "X_test": data["X_test"],
            "y_test": data["y_test"],
        }

    global_coef, global_intercept, global_mean, global_scale = fed_avg(clients)
    if global_coef is None:
        return {"status": "error", "reason": "FedAvg returned None"}

    eval_results = evaluate_global(
        global_coef, global_intercept, global_mean, global_scale, clients
    )

    global_model = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-3, random_state=42)
    global_model.coef_ = global_coef
    global_model.intercept_ = np.array([global_intercept])
    global_model.classes_ = np.array([0, 1])

    global_scaler = StandardScaler()
    global_scaler.mean_ = global_mean
    global_scaler.scale_ = global_scale
    global_scaler.var_ = global_scale ** 2
    global_scaler.n_features_in_ = global_coef.shape[1]

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump({"model": global_model, "scaler": global_scaler, "task": "fade_7d"}, GLOBAL_MODEL_PATH)

    os.makedirs(CLIENTS_DIR, exist_ok=True)
    for gid, c in clients.items():
        joblib.dump(
            {"model": c["model"], "scaler": c["scaler"], "task": "fade_7d"},
            os.path.join(CLIENTS_DIR, f"client_{gid}.joblib"),
        )

    history = []
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH) as f:
                history = json.load(f)
        except Exception:
            pass

    round_num = len(history) + 1
    global_acc = float(np.mean([r["global_accuracy"] for r in eval_results]))
    local_acc = float(np.mean([r["local_accuracy"] for r in eval_results]))
    baseline_acc = float(np.mean([r["baseline_accuracy"] for r in eval_results]))
    entry = {
        "round": round_num,
        "clients": len(clients),
        "total_messages": sum(c["count"] for c in clients.values()),
        "mean_local_accuracy": round(local_acc, 4),
        "mean_global_accuracy": round(global_acc, 4),
        "accuracy_gap": round(local_acc - global_acc, 4),
        "baseline_accuracy": round(baseline_acc, 4),
        "global_vs_baseline": round(global_acc - baseline_acc, 4),
        "clients_detail": eval_results,
        "task": "7d_member_activity_fade",
        "trained_at": datetime.utcnow().isoformat(),
    }
    history.append(entry)
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, default=str, indent=2)

    return entry


def get_status():
    """Return federated learning status."""
    status = {
        "trained": os.path.exists(GLOBAL_MODEL_PATH),
        "rounds": 0,
        "clients": [],
        "last_trained": None,
        "history": [],
    }
    if os.path.exists(GLOBAL_MODEL_PATH):
        try:
            stats = os.stat(GLOBAL_MODEL_PATH)
            status["last_trained"] = datetime.fromtimestamp(stats.st_mtime).isoformat()
        except Exception:
            pass
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH) as f:
                history = json.load(f)
            status["rounds"] = len(history)
            status["history"] = history
            if history:
                last = history[-1]
                status["clients"] = last.get("clients_detail", [])
                status["mean_global_accuracy"] = last.get("mean_global_accuracy")
                status["mean_local_accuracy"] = last.get("mean_local_accuracy")
                status["accuracy_gap"] = last.get("accuracy_gap")
                status["baseline_accuracy"] = last.get("baseline_accuracy")
                status["global_vs_baseline"] = last.get("global_vs_baseline")
        except Exception:
            pass
    return status
