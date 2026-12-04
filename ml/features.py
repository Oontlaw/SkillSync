import json
import math
from collections import defaultdict
from datetime import date, datetime, timedelta

import numpy as np

from database import (
    BehavioralAnomaly,
    BehaviorMetricDaily,
    BehaviorMetricsRollup,
    BurnoutRisk,
    GuildActivityBaseline,
    GuildMember,
    GuildMetricsDaily,
    MemberJoinLeave,
    MessageRecord,
    ScoreLog,
    UserBehaviorBaseline,
    UserBehaviorState,
    VoiceActivity,
    Worker,
    WorkerIdentity,
    db,
)


def user_hourly_profile(discord_id, days=30, guild_id=None):
    """Build 24-dim hourly activity vector for a user over last N days.
    If guild_id is provided, only messages from that guild are included."""
    cutoff = datetime.utcnow() - timedelta(days=days)
    q = MessageRecord.query.filter(
        MessageRecord.discord_id == discord_id,
        MessageRecord.created_at >= cutoff,
        MessageRecord.hour_of_day != None,
    )
    if guild_id:
        q = q.filter(MessageRecord.guild_id == guild_id)
    rows = q.with_entities(MessageRecord.hour_of_day).all()
    if not rows:
        return None
    counts = np.zeros(24)
    for (h,) in rows:
        counts[h] += 1
    total = counts.sum()
    if total > 0:
        counts = counts / total
    return counts


def user_message_stats(discord_id, days=30, guild_id=None):
    """Compute message length statistics and daily volume for a user.
    If guild_id is provided, only messages from that guild are included."""
    cutoff = datetime.utcnow() - timedelta(days=days)
    q = MessageRecord.query.filter(
        MessageRecord.discord_id == discord_id, MessageRecord.created_at >= cutoff
    )
    if guild_id:
        q = q.filter(MessageRecord.guild_id == guild_id)
    rows = q.with_entities(MessageRecord.message_length, MessageRecord.created_at).all()
    if len(rows) < 5:
        return None
    lengths = np.array([r.message_length for r in rows])
    # Daily volume
    day_counts = defaultdict(int)
    for _, created in rows:
        day_counts[created.date()] += 1
    daily_vals = np.array(list(day_counts.values()))
    daily_mean = float(daily_vals.mean()) if len(daily_vals) > 0 else 0
    daily_std = float(daily_vals.std()) if len(daily_vals) > 1 else 0
    return {
        "mean_len": float(lengths.mean()),
        "std_len": float(lengths.std()) if len(lengths) > 1 else 0,
        "p95_len": float(np.percentile(lengths, 95)),
        "max_len": float(lengths.max()),
        "daily_mean": daily_mean,
        "daily_std": daily_std,
        "cv": daily_std / daily_mean if daily_mean > 0 else 0,
        "total_msgs": len(rows),
    }


def user_anomaly_feature_vector(discord_id, days=30, guild_id=None):
    """Build combined feature vector for anomaly detection.
    If guild_id is provided, only messages from that guild are included.
    Shape: (28,) = 24 hourly bins + mean_len + std_len + p95_len + cv."""
    profile = user_hourly_profile(discord_id, days, guild_id=guild_id)
    stats = user_message_stats(discord_id, days, guild_id=guild_id)
    if profile is None or stats is None:
        return None
    extra = np.array(
        [stats["mean_len"], stats["std_len"], stats["p95_len"], stats["cv"]]
    )
    return np.concatenate([profile, extra])


def all_user_feature_vectors(days=30, min_msgs=10, guild_id=None):
    """Build feature matrix for all users with sufficient message history.
    If guild_id is provided, only users with messages in that guild are included.
    Returns (X, ids) where X is (n_users, 28) and ids is list of discord_ids."""
    cutoff = datetime.utcnow() - timedelta(days=days)
    q = db.session.query(MessageRecord.discord_id).filter(
        MessageRecord.created_at >= cutoff
    )
    if guild_id:
        q = q.filter(MessageRecord.guild_id == guild_id)
    ids = (
        q.group_by(MessageRecord.discord_id)
        .having(db.func.count(MessageRecord.id) >= min_msgs)
        .all()
    )
    ids = [r[0] for r in ids]
    X_list, valid_ids = [], []
    for did in ids:
        vec = user_anomaly_feature_vector(did, days, guild_id=guild_id)
        if vec is not None:
            X_list.append(vec)
            valid_ids.append(did)
    if not X_list:
        return np.empty((0, 28)), []
    return np.array(X_list), valid_ids


def guild_forecast_features(guild_id, days=30, window=7):
    """Build feature matrix for hourly forecasting with guild-specific baseline.
    Features (10 total):
      hour_sin, hour_cos, dow_sin, dow_cos,
      roll_6, roll_12, roll_24,
      guild_hourly_mean, guild_hourly_std, is_peak_hour
    Returns (X, y, timestamps)."""
    from database import GuildActivityBaseline

    cutoff = datetime.utcnow() - timedelta(days=days)
    rows = (
        MessageRecord.query.filter(
            MessageRecord.guild_id == guild_id,
            MessageRecord.created_at >= cutoff,
            MessageRecord.hour_of_day != None,
        )
        .with_entities(
            MessageRecord.hour_of_day,
            MessageRecord.day_of_week,
            MessageRecord.created_at,
        )
        .all()
    )
    if not rows:
        return None, None, None

    # Load guild baseline (may be None on first run)
    baseline = GuildActivityBaseline.query.filter_by(guild_id=guild_id).first()
    hourly_mean = (
        baseline.hourly_mean if baseline and baseline.hourly_mean else [0.0] * 24
    )
    hourly_std = baseline.hourly_std if baseline and baseline.hourly_std else [1.0] * 24
    peak_hours = set(baseline.peak_hours) if baseline and baseline.peak_hours else set()

    # Aggregate into hourly buckets
    hourly = defaultdict(int)
    timestamps = {}
    for hour, dow, created in rows:
        bucket = created.replace(minute=0, second=0, microsecond=0)
        hourly[bucket] += 1
        timestamps[bucket] = (hour, dow)
    if not hourly:
        return None, None, None

    sorted_buckets = sorted(hourly.keys())
    counts = np.array([hourly[b] for b in sorted_buckets])

    X_list, y_list, ts_list = [], [], []
    for i, bucket in enumerate(sorted_buckets):
        hour, dow = timestamps[bucket]
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        dow_sin = np.sin(2 * np.pi * dow / 7)
        dow_cos = np.cos(2 * np.pi * dow / 7)
        roll_6 = (
            counts[max(0, i - 6) : i].mean()
            if i >= 6
            else (counts[: i + 1].mean() if i > 0 else 0)
        )
        roll_12 = (
            counts[max(0, i - 12) : i].mean()
            if i >= 12
            else (counts[: i + 1].mean() if i > 0 else 0)
        )
        roll_24 = (
            counts[max(0, i - 24) : i].mean()
            if i >= 24
            else (counts[: i + 1].mean() if i > 0 else 0)
        )

        # Guild-specific baseline features
        g_mean = hourly_mean[hour]
        g_std = max(hourly_std[hour], 0.1)
        is_peak = 1.0 if hour in peak_hours else 0.0

        X_list.append(
            [
                hour_sin,
                hour_cos,
                dow_sin,
                dow_cos,
                roll_6,
                roll_12,
                roll_24,
                g_mean,
                g_std,
                is_peak,
            ]
        )
        y_list.append(counts[i])
        ts_list.append(bucket.isoformat())

    return np.array(X_list), np.array(y_list), ts_list


def guild_calendar_series(guild_id, days=None, include_today=False, now=None):
    """Contiguous daily calendar series for `guild_id` from GuildMetricsDaily,
    falling back to raw MessageRecord / MemberJoinLeave for un-rolled recent days
    or SQLite test fixtures. Missing calendar days are zero-padded with
    `is_gap_day=True` and `days_since_active` tracked monotonically.
    Excludes today's partial UTC day unless `include_today=True`.
    """
    now = now or datetime.utcnow()
    today_utc = now.date()
    cutoff_day = today_utc if include_today else (today_utc - timedelta(days=1))
    min_day = (cutoff_day - timedelta(days=days - 1)) if days is not None and days > 0 else None

    q = GuildMetricsDaily.query.filter(
        GuildMetricsDaily.guild_id == guild_id,
        GuildMetricsDaily.date <= cutoff_day,
    )
    if min_day is not None:
        q = q.filter(GuildMetricsDaily.date >= min_day)
    rolled_rows = q.order_by(GuildMetricsDaily.date.asc()).all()

    by_date = {}
    for row in rolled_rows:
        by_date[row.date] = {
            "messages": int(row.messages or 0),
            "active_users": int(row.active_users or 0),
            "pings": int(row.pings or 0),
            "voice_hours": float(row.voice_hours or 0.0),
            "joins": int(row.joins or 0),
            "leaves": int(row.leaves or 0),
        }

    # Fill any un-rolled dates (e.g. yesterday not yet rolled, or test fixtures)
    raw_start = (
        datetime.combine(min_day, datetime.min.time())
        if min_day is not None
        else datetime(1970, 1, 1)
    )
    raw_end = datetime.combine(cutoff_day + timedelta(days=1), datetime.min.time())
    msg_q = db.session.query(
        db.func.date(MessageRecord.created_at),
        db.func.count(MessageRecord.id),
        db.func.count(db.distinct(MessageRecord.discord_id)),
    ).filter(
        MessageRecord.guild_id == guild_id,
        MessageRecord.created_at >= raw_start,
        MessageRecord.created_at < raw_end,
    )
    for d_val, cnt, users in msg_q.group_by(db.func.date(MessageRecord.created_at)).all():
        d_obj = date.fromisoformat(d_val) if isinstance(d_val, str) else (
            d_val.date() if isinstance(d_val, datetime) else d_val
        )
        if d_obj in by_date or d_obj > cutoff_day:
            continue
        by_date[d_obj] = {
            "messages": int(cnt or 0),
            "active_users": int(users or 0),
            "pings": 0,
            "voice_hours": 0.0,
            "joins": 0,
            "leaves": 0,
        }

    jl_q = MemberJoinLeave.query.filter(
        MemberJoinLeave.guild_id == guild_id,
        MemberJoinLeave.is_bot.is_(False),
        MemberJoinLeave.created_at >= raw_start,
        MemberJoinLeave.created_at < raw_end,
    )
    for ev in jl_q.all():
        d_obj = ev.created_at.date()
        if d_obj > cutoff_day:
            continue
        # Do not double-count dates already aggregated by GuildMetricsDaily
        if any(r.date == d_obj for r in rolled_rows):
            continue
        slot = by_date.setdefault(
            d_obj,
            {"messages": 0, "active_users": 0, "pings": 0, "voice_hours": 0.0, "joins": 0, "leaves": 0},
        )
        if ev.event_type == "join":
            slot["joins"] += 1
        elif ev.event_type == "leave":
            slot["leaves"] += 1

    if not by_date:
        return []

    start_day = min(by_date.keys())
    if min_day is not None:
        start_day = max(start_day, min_day)
    end_day = max(cutoff_day, max(by_date.keys()))
    if not include_today:
        end_day = min(end_day, cutoff_day)

    series = []
    days_since_active = 0
    cursor = start_day
    while cursor <= end_day:
        rec = by_date.get(cursor)
        msgs = rec["messages"] if rec else 0
        act = rec["active_users"] if rec else 0
        pings = rec["pings"] if rec else 0
        vh = rec["voice_hours"] if rec else 0.0
        joins = rec["joins"] if rec else 0
        leaves = rec["leaves"] if rec else 0
        is_gap = (msgs == 0 and act == 0 and pings == 0 and vh == 0.0)
        if is_gap:
            days_since_active += 1
        else:
            days_since_active = 0
        series.append(
            {
                "date": cursor,
                "dow": cursor.weekday(),
                "messages": msgs,
                "active_users": act,
                "pings": pings,
                "voice_hours": vh,
                "joins": joins,
                "leaves": leaves,
                "is_gap_day": is_gap,
                "days_since_active": days_since_active,
            }
        )
        cursor += timedelta(days=1)
    return series


def guild_daily_features(guild_id, days=None):
    """Build causal feature matrix for daily message count forecasting from the
    gap-padded GuildMetricsDaily calendar series.
    Features (6 total):
      dow_sin, dow_cos, yesterday_total, avg_3day, avg_7day, dow_mean
    Returns (X, y, timestamps) — one row per calendar day."""
    series = guild_calendar_series(guild_id, days=days, include_today=False)
    if not series:
        return None, None, None

    counts = np.array([row["messages"] for row in series], dtype=float)
    dow_history = defaultdict(list)

    X_list, y_list, ts_list = [], [], []
    for i, row in enumerate(series):
        dow = row["dow"]
        dow_sin = np.sin(2 * np.pi * dow / 7)
        dow_cos = np.cos(2 * np.pi * dow / 7)
        yesterday = float(counts[i - 1]) if i >= 1 else 0.0
        avg_3 = float(counts[max(0, i - 3) : i].mean()) if i > 0 else 0.0
        avg_7 = float(counts[max(0, i - 7) : i].mean()) if i > 0 else 0.0
        # Strictly causal expanding mean for this day of week prior to day i
        prior_dow = dow_history[dow]
        d_avg = float(np.mean(prior_dow)) if prior_dow else avg_7

        X_list.append([dow_sin, dow_cos, yesterday, avg_3, avg_7, d_avg])
        y_list.append(float(counts[i]))
        ts_list.append(row["date"].isoformat())
        dow_history[dow].append(float(counts[i]))

    return np.array(X_list), np.array(y_list), ts_list


def staff_feature_vectors(days=30):
    """Build feature matrix for staff burnout/anomaly detection.
    Features per staff member:
    - anomaly_freq: number of anomalies in last 30d / 10
    - reversal_rate: proportion of ScoreLog changes that are negative+reversal
    - voice_avg_duration: average voice session length in last 30d
    - action_count: total discord actions in last 30d
    - off_hour_ratio: proportion of messages outside 09-17
    - activity_cv: coefficient of variation of daily message count
    - consistency_score: 0-100 based on daily CV
    Returns (X, worker_ids, discord_ids, names).
    """
    from database import ScoreLog, Worker
    from scoring import POINTS

    cutoff_30 = datetime.utcnow() - timedelta(days=days)
    workers = Worker.query.filter(Worker.discord_id != None).all()
    if not workers:
        return None, [], [], []

    X_list, wids, dids, names = [], [], [], []
    for w in workers:
        did = w.discord_id
        # Anomaly frequency
        anomaly_count = BehavioralAnomaly.query.filter(
            BehavioralAnomaly.discord_id == did,
            BehavioralAnomaly.detected_at >= cutoff_30,
        ).count()
        anomaly_freq = min(1.0, anomaly_count / 10)

        # Reversals
        reversals = ScoreLog.query.filter(
            ScoreLog.worker_id == w.id,
            ScoreLog.change < 0,
            ScoreLog.reason.ilike("%reversal%"),
            ScoreLog.created_at >= cutoff_30,
        ).count()
        total_actions = ScoreLog.query.filter(
            ScoreLog.worker_id == w.id,
            ScoreLog.source == "discord",
            ScoreLog.created_at >= cutoff_30,
        ).count()
        reversal_rate = reversals / max(total_actions, 1)

        # Voice
        voice_avg = (
            db.session.query(db.func.avg(VoiceActivity.duration_seconds))
            .filter(
                VoiceActivity.discord_id == did, VoiceActivity.created_at >= cutoff_30
            )
            .scalar()
            or 0
        )

        # Off-hour ratio
        total_msgs = MessageRecord.query.filter(
            MessageRecord.discord_id == did, MessageRecord.created_at >= cutoff_30
        ).count()
        off_hours = 0
        if total_msgs > 0:
            off_hours = MessageRecord.query.filter(
                MessageRecord.discord_id == did,
                MessageRecord.created_at >= cutoff_30,
                MessageRecord.hour_of_day != None,
                ~MessageRecord.hour_of_day.between(9, 16),
            ).count()
        off_hour_ratio = off_hours / max(total_msgs, 1)

        # Activity consistency (CV of daily counts)
        daily_counts = (
            db.session.query(
                db.func.date(MessageRecord.created_at).label("day"),
                db.func.count(MessageRecord.id).label("c"),
            )
            .filter(
                MessageRecord.discord_id == did, MessageRecord.created_at >= cutoff_30
            )
            .group_by(db.func.date(MessageRecord.created_at))
            .all()
        )
        if daily_counts:
            daily_vals = np.array([d.c for d in daily_counts])
            daily_mean = daily_vals.mean()
            daily_std = daily_vals.std() if len(daily_vals) > 1 else 0
            cv = daily_std / max(daily_mean, 0.1)
            consistency = max(0, min(100, (1 - min(cv, 1)) * 100))
        else:
            consistency = 50
            cv = 0.5

        vec = np.array(
            [
                anomaly_freq,
                reversal_rate,
                min(1.0, voice_avg / 3600),
                min(1.0, total_actions / 50),
                off_hour_ratio,
                min(cv, 1.0),
                consistency / 100,
            ]
        )
        X_list.append(vec)
        wids.append(w.id)
        dids.append(did)
        names.append(w.name)

    return np.array(X_list), wids, dids, names


def community_prior_for_worker(worker_id):
    """Build lifetime + recent behavioral priors for a linked worker.
    Consent-gated (`WorkerIdentity.consent_community_prior`) and day-0 safe
    via `UserBehaviorState`, `BehaviorMetricDaily`, and guild priors.
    Returns dict with 5 signals, or None if unlinked, denied consent, or no data.
    """
    from lifetime.privacy import excluded_members

    worker = db.session.get(Worker, worker_id)
    if not worker or not worker.discord_id:
        return None
    identity = WorkerIdentity.query.filter_by(worker_id=worker_id, is_active=True).first()
    if identity is not None and identity.consent_community_prior is False:
        return None

    did = worker.discord_id
    excluded = excluded_members()
    now = datetime.utcnow()
    today = now.date()
    cutoff_30 = now - timedelta(days=30)
    cutoff_7 = now - timedelta(days=7)

    states = [
        s
        for s in UserBehaviorState.query.filter_by(discord_id=did).all()
        if (s.guild_id, did) not in excluded
    ]
    bmd_30 = [
        r
        for r in BehaviorMetricDaily.query.filter(
            BehaviorMetricDaily.user_id == did,
            BehaviorMetricDaily.date >= (today - timedelta(days=30)),
        ).all()
        if (r.guild_id, did) not in excluded
    ]

    total_msgs_30 = sum(r.messages or 0 for r in bmd_30)
    lifetime_msgs = sum(s.lifetime_messages or 0 for s in states)
    used_raw_fallback = False

    if not states and total_msgs_30 == 0:
        # Fallback to raw MessageRecord (for un-rolled test fixtures)
        raw_30 = MessageRecord.query.filter(
            MessageRecord.discord_id == did, MessageRecord.created_at >= cutoff_30
        ).count()
        if raw_30 < 5:
            # Final day-0 fallback: check if worker belongs to an org/guild with baseline
            guild_row = GuildActivityBaseline.query.order_by(
                GuildActivityBaseline.total_msgs_seen.desc()
            ).first()
            if not guild_row:
                return None
            # Neutral conservative community prior on day-0 before member history accrues
            activity_consistency = 0.5
            off_hours_ratio = round(
                sum(guild_row.hourly_mean[h] for h in range(24) if h < 9 or h >= 17)
                / max(sum(guild_row.hourly_mean or [0]), 1e-6),
                4,
            )
            anomaly_rate = 0.0
            recent_activity_ratio = 1.0
        else:
            used_raw_fallback = True
            total_msgs_30 = raw_30
            daily_counts = (
                db.session.query(
                    db.func.date(MessageRecord.created_at).label("day"),
                    db.func.count(MessageRecord.id).label("c"),
                )
                .filter(MessageRecord.discord_id == did, MessageRecord.created_at >= cutoff_30)
                .group_by(db.func.date(MessageRecord.created_at))
                .all()
            )
            if daily_counts and len(daily_counts) > 1:
                vals = np.array([d.c for d in daily_counts])
                cv = vals.std() / max(vals.mean(), 0.1)
                activity_consistency = max(0.0, min(1.0, 1.0 - min(cv, 1.0)))
            else:
                activity_consistency = 0.5

            off_hours_count = MessageRecord.query.filter(
                MessageRecord.discord_id == did,
                MessageRecord.created_at >= cutoff_30,
                MessageRecord.hour_of_day != None,
                ~MessageRecord.hour_of_day.between(9, 16),
            ).count()
            off_hours_ratio = off_hours_count / max(total_msgs_30, 1)
            total_msgs_7 = MessageRecord.query.filter(
                MessageRecord.discord_id == did, MessageRecord.created_at >= cutoff_7
            ).count()
            recent_activity_ratio = min(2.0, (total_msgs_7 / 7.0) / max(total_msgs_30 / 30.0, 0.1))
    else:
        # Lifetime + BehaviorMetricDaily path (zero raw scans)
        primary_state = max(states, key=lambda s: s.lifetime_messages or 0) if states else None
        if primary_state and primary_state.n_days >= 2 and primary_state.mean_daily_messages > 0:
            std_d = math.sqrt(max(0.0, primary_state.m2_daily_messages / primary_state.n_days))
            cv = std_d / max(primary_state.mean_daily_messages, 0.1)
            activity_consistency = max(0.0, min(1.0, 1.0 - min(cv, 1.0)))
        else:
            activity_consistency = 0.5

        if primary_state and primary_state.ewma_off_hours_ratio is not None:
            off_hours_ratio = float(primary_state.ewma_off_hours_ratio)
        else:
            off_hours_ratio = 0.35

        msgs_7 = sum(
            r.messages or 0 for r in bmd_30 if r.date >= (today - timedelta(days=7))
        )
        baseline_daily = (
            primary_state.mean_daily_messages
            if primary_state and primary_state.mean_daily_messages > 0
            else max(total_msgs_30 / 30.0, 0.1)
        )
        recent_activity_ratio = min(2.0, (msgs_7 / 7.0) / max(baseline_daily, 0.1))

    if not used_raw_fallback and states:
        pass
    elif lifetime_msgs == 0 and total_msgs_30 == 0:
        pass

    anomaly_count = BehavioralAnomaly.query.filter(
        BehavioralAnomaly.discord_id == did, BehavioralAnomaly.detected_at >= cutoff_30
    ).count()
    anomaly_rate = min(10, anomaly_count) / 10.0

    # Score trajectory (second half vs first half of 30-day window)
    recent_scores = (
        ScoreLog.query.filter(
            ScoreLog.worker_id == worker_id, ScoreLog.created_at >= cutoff_30
        )
        .order_by(ScoreLog.created_at)
        .all()
    )
    if len(recent_scores) >= 4:
        mid = len(recent_scores) // 2
        first_half = sum(abs(s.change) for s in recent_scores[:mid])
        second_half = sum(abs(s.change) for s in recent_scores[mid:])
        if first_half + second_half > 0:
            score_trajectory = (
                1.0
                if second_half > first_half
                else (0.0 if second_half < first_half else 0.5)
            )
        else:
            score_trajectory = 0.5
    else:
        score_trajectory = 0.5

    return {
        "activity_consistency": round(float(activity_consistency), 4),
        "off_hours_ratio": round(float(off_hours_ratio), 4),
        "anomaly_rate": round(float(anomaly_rate), 4),
        "score_trajectory": round(float(score_trajectory), 4),
        "recent_activity_ratio": round(float(recent_activity_ratio), 4),
    }


def _short_activity_from_daily_or_raw(guild_id, discord_id, days_short, now):
    """Collect recent daily counts, off-hours count, and 24h histogram for `days_short`."""
    cutoff_date = (now - timedelta(days=days_short)).date()
    daily_rows = (
        BehaviorMetricDaily.query.filter(
            BehaviorMetricDaily.guild_id == guild_id,
            BehaviorMetricDaily.user_id == discord_id,
            BehaviorMetricDaily.date >= cutoff_date,
        )
        .all()
    )
    day_totals = []
    hourly = np.zeros(24)
    off_hours = 0
    total_msgs = 0
    for row in daily_rows:
        msgs = int(row.messages or 0)
        if msgs <= 0:
            continue
        day_totals.append(msgs)
        total_msgs += msgs
        if row.extra:
            try:
                ex = json.loads(row.extra) if isinstance(row.extra, str) else row.extra
                slice_24 = ex.get("day_hourly_24") if isinstance(ex, dict) else None
                if isinstance(slice_24, list) and len(slice_24) == 24:
                    for h, c in enumerate(slice_24):
                        c_i = int(c or 0)
                        hourly[h] += c_i
                        if h < 9 or h >= 17:
                            off_hours += c_i
            except (TypeError, ValueError):
                pass
    if total_msgs > 0 and hourly.sum() > 0:
        return (
            float(np.mean(day_totals)),
            off_hours / max(int(hourly.sum()), 1),
            hourly / hourly.sum(),
            total_msgs,
        )

    # Raw fallback when recent days haven't rolled yet
    cutoff_short = now - timedelta(days=days_short)
    short_rows = (
        MessageRecord.query.filter(
            MessageRecord.discord_id == discord_id,
            MessageRecord.guild_id == guild_id,
            MessageRecord.created_at >= cutoff_short,
            MessageRecord.hour_of_day != None,
        )
        .with_entities(MessageRecord.hour_of_day, MessageRecord.created_at)
        .all()
    )
    if not short_rows:
        return 0.0, 0.0, None, 0
    short_day_counts = defaultdict(int)
    for _, created in short_rows:
        short_day_counts[created.date()] += 1
    short_vals = np.array(list(short_day_counts.values()))
    off_7d = sum(1 for h, _ in short_rows if h < 9 or h >= 17)
    short_hourly = np.zeros(24)
    for hour, _ in short_rows:
        short_hourly[hour] += 1
    return (
        float(short_vals.mean()) if len(short_vals) > 0 else 0.0,
        off_7d / max(len(short_rows), 1),
        short_hourly / short_hourly.sum(),
        len(short_rows),
    )


def update_user_baselines(days_long=90, days_short=7, min_msgs=5):
    """Refresh lifetime baselines from UserBehaviorState and BehaviorMetricDaily."""
    from scipy.spatial.distance import cosine as cosine_distance

    from lifetime.privacy import excluded_members

    now = datetime.utcnow()
    excluded = excluded_members(now=now)
    states = UserBehaviorState.query.filter(
        UserBehaviorState.lifetime_messages >= min_msgs
    ).all()

    updated = 0
    for state in states:
        discord_id = state.discord_id
        guild_id = state.guild_id
        if (guild_id, discord_id) in excluded or not state.hourly_profile:
            continue

        mean_daily_7d, off_hours_ratio_7d, short_profile, recent_msgs = (
            _short_activity_from_daily_or_raw(guild_id, discord_id, days_short, now)
        )

        mean_daily = state.mean_daily_messages
        std_daily = (
            float(np.sqrt(max(0.0, state.m2_daily_messages / state.n_days)))
            if state.n_days > 1
            else 0.0
        )
        hourly_profile = state.hourly_profile
        off_hours_ratio = state.ewma_off_hours_ratio or 0.0
        volume_drift = (
            (mean_daily_7d - mean_daily) / max(std_daily, 1.0)
            if state.n_days >= 3
            else 0.0
        )
        if recent_msgs >= 10 and short_profile is not None and np.linalg.norm(hourly_profile) > 0:
            try:
                pattern_drift = float(cosine_distance(hourly_profile, short_profile))
            except Exception:
                pattern_drift = 0.0
        else:
            pattern_drift = 0.0

        is_drifting = recent_msgs >= 10 and (abs(volume_drift) > 2.0 or pattern_drift > 0.3)

        total_msgs = state.lifetime_messages
        confidence = float(min(1.0, np.log1p(total_msgs) / np.log1p(1000)))

        existing = UserBehaviorBaseline.query.filter_by(
            discord_id=discord_id, guild_id=guild_id
        ).first()
        if existing:
            existing.hourly_profile_90d = hourly_profile
            existing.mean_daily_msgs_90d = mean_daily
            existing.std_daily_msgs_90d = std_daily
            existing.mean_msg_length_90d = state.ewma_message_length or 0.0
            existing.off_hours_ratio_90d = off_hours_ratio
            existing.mean_daily_msgs_7d = mean_daily_7d
            existing.off_hours_ratio_7d = off_hours_ratio_7d
            existing.volume_drift = round(volume_drift, 4)
            existing.pattern_drift = round(pattern_drift, 4)
            existing.is_drifting = is_drifting
            existing.total_msgs_seen = total_msgs
            existing.baseline_confidence = round(confidence, 4)
            existing.updated_at = now
        else:
            db.session.add(
                UserBehaviorBaseline(
                    discord_id=discord_id,
                    guild_id=guild_id,
                    hourly_profile_90d=hourly_profile,
                    mean_daily_msgs_90d=mean_daily,
                    std_daily_msgs_90d=std_daily,
                    mean_msg_length_90d=state.ewma_message_length or 0.0,
                    off_hours_ratio_90d=off_hours_ratio,
                    mean_daily_msgs_7d=mean_daily_7d,
                    off_hours_ratio_7d=off_hours_ratio_7d,
                    volume_drift=round(volume_drift, 4),
                    pattern_drift=round(pattern_drift, 4),
                    is_drifting=is_drifting,
                    total_msgs_seen=total_msgs,
                    baseline_confidence=round(confidence, 4),
                )
            )
        updated += 1

    db.session.commit()
    return updated


def update_guild_baselines(half_life_days=21.0):
    """Compute and upsert GuildActivityBaseline using EWMA-weighted daily hourly
    profiles from BehaviorMetricDaily (falling back to MessageRecord)."""
    from database import GuildInfo

    guilds = GuildInfo.query.all()
    updated = 0

    for g in guilds:
        day_hour_counts = defaultdict(lambda: [0.0] * 24)
        total_msgs = 0

        bmd_rows = BehaviorMetricDaily.query.filter_by(guild_id=g.guild_id).all()
        covered_dates = set()
        for row in bmd_rows:
            if not row.extra:
                continue
            try:
                ex = json.loads(row.extra) if isinstance(row.extra, str) else row.extra
                slice_24 = ex.get("day_hourly_24") if isinstance(ex, dict) else None
                if isinstance(slice_24, list) and len(slice_24) == 24:
                    covered_dates.add(row.date)
                    for h, c in enumerate(slice_24):
                        val = int(c or 0)
                        day_hour_counts[row.date][h] += val
                        total_msgs += val
            except (TypeError, ValueError):
                continue

        # Fallback to raw MessageRecord for any date not covered by BehaviorMetricDaily
        raw_rows = (
            MessageRecord.query.filter(
                MessageRecord.guild_id == g.guild_id,
                MessageRecord.hour_of_day != None,
            )
            .with_entities(MessageRecord.hour_of_day, MessageRecord.created_at)
            .all()
        )
        for hour, created in raw_rows:
            d = created.date()
            if d in covered_dates:
                continue
            day_hour_counts[d][int(hour)] += 1
            total_msgs += 1

        if not day_hour_counts:
            continue

        sorted_days = sorted(day_hour_counts.keys())
        latest_day = sorted_days[-1]
        weights = np.array(
            [math.exp(-math.log(2.0) * (latest_day - d).days / half_life_days) for d in sorted_days],
            dtype=float,
        )
        w_sum = max(float(weights.sum()), 1e-9)

        hourly_mean = []
        hourly_std = []
        mat = np.array([day_hour_counts[d] for d in sorted_days], dtype=float)
        for h in range(24):
            col = mat[:, h]
            mu = float((weights * col).sum() / w_sum)
            var = float((weights * ((col - mu) ** 2)).sum() / w_sum)
            hourly_mean.append(round(mu, 4))
            hourly_std.append(round(math.sqrt(max(0.0, var)), 4))

        peak_hours = sorted(range(24), key=lambda h: hourly_mean[h], reverse=True)[:6]
        days_seen = len(sorted_days)

        existing = GuildActivityBaseline.query.filter_by(guild_id=g.guild_id).first()
        if existing:
            existing.hourly_mean = hourly_mean
            existing.hourly_std = hourly_std
            existing.peak_hours = peak_hours
            existing.total_msgs_seen = total_msgs
            existing.days_of_history = days_seen
            existing.updated_at = datetime.utcnow()
        else:
            db.session.add(
                GuildActivityBaseline(
                    guild_id=g.guild_id,
                    hourly_mean=hourly_mean,
                    hourly_std=hourly_std,
                    peak_hours=peak_hours,
                    total_msgs_seen=total_msgs,
                    days_of_history=days_seen,
                )
            )
        updated += 1

    db.session.commit()
    return updated
