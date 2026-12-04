"""Erasure helpers for consent withdrawal and member departure."""

import os
from datetime import datetime, timedelta

from sqlalchemy import func, or_

from database import (
    BehavioralAnomaly,
    BehaviorMetricDaily,
    BehaviorMetricsRollup,
    GuildMetricsContributionDaily,
    MemberJoinLeave,
    MessageRecord,
    MessageRef,
    PairLifetime,
    PairScore,
    PairScoresHistory,
    PingEvent,
    UserBehaviorBaseline,
    UserBehaviorMetric,
    UserBehaviorState,
    VoiceActivity,
    db,
)
from interactions import opted_out_members

LEAVE_ERASURE_GRACE_DAYS = int(os.getenv("LEAVE_ERASURE_GRACE_DAYS", "30"))


def erase_member_derived_state(guild_id, discord_id):
    """Erase member-keyed derived rows and subtract their guild aggregates."""
    from lifetime.state import _rebuild_guild_daily

    affected_dates = [
        row.date
        for row in GuildMetricsContributionDaily.query.filter_by(
            guild_id=guild_id, user_id=discord_id
        ).with_entities(GuildMetricsContributionDaily.date)
    ]
    erased = {
        "user_behavior_state": UserBehaviorState.query.filter_by(
            guild_id=guild_id, discord_id=discord_id
        ).delete(synchronize_session=False),
        "user_behavior_baselines": UserBehaviorBaseline.query.filter_by(
            guild_id=guild_id, discord_id=discord_id
        ).delete(synchronize_session=False),
        "pair_scores": PairScore.query.filter(
            PairScore.guild_id == guild_id,
            or_(PairScore.pinger_id == discord_id, PairScore.pingee_id == discord_id),
        ).delete(synchronize_session=False),
        "pair_scores_history": PairScoresHistory.query.filter(
            PairScoresHistory.guild_id == guild_id,
            or_(
                PairScoresHistory.pinger_id == discord_id,
                PairScoresHistory.pingee_id == discord_id,
            ),
        ).delete(synchronize_session=False),
        "pair_lifetime": PairLifetime.query.filter(
            PairLifetime.guild_id == guild_id,
            or_(PairLifetime.pinger_id == discord_id, PairLifetime.pingee_id == discord_id),
        ).delete(synchronize_session=False),
        "behavior_metrics_rollup": BehaviorMetricsRollup.query.filter_by(
            guild_id=guild_id, user_id=discord_id
        ).delete(synchronize_session=False),
        "guild_metrics_contributions_daily": GuildMetricsContributionDaily.query.filter_by(
            guild_id=guild_id, user_id=discord_id
        ).delete(synchronize_session=False),
        "behavior_metrics_daily": BehaviorMetricDaily.query.filter_by(
            guild_id=guild_id, user_id=discord_id
        ).delete(synchronize_session=False),
        "user_behavior_metrics": UserBehaviorMetric.query.filter_by(
            guild_id=guild_id, discord_id=discord_id
        ).delete(synchronize_session=False),
        "behavioral_anomalies": BehavioralAnomaly.query.filter_by(
            guild_id=guild_id, discord_id=discord_id
        ).delete(synchronize_session=False),
    }
    db.session.flush()
    rebuilt = 0
    for day in affected_dates:
        rebuilt += int(_rebuild_guild_daily(guild_id, day))
    erased["guild_metrics_daily_rebuilt"] = rebuilt
    db.session.commit()
    return erased


def _latest_activity_by_member(guild_ids):
    """Latest recorded activity timestamp per (guild_id, user_id) across raw sources."""
    latest = {}
    if not guild_ids:
        return latest
    queries = (
        db.session.query(
            MessageRecord.guild_id, MessageRecord.discord_id, func.max(MessageRecord.created_at)
        )
        .filter(MessageRecord.guild_id.in_(guild_ids))
        .group_by(MessageRecord.guild_id, MessageRecord.discord_id),
        db.session.query(
            MessageRef.guild_id, MessageRef.author_id, func.max(MessageRef.created_at)
        )
        .filter(MessageRef.guild_id.in_(guild_ids))
        .group_by(MessageRef.guild_id, MessageRef.author_id),
        db.session.query(
            PingEvent.guild_id, PingEvent.pinger_id, func.max(PingEvent.created_at)
        )
        .filter(PingEvent.guild_id.in_(guild_ids))
        .group_by(PingEvent.guild_id, PingEvent.pinger_id),
        db.session.query(
            VoiceActivity.guild_id, VoiceActivity.discord_id, func.max(VoiceActivity.created_at)
        )
        .filter(VoiceActivity.guild_id.in_(guild_ids))
        .group_by(VoiceActivity.guild_id, VoiceActivity.discord_id),
    )
    for query in queries:
        for guild_id, user_id, ts in query.all():
            if ts is None:
                continue
            prev = latest.get((guild_id, user_id))
            if prev is None or ts > prev:
                latest[(guild_id, user_id)] = ts
    return latest


def departed_erased_members(guild_ids=None, now=None, grace_days=None):
    """Return `(guild_id, member_id)` eligible for departure erasure.

    A member qualifies only when their latest non-bot join/leave event is a
    `leave` older than `grace_days` AND no activity was observed after `leave_at`
    (protects members who rejoined while offline/during downtime).
    """
    if grace_days is None:
        grace_days = LEAVE_ERASURE_GRACE_DAYS
    if grace_days < 0:
        return set()
    now = now or datetime.utcnow()
    cutoff = now - timedelta(days=grace_days)

    ranked_q = db.session.query(
        MemberJoinLeave.guild_id,
        MemberJoinLeave.member_id,
        MemberJoinLeave.event_type,
        MemberJoinLeave.created_at,
        func.row_number()
        .over(
            partition_by=(MemberJoinLeave.guild_id, MemberJoinLeave.member_id),
            order_by=(
                MemberJoinLeave.created_at.desc(),
                MemberJoinLeave.id.desc(),
            ),
        )
        .label("rn"),
    ).filter(MemberJoinLeave.is_bot.is_(False))
    if guild_ids:
        ranked_q = ranked_q.filter(MemberJoinLeave.guild_id.in_(guild_ids))
    ranked = ranked_q.subquery()

    candidates = {}
    for guild_id, member_id, event_type, created_at in db.session.query(
        ranked.c.guild_id, ranked.c.member_id, ranked.c.event_type, ranked.c.created_at
    ).filter(ranked.c.rn == 1):
        if event_type == "leave" and created_at is not None and created_at <= cutoff:
            candidates[(guild_id, member_id)] = created_at

    if not candidates:
        return set()

    latest_activity = _latest_activity_by_member({g for g, _ in candidates})
    return {
        key
        for key, leave_at in candidates.items()
        if latest_activity.get(key) is None or latest_activity[key] <= leave_at
    }


def excluded_members(guild_ids=None, now=None, grace_days=None):
    """Combined set of `(guild_id, member_id)` excluded due to opt-out or departure erasure."""
    return opted_out_members(guild_ids) | departed_erased_members(
        guild_ids, now=now, grace_days=grace_days
    )


def erase_departed_members(now=None, grace_days=None):
    """Erase derived state for members whose leave grace period has expired.

    Reads each member's latest join/leave event and checks for newer post-leave
    activity so silent rejoins cancel erasure. `grace_days` < 0 disables policy.
    """
    if grace_days is None:
        grace_days = LEAVE_ERASURE_GRACE_DAYS
    if grace_days < 0:
        return {"erased": 0, "members": [], "policy": "disabled"}

    eligible = sorted(departed_erased_members(now=now, grace_days=grace_days))
    erased = []
    for guild_id, member_id in eligible:
        counts = erase_member_derived_state(guild_id, member_id)
        deleted_rows = sum(
            v for k, v in counts.items() if k != "guild_metrics_daily_rebuilt"
        )
        if deleted_rows > 0:
            erased.append({"guild_id": guild_id, "discord_id": member_id})
    return {"erased": len(erased), "members": erased}
