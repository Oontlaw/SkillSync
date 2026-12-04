"""Phase 2 ML & Graph ML regression tests."""

import json
from datetime import date, datetime, timedelta

from database import (
    BehavioralAnomaly,
    BehaviorMetricDaily,
    BurnoutRisk,
    GuildInfo,
    GuildMember,
    GuildMetricsDaily,
    MemberJoinLeave,
    MessageRecord,
    Organisation,
    PairLifetime,
    PairScore,
    PairScoresHistory,
    PingEvent,
    PredictionLog,
    ScoreLog,
    Task,
    UserBehaviorBaseline,
    UserBehaviorState,
    Worker,
    WorkerIdentity,
    db,
)


def test_calendar_series_gap_padding_and_user_baseline_drift_gate(app):
    from ml.features import guild_calendar_series, update_user_baselines

    with app.app_context():
        gid = "g-cal"
        db.session.add(GuildInfo(guild_id=gid, name="Calendar Test"))
        d1 = date.today() - timedelta(days=5)
        d3 = date.today() - timedelta(days=3)
        db.session.add_all([
            GuildMetricsDaily(guild_id=gid, date=d1, active_users=2, messages=20),
            GuildMetricsDaily(guild_id=gid, date=d3, active_users=2, messages=30),
        ])
        # User with high lifetime msgs, but only 2 recent messages (<10 gate -> not drifting)
        db.session.add(
            UserBehaviorState(
                guild_id=gid,
                discord_id="u-quiet",
                n_days=20,
                mean_daily_messages=5.0,
                m2_daily_messages=40.0,
                hourly_profile=[1.0 / 24.0] * 24,
                ewma_message_length=12.0,
                ewma_off_hours_ratio=0.1,
                lifetime_messages=100,
                lifetime_pings=5,
                lifetime_voice_hours=0.0,
                last_updated_date=date.today() - timedelta(days=1),
                schema_version=1,
            )
        )
        day_yest = date.today() - timedelta(days=1)
        slice_24 = [0] * 24
        slice_24[2] = 2
        db.session.add(
            BehaviorMetricDaily(
                guild_id=gid,
                user_id="u-quiet",
                date=day_yest,
                messages=2,
                extra=json.dumps({"day_hourly_24": slice_24}),
            )
        )
        db.session.commit()

        series = guild_calendar_series(gid, days=10, include_today=False)
        gap_days = [row for row in series if row["is_gap_day"]]
        assert len(gap_days) >= 1

        update_user_baselines()
        bl = UserBehaviorBaseline.query.filter_by(guild_id=gid, discord_id="u-quiet").one()
        assert bl.pattern_drift == 0.0
        assert bl.is_drifting is False


def test_community_prior_respects_consent_and_day_zero_state(app):
    from ml.features import community_prior_for_worker

    with app.app_context():
        org = Organisation(name="Org", slug="org-prior", api_key="org-prior-key")
        db.session.add(org)
        db.session.flush()
        w = Worker(name="DayZero", email="dz@example.com", discord_id="dz1")
        db.session.add(w)
        db.session.flush()
        ident = WorkerIdentity(
            org_id=org.id, worker_id=w.id, discord_id="dz1",
            consent_community_prior=False, is_active=True,
        )
        db.session.add(ident)
        db.session.add(
            UserBehaviorState(
                guild_id="g1", discord_id="dz1", n_days=10,
                mean_daily_messages=8.0, m2_daily_messages=16.0,
                hourly_profile=[1.0 / 24.0] * 24, ewma_off_hours_ratio=0.2,
                lifetime_messages=80, last_updated_date=date.today() - timedelta(days=40),
                schema_version=1,
            )
        )
        db.session.commit()

        # Denied consent returns None even when lifetime data exists
        assert community_prior_for_worker(w.id) is None

        # Granted consent returns lifetime prior even with zero recent 30d messages
        ident.consent_community_prior = True
        db.session.commit()
        prior = community_prior_for_worker(w.id)
        assert prior is not None
        assert set(prior.keys()) == {
            "activity_consistency", "off_hours_ratio", "anomaly_rate",
            "score_trajectory", "recent_activity_ratio",
        }


def test_growth_detects_leave_spikes_without_keyerror_and_predicts_7d(app, monkeypatch, tmp_path):
    from ml import growth

    monkeypatch.setattr(growth, "MODELS_DIR", str(tmp_path))
    with app.app_context():
        gid = "g-growth"
        db.session.add(GuildInfo(guild_id=gid, name="Growth"))
        base = date.today() - timedelta(days=20)
        for i in range(18):
            d = base + timedelta(days=i)
            db.session.add(
                GuildMetricsDaily(
                    guild_id=gid, date=d, active_users=5, messages=50,
                    joins=2, leaves=20 if i == 15 else 1,
                )
            )
        db.session.commit()

        anomalies = growth.detect_anomalous_growth(gid, days=30)
        assert any("leave_spike" in reason for a in anomalies for reason in a["reasons"])

        res = growth.train(gid, days=None)
        assert res["status"] == "trained"
        pred = growth.predict_next_7d(gid)
        assert pred is not None and len(pred["hourly"]) == 168


def test_burnout_feedback_maps_display_labels_and_reversal_aliases(app):
    from ml import burnout

    with app.app_context():
        db.session.add(GuildInfo(guild_id="gb", name="Burn"))
        w = Worker(name="Mod", email="mod@example.com", discord_id="m1")
        db.session.add(w)
        db.session.flush()
        db.session.add(
            BurnoutRisk(
                worker_id=w.id, discord_id="m1", name="Mod", score=60,
                signals=json.dumps(["frequent_anomalies", "increasing_reversals"]),
                feedback="confirmed", feedback_at=datetime.utcnow(),
            )
        )
        db.session.add(
            BurnoutRisk(
                worker_id=w.id + 1, discord_id="m2", name="Other", score=55,
                signals=json.dumps(["frequent_anomalies", "increasing_reversals"]),
                feedback="confirmed", feedback_at=datetime.utcnow(),
            )
        )
        db.session.add_all([
            ScoreLog(worker_id=w.id, change=-10, reason="Ban reversed by admin", source="discord"),
            ScoreLog(worker_id=w.id, change=5, reason="Mod ban", source="discord"),
        ])
        db.session.commit()

        eff = burnout._effective_signal_weights()
        assert eff["anomaly_freq"] > burnout.SIGNAL_WEIGHTS["anomaly_freq"]
        sigs, _ = burnout._compute_signal_scores("m1", w.id)
        assert sigs["reversal_rate"] > 0.0


def test_work_anomaly_dedup_and_streak_collapse_guard(app, monkeypatch, tmp_path):
    from ml import work_anomaly
    from ml.work_features import work_feature_vector_for_worker

    monkeypatch.setattr(work_anomaly, "MODELS_DIR", str(tmp_path))
    with app.app_context():
        org = Organisation(name="WOrg", slug="w-org", api_key="w-org-key")
        db.session.add(org)
        db.session.flush()
        workers = []
        for i in range(4):
            w = Worker(name=f"W{i}", email=f"w{i}@example.com", score=100.0)
            db.session.add(w)
            db.session.flush()
            db.session.add(WorkerIdentity(org_id=org.id, worker_id=w.id, is_active=True))
            # Worker 0 has 10 missed tasks (extreme outlier), workers 1..3 complete on time
            for j in range(4):
                db.session.add(
                    Task(
                        worker_id=w.id,
                        title=f"T-{i}-{j}",
                        status="missed" if i == 0 else "completed",
                        priority="high" if i == 0 else "low",
                        assigned_at=datetime.utcnow() - timedelta(days=5 + j),
                        completed_at=None if i == 0 else datetime.utcnow() - timedelta(days=4 + j),
                    )
                )
            workers.append(w)
        db.session.commit()

        # Worker with <7 completions and streak == 0 should NOT trigger streak_collapse
        burn = work_anomaly.detect_work_burnout(workers[0].id, org.id)
        assert "streak_collapse" not in burn["signals"]
        assert work_feature_vector_for_worker(workers[0].id, org.id).shape == (15,)

        # Fake anomaly predict to guarantee idempotent BehavioralAnomaly + ScoreLog dedup
        monkeypatch.setattr(
            work_anomaly,
            "predict",
            lambda wid, oid: {"worker_id": wid, "anomaly_score": -0.2, "is_anomaly": wid == workers[0].id, "severity": "high", "features": []},
        )
        first = work_anomaly.run_org_scan(org.id)
        second = work_anomaly.run_org_scan(org.id)
        assert len(first) == 1 and not first[0].get("deduplicated")
        assert len(second) == 1 and second[0].get("deduplicated") is True
        assert BehavioralAnomaly.query.filter_by(anomaly_type="work_anomaly").count() == 1
        assert ScoreLog.query.filter_by(worker_id=workers[0].id).count() == 1


def test_graph_ml_roles_shifts_fade_and_privacy_isolation(app, monkeypatch, tmp_path):
    from ml import graph_ml
    from tests.conftest import login_discord

    monkeypatch.setattr(graph_ml, "MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(graph_ml, "GRAPH_FADE_PATH", str(tmp_path / "graph_fade.joblib"))

    with app.app_context():
        gid = "g-ml"
        db.session.add(GuildInfo(guild_id=gid, name="Graph ML"))
        # Seed monthly history with some steady pairs and some fading pairs
        m1, m2, m3 = date(2026, 8, 1), date(2026, 9, 1), date(2026, 10, 1)
        for idx in range(18):
            a, b = f"U{idx}", f"V{idx}"
            is_fade = idx % 3 == 0
            db.session.add(
                PairScoresHistory(
                    guild_id=gid, pinger_id=a, pingee_id=b, month=m1,
                    sample_size=20, affinity_score=0.5, return_rate=0.8,
                    median_response_minutes=5.0, conversations=4, finalized=True,
                )
            )
            db.session.add(
                PairScoresHistory(
                    guild_id=gid, pinger_id=a, pingee_id=b, month=m2,
                    sample_size=2 if is_fade else 18,
                    affinity_score=0.1 if is_fade else 0.55,
                    return_rate=0.2 if is_fade else 0.85,
                    median_response_minutes=25.0 if is_fade else 4.0,
                    conversations=1 if is_fade else 5, finalized=True,
                )
            )
            db.session.add(
                PairScoresHistory(
                    guild_id=gid, pinger_id=a, pingee_id=b, month=m3,
                    sample_size=1 if is_fade else 16,
                    affinity_score=0.05 if is_fade else 0.6,
                    return_rate=0.1 if is_fade else 0.9,
                    median_response_minutes=30.0 if is_fade else 4.0,
                    conversations=1 if is_fade else 4, finalized=True,
                )
            )

        # Seed active PairScore + PairLifetime + UserBehaviorState for /interaction-graph/data
        for i, u in enumerate(["U0", "U1", "U2", "U3"]):
            db.session.add(GuildMember(guild_id=gid, member_id=u, name=u, total_messages=20))
            db.session.add(UserBehaviorState(
                guild_id=gid, discord_id=u, n_days=10, mean_daily_messages=5.0,
                m2_daily_messages=10.0, lifetime_messages=50 + i * 10, schema_version=1,
            ))
        for u, v in [("U0", "U1"), ("U1", "U2"), ("U2", "U3"), ("U0", "U3")]:
            db.session.add(PairScore(
                guild_id=gid, pinger_id=u, pingee_id=v, affinity_score=0.3,
                unaddressed_rate=0.1, sample_size=15, median_response_minutes=20.0,
                conversations=3,
            ))
            db.session.add(PairLifetime(
                guild_id=gid, pinger_id=u, pingee_id=v,
                decayed_edge_weight=10.0, lifetime_ping_count=40,
                peak_affinity=0.7, ewma_median_response_minutes=4.0, ewma_return_rate=0.8,
            ))
        db.session.commit()

        train_res = graph_ml.train_fade_model()
        assert train_res["status"] == "trained"

    client = app.test_client()
    login_discord(client, [gid])
    resp = client.get(f"/interaction-graph/data?guild_id={gid}")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["ml"]["roles_assigned"] is True
    assert body["ml"]["fade_model_active"] is True
    assert all("collab_role" in n for n in body["nodes"])
    for lk in body["links"]:
        assert "shift_label" in lk and "fade_risk" in lk
        assert "unaddressed_rate" not in lk  # admin-only separation preserved
