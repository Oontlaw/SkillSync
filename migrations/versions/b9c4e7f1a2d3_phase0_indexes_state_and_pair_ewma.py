"""phase 0 composite indexes, pair_lifetime ewma columns, and app_state

Revision ID: b9c4e7f1a2d3
Revises: f3b8c1a9d2e4
Create Date: 2026-11-28 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


revision = "b9c4e7f1a2d3"
down_revision = "f3b8c1a9d2e4"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "app_state",
        sa.Column("key", sa.String(length=100), nullable=False),
        sa.Column("value", sa.Text(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.PrimaryKeyConstraint("key"),
    )

    op.add_column(
        "pair_lifetime",
        sa.Column("ewma_unaddressed_rate", sa.Float(), nullable=True),
    )
    op.add_column(
        "pair_lifetime",
        sa.Column("ewma_return_rate", sa.Float(), nullable=True),
    )
    op.add_column(
        "pair_lifetime",
        sa.Column("ewma_median_response_minutes", sa.Float(), nullable=True),
    )

    # Deduplicate guild_members before enforcing unique (guild_id, member_id)
    op.execute(
        """
        DELETE FROM guild_members gm
        USING guild_members newer
        WHERE gm.guild_id = newer.guild_id
          AND gm.member_id = newer.member_id
          AND gm.id < newer.id
        """
    )
    op.create_unique_constraint(
        "uq_guild_members_guild_member",
        "guild_members",
        ["guild_id", "member_id"],
    )
    op.create_index(
        "ix_guild_members_guild_online_seen",
        "guild_members",
        ["guild_id", "is_online", "last_seen_online"],
    )

    op.create_index(
        "ix_admin_corrections_worker_created",
        "admin_corrections",
        ["worker_id", "created_at"],
    )
    op.create_index(
        "ix_message_records_guild_created",
        "message_records",
        ["guild_id", "created_at"],
    )
    op.create_index(
        "ix_message_records_guild_discord_created",
        "message_records",
        ["guild_id", "discord_id", "created_at"],
    )
    op.create_index(
        "ix_mention_records_created_at",
        "mention_records",
        ["created_at"],
    )
    op.create_index(
        "ix_behavioral_anomalies_detected_cleared",
        "behavioral_anomalies",
        ["detected_at", "cleared_at"],
    )
    op.create_index(
        "ix_prediction_logs_model_time",
        "prediction_logs",
        ["model_name", "prediction_time"],
    )
    op.create_index(
        "ix_prediction_logs_pending_actual",
        "prediction_logs",
        ["model_name", "prediction_time"],
        postgresql_where=sa.text("actual_value IS NULL"),
    )
    op.create_index(
        "ix_voice_activity_created_at",
        "voice_activity",
        ["created_at"],
    )
    op.create_index(
        "ix_voice_activity_guild_created",
        "voice_activity",
        ["guild_id", "created_at"],
    )
    op.create_index(
        "ix_ping_join_events_created_at",
        "ping_join_events",
        ["created_at"],
    )
    op.create_index(
        "ix_burnout_risks_discord_detected",
        "burnout_risks",
        ["discord_id", "detected_at"],
    )
    op.create_index(
        "ix_ping_events_guild_pair_created",
        "ping_events",
        ["guild_id", "pinger_id", "pingee_id", "created_at"],
    )
    op.create_index(
        "ix_ping_events_pending_created",
        "ping_events",
        ["created_at"],
        postgresql_where=sa.text("addressed IS NULL"),
    )
    op.create_index(
        "ix_message_refs_guild_author_created",
        "message_refs",
        ["guild_id", "author_id", "created_at"],
    )
    op.create_index(
        "ix_user_behavior_state_last_updated",
        "user_behavior_state",
        ["last_updated_date"],
    )


def downgrade():
    op.drop_index("ix_user_behavior_state_last_updated", table_name="user_behavior_state")
    op.drop_index("ix_message_refs_guild_author_created", table_name="message_refs")
    op.drop_index("ix_ping_events_pending_created", table_name="ping_events")
    op.drop_index("ix_ping_events_guild_pair_created", table_name="ping_events")
    op.drop_index("ix_burnout_risks_discord_detected", table_name="burnout_risks")
    op.drop_index("ix_ping_join_events_created_at", table_name="ping_join_events")
    op.drop_index("ix_voice_activity_guild_created", table_name="voice_activity")
    op.drop_index("ix_voice_activity_created_at", table_name="voice_activity")
    op.drop_index("ix_prediction_logs_pending_actual", table_name="prediction_logs")
    op.drop_index("ix_prediction_logs_model_time", table_name="prediction_logs")
    op.drop_index(
        "ix_behavioral_anomalies_detected_cleared", table_name="behavioral_anomalies"
    )
    op.drop_index("ix_mention_records_created_at", table_name="mention_records")
    op.drop_index(
        "ix_message_records_guild_discord_created", table_name="message_records"
    )
    op.drop_index("ix_message_records_guild_created", table_name="message_records")
    op.drop_index("ix_admin_corrections_worker_created", table_name="admin_corrections")
    op.drop_index("ix_guild_members_guild_online_seen", table_name="guild_members")
    op.drop_constraint(
        "uq_guild_members_guild_member", "guild_members", type_="unique"
    )
    op.drop_column("pair_lifetime", "ewma_median_response_minutes")
    op.drop_column("pair_lifetime", "ewma_return_rate")
    op.drop_column("pair_lifetime", "ewma_unaddressed_rate")
    op.drop_table("app_state")
