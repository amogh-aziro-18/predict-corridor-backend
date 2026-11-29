"""Composite index for latest-telemetry lookups (report/dashboard speed).

Revision ID: 0010_telemetry_latest_index
Revises: 0009_asset_dependencies
Create Date: 2026-11-29

Supports LATERAL LIMIT-1 seeks on (sensor_id, metric_key, recorded_at DESC)
used by TelemetryRepository.latest_rows under multi-million-row history.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0010_telemetry_latest_index"
down_revision: str | None = "0009_asset_dependencies"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "ix_telemetry_sensor_metric_recorded_at",
        "telemetry",
        ["sensor_id", "metric_key", "recorded_at"],
        unique=False,
        postgresql_ops={"recorded_at": "DESC"},
    )


def downgrade() -> None:
    op.drop_index("ix_telemetry_sensor_metric_recorded_at", table_name="telemetry")
