from importlib import import_module
from uuid import UUID, uuid4

from alembic.migration import MigrationContext
from alembic.operations import Operations
import sqlalchemy as sa

migration = import_module(
    "gpustack.migrations.versions.2026_12_27_1100-a82e5cd71f39_gpu_instance_identity"
)


def test_identity_backfill_resumes_and_preserves_legacy_rows():
    with (
        sa.create_engine("sqlite://").begin() as conn,
        Operations.context(MigrationContext.configure(conn)),
    ):
        # Interrupted after assigning the first environment.
        conn.exec_driver_sql(
            "CREATE TABLE gpu_instances (id INTEGER PRIMARY KEY, spec TEXT, "
            "environment_id VARCHAR(32))"
        )
        existing = uuid4().hex
        conn.exec_driver_sql(
            "INSERT INTO gpu_instances VALUES (?, ?, ?)",
            [(i, "legacy", existing if i == 1 else None) for i in range(1, 503)],
        )
        query = "SELECT id, spec, environment_id, run_id FROM gpu_instances ORDER BY id"
        migration.upgrade()
        rows = conn.exec_driver_sql(query).all()
        migration.upgrade()
        assert conn.exec_driver_sql(query).all() == rows
        assert len(rows) == 502 and rows[0].environment_id == existing
        assert all(r.spec == "legacy" for r in rows)
        ids = {value for row in rows for value in (row.environment_id, row.run_id)}
        assert len(ids) == 2 * len(rows) and all(UUID(hex=v).version == 4 for v in ids)
        schema = sa.inspect(conn)
        for name in ("environment_id", "run_id"):
            column = next(
                c for c in schema.get_columns("gpu_instances") if c["name"] == name
            )
            assert not column["nullable"]
            assert any(
                i["unique"] and i["column_names"] == [name]
                for i in schema.get_indexes("gpu_instances")
            )
        migration.downgrade()
        migration.downgrade()
        assert conn.exec_driver_sql(
            "SELECT * FROM gpu_instances ORDER BY id"
        ).all() == [(r.id, r.spec) for r in rows]
