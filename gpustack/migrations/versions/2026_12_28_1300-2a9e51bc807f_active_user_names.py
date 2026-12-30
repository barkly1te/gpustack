"""Enforce the active USER namespace on MySQL-family databases."""

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import index_exists

revision = '2a9e51bc807f'
down_revision = 'd88e5f7102a9'
branch_labels = None
depends_on = None

_INDEX = 'uix_principals_active_user_name'


def upgrade():
    bind = op.get_bind()
    if bind.dialect.name != 'mysql' or index_exists('principals', _INDEX):
        return
    duplicates = bind.execute(sa.text(
        "SELECT 1 FROM principals WHERE kind = 'USER' AND deleted_at IS NULL "
        "AND name IS NOT NULL GROUP BY name HAVING COUNT(*) > 1 LIMIT 1"
    )).first()
    if duplicates:
        raise RuntimeError("Resolve duplicate active USER names before retrying this migration")
    name = next(c for c in sa.inspect(bind).get_columns('principals') if c['name'] == 'name')
    name_type = bind.dialect.type_compiler.process(name['type'])
    # A generated NULL exempts deleted accounts, organizations and system identities.
    # Add the column and its unique index together so concurrent writes cannot
    # leave a partially installed constraint if validation fails.
    op.execute(sa.text(
        f"ALTER TABLE principals ADD COLUMN active_user_name {name_type} "
        "GENERATED ALWAYS AS (CASE WHEN kind = 'USER' AND deleted_at IS NULL "
        "THEN name ELSE NULL END) STORED, "
        f"ADD UNIQUE INDEX {_INDEX} (active_user_name)"
    ))


def downgrade():
    if op.get_bind().dialect.name == 'mysql' and index_exists('principals', _INDEX):
        op.execute(sa.text(
            f"ALTER TABLE principals DROP INDEX {_INDEX}, DROP COLUMN active_user_name"
        ))
