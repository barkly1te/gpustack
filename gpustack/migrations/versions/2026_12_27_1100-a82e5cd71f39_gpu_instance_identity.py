"""Assign stable environment and initial run identities before launch tracking."""

from uuid import uuid4

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import column_exists, index_exists, table_exists

revision = 'a82e5cd71f39'
down_revision = '7db18c6f235a'
branch_labels = None
depends_on = None

_TABLE = 'gpu_instances'
_COLUMNS = ('environment_id', 'run_id')


def upgrade() -> None:
    if not table_exists(_TABLE):
        return
    conn = op.get_bind()
    for name in _COLUMNS:
        if not column_exists(_TABLE, name):
            op.add_column(_TABLE, sa.Column(name, sa.String(32), nullable=True))

        # Never derive identity from the image, name, or user-supplied env.
        # Resume interrupted upgrades without changing already assigned IDs.
        table = sa.table(_TABLE, sa.column('id', sa.Integer), sa.column(name, sa.String(32)))
        missing = table.c[name].is_(None)
        batch = sa.select(table.c.id).where(missing).order_by(table.c.id).limit(500)
        fill = table.update().where(missing, table.c.id == sa.bindparam('row_id')).values(
            {name: sa.bindparam('new_id')}
        )
        while ids := conn.execute(batch).scalars().all():
            conn.execute(fill, [{'row_id': i, 'new_id': uuid4().hex} for i in ids])

        columns = sa.inspect(conn).get_columns(_TABLE)
        if any(c['name'] == name and c['nullable'] for c in columns):
            with op.batch_alter_table(_TABLE) as ops:
                ops.alter_column(name, existing_type=sa.String(32), nullable=False)
        index = f'ix_{_TABLE}_{name}'
        if not index_exists(_TABLE, index):
            op.create_index(index, _TABLE, [name], unique=True)


def downgrade() -> None:
    if not table_exists(_TABLE):
        return
    for name in reversed(_COLUMNS):
        index = f'ix_{_TABLE}_{name}'
        if index_exists(_TABLE, index):
            op.drop_index(index, table_name=_TABLE)
        if column_exists(_TABLE, name):
            op.drop_column(_TABLE, name)
