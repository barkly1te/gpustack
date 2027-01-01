"""Store private record-only checkpoints without modifying running instances."""

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import table_exists

revision = 'c1a84e3b752d'
down_revision = 'd88e5f7102a9'
branch_labels = None
depends_on = None

_TABLE = 'gpu_instance_idle_records'


def upgrade() -> None:
    if table_exists(_TABLE) or not table_exists('gpu_instances'):
        return
    op.create_table(
        _TABLE,
        sa.Column(
            'instance_id', sa.Integer(),
            sa.ForeignKey('gpu_instances.id', ondelete='CASCADE'), primary_key=True,
        ),
        sa.Column('payload', sa.JSON(), nullable=False),
    )


def downgrade() -> None:
    if table_exists(_TABLE):
        op.drop_table(_TABLE)
