"""Keep private save requests and their verified heads off instance events."""

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import table_exists
from gpustack.schemas.common import UTCDateTime

revision = 'd75f9d01ce28'
down_revision = 'd88e5f7102a9'
branch_labels = None
depends_on = None

_TABLE = 'gpu_instance_versions'


def upgrade() -> None:
    if not table_exists(_TABLE):
        fk = sa.ForeignKey('gpu_instances.id', ondelete='CASCADE')
        op.create_table(
            _TABLE,
            sa.Column('instance_id', sa.Integer(), fk, primary_key=True, autoincrement=False),
            sa.Column('cluster_id', sa.Integer(), nullable=False),
            sa.Column('owner_principal_id', sa.Integer(), nullable=False),
            sa.Column('environment_id', sa.String(32), nullable=False),
            sa.Column('run_id', sa.String(32), nullable=False),
            sa.Column('request_id', sa.String(32), nullable=False),
            sa.Column('version', sa.BigInteger(), nullable=False),
            sa.Column('base_digest', sa.String(71), nullable=False),
            sa.Column('architecture', sa.String(16), nullable=False),
            sa.Column('parent_digest', sa.String(71)),
            sa.Column('save_state', sa.String(16), nullable=False),
            sa.Column('error_code', sa.String(16)),
            sa.Column('head', sa.JSON()),
            sa.Column('confirmed_at', UTCDateTime()),
        )


def downgrade() -> None:
    if table_exists(_TABLE):
        op.drop_table(_TABLE)
