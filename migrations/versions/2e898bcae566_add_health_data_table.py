"""add health_data table

Revision ID: 2e898bcae566
Revises: abe29e3cf79d
Create Date: 2026-05-29 00:18:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = '2e898bcae566'
down_revision: Union[str, Sequence[str], None] = 'abe29e3cf79d'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'health_data',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('avg_daily_steps', sa.Integer(), nullable=True),
        sa.Column('avg_resting_hr', sa.Integer(), nullable=True),
        sa.Column('avg_active_minutes', sa.Integer(), nullable=True),
        sa.Column('source', sa.String(), nullable=True),
        sa.Column('recorded_at', sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_health_data_id'), 'health_data', ['id'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_health_data_id'), table_name='health_data')
    op.drop_table('health_data')
