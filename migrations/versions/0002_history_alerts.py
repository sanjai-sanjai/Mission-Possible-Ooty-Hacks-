"""history visits, alerts and app settings (live camera / video / alerts tabs)

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-19 22:10:00
"""
from alembic import op
import sqlalchemy as sa

revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table('visits',
    sa.Column('id', sa.String(length=40), nullable=False),
    sa.Column('source', sa.String(length=8), nullable=False),
    sa.Column('folder', sa.Text(), nullable=False),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.Column('taxon_id', sa.Integer(), nullable=True),
    sa.Column('species', sa.String(length=160), nullable=True),
    sa.Column('common', sa.String(length=160), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('decision', sa.String(length=48), nullable=True),
    sa.Column('danger', sa.Boolean(), nullable=False),
    sa.Column('started_at', sa.DateTime(), nullable=False),
    sa.Column('last_seen', sa.DateTime(), nullable=True),
    sa.Column('duration_s', sa.Float(), nullable=True),
    sa.Column('has_audio', sa.Boolean(), nullable=True),
    sa.Column('observation_id', sa.String(length=64), nullable=True),
    sa.Column('original_name', sa.Text(), nullable=True),
    sa.Column('steps', sa.JSON(), nullable=False),
    sa.Column('result', sa.JSON(), nullable=False),
    sa.Column('live', sa.JSON(), nullable=False),
    sa.Column('error', sa.Text(), nullable=True),
    sa.Column('updated', sa.DateTime(), nullable=False),
    sa.PrimaryKeyConstraint('id'))
    op.create_index('ix_visits_source', 'visits', ['source'])
    op.create_index('ix_visits_status', 'visits', ['status'])
    op.create_index('ix_visits_taxon_id', 'visits', ['taxon_id'])
    op.create_index('ix_visits_started_at', 'visits', ['started_at'])
    op.create_table('alerts',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('visit_id', sa.String(length=40), nullable=True),
    sa.Column('taxon_id', sa.Integer(), nullable=True),
    sa.Column('species', sa.String(length=160), nullable=True),
    sa.Column('common', sa.String(length=160), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('screenshot', sa.Text(), nullable=True),
    sa.Column('created', sa.DateTime(), nullable=False),
    sa.Column('read', sa.Boolean(), nullable=False),
    sa.Column('acknowledged', sa.Boolean(), nullable=False),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('visit_id'))
    op.create_index('ix_alerts_created', 'alerts', ['created'])
    op.create_table('app_settings',
    sa.Column('key', sa.String(length=64), nullable=False),
    sa.Column('value', sa.JSON(), nullable=False),
    sa.Column('updated', sa.DateTime(), nullable=False),
    sa.PrimaryKeyConstraint('key'))


def downgrade():
    op.drop_table('app_settings')
    op.drop_index('ix_alerts_created', 'alerts')
    op.drop_table('alerts')
    for ix in ('ix_visits_started_at', 'ix_visits_taxon_id', 'ix_visits_status', 'ix_visits_source'):
        op.drop_index(ix, 'visits')
    op.drop_table('visits')
