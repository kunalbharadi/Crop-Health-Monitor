"""Separate crop disease leaf-image assessments table (Phase 4)."""
from alembic import op

revision = "0011_disease_assessments"
down_revision = "0010_allow_three_corner_polygons"


def upgrade():
    op.execute("""
        CREATE TABLE disease_assessments (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            farmer_id uuid NOT NULL REFERENCES farmers(id) ON DELETE CASCADE,
            farm_id uuid REFERENCES farms(id) ON DELETE SET NULL,
            analysis_id uuid REFERENCES analyses(id) ON DELETE SET NULL,
            zone_label text,
            crop_type text NOT NULL,
            plant_part text NOT NULL CHECK (
                plant_part IN ('leaf', 'stem', 'fruit_pod', 'whole_plant')
            ),
            symptoms text,
            image_filename text NOT NULL,
            image_path text NOT NULL,
            image_sha256 text NOT NULL,
            image_meta jsonb NOT NULL DEFAULT '{}'::jsonb,
            quality_report jsonb NOT NULL DEFAULT '{}'::jsonb,
            prediction_result jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    op.create_index("ix_disease_farmer_created", "disease_assessments", ["farmer_id", "created_at"])
    op.create_index("ix_disease_farm_created", "disease_assessments", ["farm_id", "created_at"])


def downgrade():
    op.drop_table("disease_assessments")
