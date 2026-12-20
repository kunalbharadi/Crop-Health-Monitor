"""Agricultural recommendations, follow-up outcome tracking, and farmer/expert separation (Phase 5)."""
from alembic import op

revision = "0012_recommendations_followup"
down_revision = "0011_disease_assessments"


def upgrade():
    op.execute("""
        ALTER TABLE inspections
        ADD COLUMN observation_source text NOT NULL DEFAULT 'farmer' CHECK (
            observation_source IN ('farmer', 'expert')
        ),
        ADD COLUMN expert_name text
    """)

    op.execute("""
        CREATE TABLE recommendations (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            farm_id uuid NOT NULL REFERENCES farms(id) ON DELETE CASCADE,
            analysis_id uuid REFERENCES analyses(id) ON DELETE SET NULL,
            disease_assessment_id uuid REFERENCES disease_assessments(id) ON DELETE SET NULL,
            dedup_key text NOT NULL,
            related_zone text,
            category text NOT NULL,
            priority text NOT NULL CHECK (priority IN ('high', 'medium', 'low', 'info')),
            recommended_action text NOT NULL,
            reason text NOT NULL,
            supporting_evidence jsonb NOT NULL DEFAULT '[]'::jsonb,
            expert_verification_necessary boolean NOT NULL DEFAULT false,
            status text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'completed', 'dismissed')),
            completed_at timestamptz,
            farmer_feedback text,
            visible_symptoms text,
            follow_up_photo_assessment_id uuid REFERENCES disease_assessments(id) ON DELETE SET NULL,
            expert_confirmed boolean NOT NULL DEFAULT false,
            expert_notes text,
            expert_confirmed_at timestamptz,
            outcome_status text NOT NULL DEFAULT 'unverified_outcome' CHECK (
                outcome_status IN (
                    'improving',
                    'no_significant_change',
                    'further_deterioration',
                    'unverified_outcome'
                )
            ),
            baseline_ndvi_at_issue double precision,
            latest_followup_ndvi double precision,
            outcome_checked_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (farm_id, dedup_key)
        )
    """)
    op.create_index("ix_recommendations_farm_created", "recommendations", ["farm_id", "created_at"])


def downgrade():
    op.drop_table("recommendations")
    op.execute("""
        ALTER TABLE inspections
        DROP COLUMN IF EXISTS expert_name,
        DROP COLUMN IF EXISTS observation_source
    """)
