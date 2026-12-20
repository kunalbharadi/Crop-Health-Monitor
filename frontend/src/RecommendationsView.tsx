import { useCallback, useEffect, useState } from 'react'
import { CheckCircle2, ClipboardCheck, RefreshCw, ShieldCheck } from 'lucide-react'
import {
  api,
  type DiseaseAssessment,
  type Farm,
  type Lang,
  type RecommendationItem,
  type RecommendationsPayload,
} from './api'

const REC_COPY: Record<
  Lang,
  {
    eyebrow: string
    heading: string
    subtitle: string
    refreshBtn: string
    summaryTitle: string
    listTitle: string
  }
> = {
  en: {
    eyebrow: 'EVIDENCE-BASED ACTION & FOLLOW-UP',
    heading: 'Recommendations & Follow-Up',
    subtitle:
      'Practical next steps built from zone priorities, weather, field visits, and separate leaf photo checks — works even without AI/LLM.',
    refreshBtn: 'Refresh recommendations',
    summaryTitle: '7-Point Field Decision Summary',
    listTitle: 'Actionable recommendations & follow-up tracking',
  },
  mr: {
    eyebrow: 'पुराव्यावर आधारित शिफारसी आणि पाठपुरावा',
    heading: 'शिफारसी आणि पुढील तपासणी',
    subtitle:
      'विभाग प्राधान्य, हवामान, शेत पाहणी आणि पान फोटो तपासणीवरून तयार केलेली पुढील पावले — AI शिवायही कार्यरत.',
    refreshBtn: 'शिफारसी अद्यतनित करा',
    summaryTitle: '७-मुद्द्यांचा शेत निर्णय सारांश',
    listTitle: 'कृती शिफारसी आणि पाठपुरावा स्थिती',
  },
  hi: {
    eyebrow: 'प्रमाण-आधारित सुझाव और अनुवर्ती निगरानी',
    heading: 'कृषि सुझाव और फॉलो-अप',
    subtitle:
      'ज़ोन प्राथमिकता, मौसम, खेत निरीक्षण और अलग पत्ती फोटो जांच से बने व्यावहारिक कदम — बिना AI/LLM के भी उपलब्ध।',
    refreshBtn: 'सुझाव रीफ्रेश करें',
    summaryTitle: '7-बिंदु खेत निर्णय सारांश',
    listTitle: 'कार्रवाई सुझाव और अनुवर्ती स्थिति',
  },
}

const OUTCOME_LABELS: Record<RecommendationItem['outcome_status'], string> = {
  improving: 'Improving (satellite follow-up)',
  no_significant_change: 'No significant change',
  further_deterioration: 'Further deterioration',
  unverified_outcome: 'Unverified outcome',
}

export default function RecommendationsView({
  farm,
  lang,
}: {
  farm: Farm
  lang: Lang
}) {
  const copy = REC_COPY[lang]
  const [payload, setPayload] = useState<RecommendationsPayload | null>(null)
  const [photos, setPhotos] = useState<DiseaseAssessment[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [editingId, setEditingId] = useState<string | null>(null)
  const [feedback, setFeedback] = useState('')
  const [symptoms, setSymptoms] = useState('')
  const [photoId, setPhotoId] = useState('')
  const [expertConfirmed, setExpertConfirmed] = useState(false)
  const [expertNotes, setExpertNotes] = useState('')
  const [savingId, setSavingId] = useState<string | null>(null)

  const loadAll = useCallback(
    async (regenerate = false) => {
      setBusy(true)
      setError('')
      try {
        const [recRes, photoList] = await Promise.all([
          regenerate
            ? api<RecommendationsPayload>(`/farms/${farm.id}/recommendations/generate`, 'POST', {})
            : api<RecommendationsPayload>(`/farms/${farm.id}/recommendations`),
          api<DiseaseAssessment[]>(`/disease/assessments?farm_id=${farm.id}`).catch(() => [] as DiseaseAssessment[]),
        ])
        setPayload(recRes)
        setPhotos(photoList)
      } catch (e) {
        setError((e as Error).message)
      } finally {
        setBusy(false)
      }
    },
    [farm.id]
  )

  useEffect(() => {
    setEditingId(null)
    void loadAll(false)
  }, [loadAll])

  function startEdit(rec: RecommendationItem) {
    setEditingId(rec.id)
    setFeedback(rec.farmer_feedback || '')
    setSymptoms(rec.visible_symptoms || '')
    setPhotoId(rec.follow_up_photo_assessment_id || '')
    setExpertConfirmed(rec.expert_confirmed)
    setExpertNotes(rec.expert_notes || '')
  }

  async function saveFollowUp(rec: RecommendationItem, markCompleted: boolean) {
    setSavingId(rec.id)
    setError('')
    try {
      const updated = await api<RecommendationItem>(`/recommendations/${rec.id}/followup`, 'PATCH', {
        status: markCompleted ? 'completed' : rec.status,
        farmer_feedback: feedback.trim() || null,
        visible_symptoms: symptoms.trim() || null,
        follow_up_photo_assessment_id: photoId || null,
        expert_confirmed: expertConfirmed,
        expert_notes: expertNotes.trim() || null,
      })
      setPayload(prev =>
        prev
          ? {
              ...prev,
              recommendations: prev.recommendations.map(r => (r.id === updated.id ? updated : r)),
            }
          : prev
      )
      setEditingId(null)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setSavingId(null)
    }
  }

  const q = payload?.seven_question_summary

  return (
    <section className="panel" aria-labelledby="rec-heading">
      <div className="sat-header">
        <div>
          <p className="eyebrow">{copy.eyebrow}</p>
          <h1 id="rec-heading">{copy.heading}</h1>
          <p className="sat-subtitle">
            {copy.subtitle} ({farm.name})
          </p>
        </div>
        <button type="button" className="secondary" onClick={() => void loadAll(true)} disabled={busy}>
          <RefreshCw size={15} aria-hidden="true" /> {busy ? 'Updating…' : copy.refreshBtn}
        </button>
      </div>

      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}

      {q && (
        <div className="sat-provenance-banner" style={{ marginBottom: 18 }}>
          <strong>{copy.summaryTitle}</strong>
          <ul style={{ marginTop: 8, display: 'grid', gap: 4 }}>
            <li><strong>1. What was detected:</strong> {q.what_was_detected}</li>
            <li><strong>2. Where detected:</strong> {q.where_detected}</li>
            <li><strong>3. Inspect first:</strong> {q.inspect_first}</li>
            <li><strong>4. Why it needs attention:</strong> {q.why_attention_needed}</li>
            <li><strong>5. Possible causes:</strong> {q.possible_causes.join(' · ')}</li>
            <li><strong>6. What to physically check:</strong> {q.physical_checks.join(' · ')}</li>
            <li><strong>7. What to do next:</strong> {q.what_to_do_next}</li>
          </ul>
          {payload && (
            <small className="hint" style={{ display: 'block', marginTop: 8 }}>
              Observations: {payload.follow_up_summary.farmer_observations_count} farmer note(s) ·{' '}
              {payload.follow_up_summary.expert_verified_observations_count} expert-confirmed ·{' '}
              {payload.follow_up_summary.disease_photos_count} leaf photo(s).{' '}
              {payload.follow_up_summary.separation_note}
            </small>
          )}
        </div>
      )}

      {payload && (
        <div className="visit-history">
          <h3>
            <ClipboardCheck size={17} aria-hidden="true" /> {copy.listTitle} ({payload.recommendations.length})
          </h3>
          <ol className="visit-list">
            {payload.recommendations.map(rec => (
              <li key={rec.id} className="visit-card">
                <div className="visit-head">
                  <strong>
                    [{rec.priority.toUpperCase()}] {rec.category.replace(/_/g, ' ')}
                    {rec.related_zone ? ` · ${rec.related_zone}` : ''}
                  </strong>
                  <small>
                    Status: {rec.status} · Outcome: {OUTCOME_LABELS[rec.outcome_status]}
                  </small>
                </div>

                <p style={{ marginTop: 4 }}>{rec.recommended_action}</p>
                <p className="hint" style={{ marginTop: 4 }}>
                  <strong>Reason:</strong> {rec.reason}
                </p>

                {!!rec.supporting_evidence.length && (
                  <small style={{ display: 'block', marginTop: 4 }}>
                    Evidence: {rec.supporting_evidence.join(' · ')}
                  </small>
                )}

                {rec.expert_verification_necessary && (
                  <small style={{ display: 'block', marginTop: 4, color: '#8c3118' }}>
                    <ShieldCheck size={14} aria-hidden="true" /> Expert verification recommended before treatment.
                  </small>
                )}

                {rec.baseline_ndvi_at_issue != null && rec.latest_followup_ndvi != null && (
                  <small style={{ display: 'block', marginTop: 4 }}>
                    Satellite comparison over time: NDVI {rec.baseline_ndvi_at_issue.toFixed(2)} →{' '}
                    {rec.latest_followup_ndvi.toFixed(2)}
                  </small>
                )}

                {rec.farmer_feedback && (
                  <small style={{ display: 'block', marginTop: 4 }}>
                    <strong>Farmer inspection note (unverified):</strong> {rec.farmer_feedback}
                    {rec.visible_symptoms ? ` · Symptoms: ${rec.visible_symptoms}` : ''}
                  </small>
                )}

                {rec.expert_confirmed && (
                  <small style={{ display: 'block', marginTop: 4, color: '#146448' }}>
                    <CheckCircle2 size={14} aria-hidden="true" /> <strong>Expert-confirmed:</strong>{' '}
                    {rec.expert_notes || 'Confirmed on site'}
                  </small>
                )}

                <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => (editingId === rec.id ? setEditingId(null) : startEdit(rec))}
                  >
                    {editingId === rec.id ? 'Cancel' : 'Log follow-up / completion'}
                  </button>
                  {rec.status !== 'completed' && editingId !== rec.id && (
                    <button
                      type="button"
                      className="secondary"
                      disabled={savingId === rec.id}
                      onClick={() => {
                        setFeedback(rec.farmer_feedback || '')
                        setSymptoms(rec.visible_symptoms || '')
                        setPhotoId(rec.follow_up_photo_assessment_id || '')
                        setExpertConfirmed(rec.expert_confirmed)
                        setExpertNotes(rec.expert_notes || '')
                        void saveFollowUp(rec, true)
                      }}
                    >
                      Mark completed
                    </button>
                  )}
                </div>

                {editingId === rec.id && (
                  <div className="visit-form" style={{ marginTop: 10 }}>
                    <label>
                      Physical inspection findings (farmer feedback)
                      <textarea
                        rows={2}
                        maxLength={1000}
                        value={feedback}
                        onChange={e => setFeedback(e.target.value)}
                        placeholder="What did you observe after inspecting this zone?"
                      />
                    </label>
                    <label>
                      Visible crop symptoms
                      <input
                        maxLength={500}
                        value={symptoms}
                        onChange={e => setSymptoms(e.target.value)}
                        placeholder="Wilting, leaf spots, dry topsoil, insects…"
                      />
                    </label>
                    {!!photos.length && (
                      <label>
                        Link uploaded leaf photo (optional)
                        <select value={photoId} onChange={e => setPhotoId(e.target.value)}>
                          <option value="">None</option>
                          {photos.map(p => (
                            <option key={p.id} value={p.id}>
                              {p.created_at?.slice(0, 10)} · {p.crop_type} ({p.prediction_result.possible_disease})
                            </option>
                          ))}
                        </select>
                      </label>
                    )}
                    <label className="zone-water-toggle">
                      <input
                        type="checkbox"
                        checked={expertConfirmed}
                        onChange={e => setExpertConfirmed(e.target.checked)}
                      />
                      Verified by an agricultural expert (kept separate from farmer feedback)
                    </label>
                    {expertConfirmed && (
                      <label>
                        Expert-confirmed observation notes
                        <input
                          maxLength={1000}
                          value={expertNotes}
                          onChange={e => setExpertNotes(e.target.value)}
                          placeholder="Agronomist / KVK confirmation details"
                        />
                      </label>
                    )}
                    <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                      <button
                        type="button"
                        disabled={savingId === rec.id}
                        onClick={() => void saveFollowUp(rec, true)}
                      >
                        Save &amp; mark completed
                      </button>
                      <button
                        type="button"
                        className="secondary"
                        disabled={savingId === rec.id}
                        onClick={() => void saveFollowUp(rec, false)}
                      >
                        Save follow-up note
                      </button>
                    </div>
                  </div>
                )}
              </li>
            ))}
          </ol>
        </div>
      )}
    </section>
  )
}
