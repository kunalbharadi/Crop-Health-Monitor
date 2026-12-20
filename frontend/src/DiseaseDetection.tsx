import { useCallback, useEffect, useRef, useState } from 'react'
import { AlertTriangle, Camera, CheckCircle2, ShieldCheck } from 'lucide-react'
import {
  api,
  apiUpload,
  type Analysis,
  type DiseaseAssessment,
  type DiseaseModelStatus,
  type Farm,
  type Lang,
  type ZonesPayload,
} from './api'

const DISEASE_COPY: Record<
  Lang,
  {
    eyebrow: string
    heading: string
    subtitle: string
    uploadLabel: string
    cropLabel: string
    partLabel: string
    farmLabel: string
    zoneLabel: string
    symptomsLabel: string
    submitBtn: string
    submittingBtn: string
    historyHeading: string
  }
> = {
  en: {
    eyebrow: 'SEPARATE LEAF PHOTO ANALYSIS',
    heading: 'Crop Disease Detection',
    subtitle:
      'Upload a close-up plant photograph to check image quality and possible disease signals. Completely separate from satellite farm-zone alerts.',
    uploadLabel: 'Crop leaf or plant photo (JPEG, PNG, WEBP · max 10 MB)',
    cropLabel: 'Crop type',
    partLabel: 'Plant part',
    farmLabel: 'Link to registered farm (optional)',
    zoneLabel: 'Farm zone (optional)',
    symptomsLabel: 'Describe visible symptoms (optional)',
    submitBtn: 'Analyze leaf photo',
    submittingBtn: 'Checking photo…',
    historyHeading: 'Recent leaf photo checks',
  },
  mr: {
    eyebrow: 'स्वतंत्र पान फोटो तपासणी',
    heading: 'पीक रोग तपासणी',
    subtitle:
      'पानाचा जवळून काढलेला फोटो अपलोड करा. ही तपासणी उपग्रह शेत इशाऱ्यांपासून पूर्णपणे वेगळी आहे आणि खात्रीशीर निदान करत नाही.',
    uploadLabel: 'पानाचा किंवा रोपाचा फोटो (JPEG, PNG, WEBP · कमाल 10 MB)',
    cropLabel: 'पिकाचा प्रकार',
    partLabel: 'रोपाचा भाग',
    farmLabel: 'नोंदवलेल्या शेताशी जोडा (ऐच्छिक)',
    zoneLabel: 'शेत विभाग (ऐच्छिक)',
    symptomsLabel: 'दिसणारी लक्षणे लिहा (ऐच्छिक)',
    submitBtn: 'पानाचा फोटो तपासा',
    submittingBtn: 'तपासणी सुरू आहे…',
    historyHeading: 'मागील पान तपासण्या',
  },
  hi: {
    eyebrow: 'अलग पत्ती फोटो जांच',
    heading: 'फसल रोग पहचान',
    subtitle:
      'फसल की पत्ती का साफ नजदीकी फोटो अपलोड करें। यह जांच उपग्रह खेत अलर्ट से पूरी तरह अलग है और पक्की पुष्टि नहीं करती।',
    uploadLabel: 'पत्ती या पौधे की फोटो (JPEG, PNG, WEBP · अधिकतम 10 MB)',
    cropLabel: 'फसल का प्रकार',
    partLabel: 'पौधे का हिस्सा',
    farmLabel: 'पंजीकृत खेत से जोड़ें (वैकल्पिक)',
    zoneLabel: 'खेत ज़ोन (वैकल्पिक)',
    symptomsLabel: 'दिखने वाले लक्षण लिखें (वैकल्पिक)',
    submitBtn: 'पत्ती की फोटो जांचें',
    submittingBtn: 'फोटो जांची जा रही है…',
    historyHeading: 'पिछली पत्ती जांचें',
  },
}

const CROP_OPTIONS = ['Cotton', 'Soybean', 'Wheat', 'Rice', 'Maize', 'Tomato', 'Onion', 'Sugarcane', 'Other']

export default function DiseaseDetection({
  lang,
  farms,
  activeFarm,
  activeAnalysis,
  zonesData,
}: {
  lang: Lang
  farms: Farm[]
  activeFarm: Farm | null
  activeAnalysis: Analysis | null
  zonesData: ZonesPayload | null
}) {
  const copy = DISEASE_COPY[lang]
  const [status, setStatus] = useState<DiseaseModelStatus | null>(null)
  const [assessments, setAssessments] = useState<DiseaseAssessment[]>([])
  const [selectedResult, setSelectedResult] = useState<DiseaseAssessment | null>(null)

  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [cropType, setCropType] = useState(activeFarm?.seasons?.[0]?.crop || 'Cotton')
  const [customCrop, setCustomCrop] = useState('')
  const [plantPart, setPlantPart] = useState<'leaf' | 'stem' | 'fruit_pod' | 'whole_plant'>('leaf')
  const [farmId, setFarmId] = useState<string>(activeFarm?.id || '')
  const [zoneLabel, setZoneLabel] = useState<string>('')
  const [symptoms, setSymptoms] = useState('')

  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const geoZones = zonesData?.geographical_zone_analysis?.zones || []

  useEffect(() => {
    if (activeFarm?.seasons?.[0]?.crop) {
      setCropType(activeFarm.seasons[0].crop)
    }
    if (activeFarm?.id && !farmId) {
      setFarmId(activeFarm.id)
    }
  }, [activeFarm?.id, activeFarm?.seasons, farmId])

  const loadData = useCallback(async () => {
    try {
      const [st, list] = await Promise.all([
        api<DiseaseModelStatus>('/disease/status'),
        api<DiseaseAssessment[]>('/disease/assessments'),
      ])
      setStatus(st)
      setAssessments(list)
      if (list.length && !selectedResult) {
        setSelectedResult(list[0])
      }
    } catch (e) {
      setError((e as Error).message)
    }
  }, [selectedResult])

  useEffect(() => {
    void loadData()
  }, [loadData])

  function handleFilePick(picked: File | null) {
    setError('')
    if (!picked) {
      setFile(null)
      return
    }
    if (picked.size === 0) {
      setError('Selected file is empty. Please choose a valid photograph.')
      setFile(null)
      return
    }
    if (picked.size > 10 * 1024 * 1024) {
      setError('Selected photograph exceeds the 10 MB limit. Please upload a smaller image.')
      setFile(null)
      return
    }
    const lower = picked.name.toLowerCase()
    const validExt = lower.endsWith('.jpg') || lower.endsWith('.jpeg') || lower.endsWith('.png') || lower.endsWith('.webp')
    const validMime = !picked.type || ['image/jpeg', 'image/png', 'image/webp'].includes(picked.type)
    if (!validExt && !validMime) {
      setError('Unsupported file format. Please upload a JPEG, PNG, or WEBP leaf photograph.')
      setFile(null)
      return
    }
    setFile(picked)
  }

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault()
    if (!file) {
      setError('Select a leaf photograph to analyze.')
      return
    }
    const finalCrop = cropType === 'Other' ? customCrop.trim() : cropType
    if (!finalCrop) {
      setError('Enter the crop name.')
      return
    }
    setBusy(true)
    setError('')
    try {
      const form = new FormData()
      form.append('image', file)
      form.append('crop_type', finalCrop)
      form.append('plant_part', plantPart)
      if (farmId) {
        form.append('farm_id', farmId)
        if (activeAnalysis && activeAnalysis.farm_id === farmId) {
          form.append('analysis_id', activeAnalysis.id)
        }
      }
      if (zoneLabel) form.append('zone_label', zoneLabel)
      if (symptoms.trim()) form.append('symptoms', symptoms.trim())

      const created = await apiUpload<DiseaseAssessment>('/disease/detect', form)
      setSelectedResult(created)
      setAssessments(prev => [created, ...prev])
      setFile(null)
      if (fileInputRef.current) fileInputRef.current.value = ''
      setSymptoms('')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="panel" aria-labelledby="disease-heading">
      <div className="sat-header">
        <div>
          <p className="eyebrow">{copy.eyebrow}</p>
          <h1 id="disease-heading">{copy.heading}</h1>
          <p className="sat-subtitle">{copy.subtitle}</p>
        </div>
      </div>

      {status && (
        <div className="sat-provenance-banner" style={{ marginBottom: 16 }}>
          <div className="visit-head">
            <strong>
              <ShieldCheck size={16} aria-hidden="true" />{' '}
              {status.model_available && status.active_model
                ? status.provider === 'kindwise_cloud'
                  ? `Model ready: Kindwise Crop.health API (${status.active_model.model_version})`
                  : `Model ready: ${status.active_model.architecture} (${status.active_model.model_version})`
                : 'Disease classifier status: Model unavailable (honest safety mode)'}
            </strong>
            <span className={`sat-status-pill sat-status-${status.model_available ? 'ready' : 'blocked'}`}>
              {status.status}
            </span>
          </div>
          <p style={{ marginTop: 4 }}>{status.reason}</p>
          <small className="hint" style={{ display: 'block', marginTop: 4 }}>
            {status.separation_policy}
          </small>
          {(status.architecture_comparison || status.dataset_investigation) && (
            <details className="val-limits-details" style={{ marginTop: 8 }}>
              <summary>Transfer-learning architectures &amp; dataset validation notes</summary>
              <div style={{ display: 'grid', gap: 6, marginTop: 8, fontSize: 13 }}>
                {status.architecture_comparison && (
                  <div>
                    <strong>Investigated architectures:</strong>
                    <ul>
                      {Object.entries(status.architecture_comparison).map(([arch, note]) => (
                        <li key={arch}>
                          <strong>{arch}:</strong> {note}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                {status.dataset_investigation && (
                  <div>
                    <strong>Dataset &amp; domain-shift policy:</strong>
                    <ul>
                      {Object.entries(status.dataset_investigation).map(([ds, note]) => (
                        <li key={ds}>
                          <strong>{ds}:</strong> {note}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </details>
          )}
        </div>
      )}

      <div className="zone-workspace">
        <div>
          <form className="visit-form" onSubmit={e => void handleSubmit(e)}>
            <h3>
              <Camera size={17} aria-hidden="true" /> Upload plant photograph
            </h3>
            <label>
              {copy.uploadLabel}
              <input
                ref={fileInputRef}
                type="file"
                accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                onChange={e => handleFilePick(e.target.files?.[0] || null)}
                required
              />
            </label>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
              <label>
                {copy.cropLabel}
                <select value={cropType} onChange={e => setCropType(e.target.value)}>
                  {CROP_OPTIONS.map(c => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </label>
              {cropType === 'Other' && (
                <label>
                  Specify crop name
                  <input
                    value={customCrop}
                    onChange={e => setCustomCrop(e.target.value)}
                    placeholder="e.g. Tur / Pigeon pea"
                    maxLength={80}
                    required
                  />
                </label>
              )}

              <label>
                {copy.partLabel}
                <select
                  value={plantPart}
                  onChange={e => setPlantPart(e.target.value as 'leaf' | 'stem' | 'fruit_pod' | 'whole_plant')}
                >
                  <option value="leaf">Leaf</option>
                  <option value="stem">Stem</option>
                  <option value="fruit_pod">Fruit / Pod</option>
                  <option value="whole_plant">Whole plant</option>
                </select>
              </label>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
              <label>
                {copy.farmLabel}
                <select value={farmId} onChange={e => setFarmId(e.target.value)}>
                  <option value="">Not linked to a farm</option>
                  {farms.map(f => (
                    <option key={f.id} value={f.id}>
                      {f.name}
                    </option>
                  ))}
                </select>
              </label>

              <label>
                {copy.zoneLabel}
                <select value={zoneLabel} onChange={e => setZoneLabel(e.target.value)} disabled={!farmId}>
                  <option value="">Whole farm / unspecified</option>
                  {geoZones.map(gz => (
                    <option key={gz.zone_name} value={`${gz.zone_name} (${gz.position})`}>
                      {gz.zone_name} ({gz.position})
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <label>
              {copy.symptomsLabel}
              <textarea
                rows={3}
                maxLength={1000}
                value={symptoms}
                onChange={e => setSymptoms(e.target.value)}
                placeholder="Example: Small brown circular spots on lower leaves with yellow edges."
              />
            </label>

            {error && (
              <p role="alert" className="error">
                {error}
              </p>
            )}

            <button type="submit" className="wide" disabled={busy || !file}>
              {busy ? copy.submittingBtn : copy.submitBtn}
            </button>
          </form>
        </div>

        <aside className="zone-side">
          {selectedResult ? (
            <div className="zone-detail-card">
              <div className="sat-spot-head">
                <strong>
                  {selectedResult.prediction_result.crop_identified || selectedResult.crop_type} · {selectedResult.plant_part}
                </strong>
                <span className={`sat-status-pill sat-status-${selectedResult.prediction_result.status === 'predicted' ? 'ready' : 'blocked'}`}>
                  {selectedResult.prediction_result.status || 'inconclusive'}
                </span>
              </div>

              {selectedResult.image_url && (
                <img
                  src={selectedResult.image_url}
                  alt={`Uploaded ${selectedResult.crop_type} ${selectedResult.plant_part}`}
                  style={{ maxWidth: '100%', maxHeight: 180, objectFit: 'contain', borderRadius: 8, marginTop: 8 }}
                />
              )}

              <p style={{ marginTop: 6 }}>
                <strong>Crop identified:</strong> {selectedResult.prediction_result.crop_identified || selectedResult.crop_type}
              </p>

              <p style={{ marginTop: 4 }}>
                <strong>Possible disease:</strong> {selectedResult.prediction_result.possible_disease}
              </p>

              {!!selectedResult.quality_report.blocking_issues?.length && (
                <p className="error" style={{ marginTop: 6 }}>
                  <strong>Image quality issue:</strong> {selectedResult.quality_report.blocking_issues.join(' ')}
                </p>
              )}

              {selectedResult.prediction_result.confidence != null && (
                <p>
                  <strong>Model score:</strong> {(selectedResult.prediction_result.confidence * 100).toFixed(1)}% (
                  {selectedResult.prediction_result.confidence_label})
                </p>
              )}

              {!!selectedResult.prediction_result.prediction_probabilities?.length && (
                <ul>
                  {selectedResult.prediction_result.prediction_probabilities.map(p => (
                    <li key={p.label}>
                      {p.label}: {(p.probability * 100).toFixed(1)}%
                    </li>
                  ))}
                </ul>
              )}

              <p className="zone-reason" style={{ marginTop: 6 }}>
                <AlertTriangle size={14} aria-hidden="true" />{' '}
                {selectedResult.prediction_result.uncertainty_info}
              </p>

              {selectedResult.prediction_result.visual_indicators && (
                <small style={{ display: 'block', marginTop: 6 }}>
                  Image checks ({selectedResult.image_meta.format} {selectedResult.image_meta.width}×{selectedResult.image_meta.height}):
                  Green foliage {selectedResult.prediction_result.visual_indicators.green_foliage_pct ?? '—'}% ·
                  Yellow/brown spot area {selectedResult.prediction_result.visual_indicators.yellow_or_brown_spot_pct ?? '—'}% ·
                  Sharpness {selectedResult.prediction_result.visual_indicators.sharpness_score ?? '—'}
                </small>
              )}

              {!!selectedResult.quality_report.warnings?.length && (
                <small className="hint" style={{ display: 'block', marginTop: 4 }}>
                  Warning: {selectedResult.quality_report.warnings.join(' ')}
                </small>
              )}

              {!!selectedResult.prediction_result.possible_causes?.length && (
                <div style={{ marginTop: 8 }}>
                  <strong>Possible causes</strong>
                  <ul>
                    {selectedResult.prediction_result.possible_causes.map((c, idx) => (
                      <li key={idx}>{c}</li>
                    ))}
                  </ul>
                </div>
              )}

              {!!selectedResult.prediction_result.suggested_next_steps?.length && (
                <div style={{ marginTop: 8 }}>
                  <strong>Suggested next steps</strong>
                  <ul>
                    {selectedResult.prediction_result.suggested_next_steps.map((s, idx) => (
                      <li key={idx}>{s}</li>
                    ))}
                  </ul>
                </div>
              )}

              <small className="hint" style={{ display: 'block', marginTop: 6 }}>
                {selectedResult.prediction_result.expert_verification_note}
              </small>
              {selectedResult.farm_name && (
                <small style={{ display: 'block', marginTop: 4 }}>
                  Traceable link: {selectedResult.farm_name}
                  {selectedResult.zone_label ? ` · ${selectedResult.zone_label}` : ''} (does not alter satellite zones)
                </small>
              )}
            </div>
          ) : (
            <div className="zone-detail-card">
              <strong>No leaf photograph analyzed yet</strong>
              <p className="hint">Upload a clear close-up photo on the left to run validation, quality checks, and disease assessment.</p>
            </div>
          )}
        </aside>
      </div>

      <div className="visit-history" style={{ marginTop: 22 }}>
        <h3>
          <CheckCircle2 size={17} aria-hidden="true" /> {copy.historyHeading} ({assessments.length})
        </h3>
        {!assessments.length ? (
          <p className="hint">No leaf photographs uploaded yet.</p>
        ) : (
          <ol className="visit-list">
            {assessments.map(item => (
              <li key={item.id} className="visit-card">
                <div className="visit-head">
                  <strong>
                    {item.crop_type} ({item.plant_part}) — {item.prediction_result.possible_disease}
                  </strong>
                  <small>
                    {item.created_at ? item.created_at.slice(0, 10) : ''}
                    {item.farm_name ? ` · ${item.farm_name}` : ''}
                    {item.zone_label ? ` (${item.zone_label})` : ''}
                  </small>
                </div>
                <p>{item.symptoms || item.image_filename}</p>
                <button type="button" className="text-button" onClick={() => setSelectedResult(item)}>
                  View details
                </button>
              </li>
            ))}
          </ol>
        )}
      </div>
    </section>
  )
}
