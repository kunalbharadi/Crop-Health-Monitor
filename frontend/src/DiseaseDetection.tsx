import { useCallback, useEffect, useRef, useState } from 'react'
import { AlertTriangle, Camera, CheckCircle2, ShieldCheck, Trash2, X } from 'lucide-react'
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
    notice: string
    offlineNote: string
    uploadTitle: string
    uploadLabel: string
    photoTips: string
    clearPhoto: string
    linkFarmSummary: string
    farmLabel: string
    zoneLabel: string
    submitBtn: string
    submittingBtn: string
    emptyTitle: string
    emptyBody: string
    historyHeading: string
    noHistory: string
    viewDetails: string
    deleteBtn: string
    deletingBtn: string
    confirmDelete: string
    cancelBtn: string
    statusMatch: string
    statusUnclear: string
    statusSaved: string
    matchListTitle: string
    refPhotosTitle: string
    causesTitle: string
    nextStepsTitle: string
  }
> = {
  en: {
    eyebrow: 'SEPARATE LEAF PHOTO CHECK',
    heading: 'Crop Disease Detection',
    subtitle:
      'Upload a close-up plant photograph to check photo clarity and possible disease symptoms. Completely separate from satellite farm-zone alerts.',
    notice:
      'Leaf photo checks are guidance only and never replace an agronomist or Krishi Vigyan Kendra (KVK) diagnosis. Linked photos never alter satellite zone alerts.',
    offlineNote:
      'Automated leaf disease matching is currently unavailable on this server. Your photo will still be checked for clarity and saved with your symptom notes for expert review.',
    uploadTitle: 'Upload plant photograph',
    uploadLabel: 'Crop leaf or plant photo (JPEG, PNG, WEBP · max 10 MB)',
    photoTips: 'Tips: Hold camera 15–25 cm from one affected leaf · Use even daylight · Keep spots in sharp focus.',
    clearPhoto: 'Remove photo',
    linkFarmSummary: 'Optionally link to a farm or zone',
    farmLabel: 'Link to registered farm (optional)',
    zoneLabel: 'Farm zone (optional)',
    submitBtn: 'Check leaf photo',
    submittingBtn: 'Checking photo…',
    emptyTitle: 'No leaf photograph checked yet',
    emptyBody: 'Upload a clear close-up photo on the left to check leaf clarity, spot coverage, and possible symptoms.',
    historyHeading: 'Recent leaf photo checks',
    noHistory: 'No leaf photographs uploaded yet.',
    viewDetails: 'View details',
    deleteBtn: 'Delete',
    deletingBtn: 'Deleting…',
    confirmDelete: 'Confirm delete',
    cancelBtn: 'Cancel',
    statusMatch: 'Possible match (unconfirmed)',
    statusUnclear: 'Unclear — retake photo',
    statusSaved: 'Saved for expert review',
    matchListTitle: 'Possible visual matches (unconfirmed)',
    refPhotosTitle: 'Reference comparison photos (for visual check)',
    causesTitle: 'Possible causes',
    nextStepsTitle: 'Suggested next steps',
  },
  mr: {
    eyebrow: 'स्वतंत्र पान फोटो तपासणी',
    heading: 'पीक रोग तपासणी',
    subtitle:
      'पानाचा जवळून काढलेला फोटो अपलोड करा. ही तपासणी उपग्रह शेत इशाऱ्यांपासून पूर्णपणे वेगळी आहे आणि खात्रीशीर निदान करत नाही.',
    notice:
      'पानाची फोटो तपासणी केवळ मार्गदर्शनासाठी आहे; फवारणीपूर्वी कृषी तज्ज्ञ किंवा KVK चा सल्ला घ्या. जोडलेले फोटो उपग्रह विभाग बदलत नाहीत.',
    offlineNote:
      'स्वयंचलित रोग जुळणी सध्या उपलब्ध नाही. तरीही तुमच्या फोटोची स्पष्टता तपासली जाईल आणि तज्ज्ञ तपासणीसाठी जतन केला जाईल.',
    uploadTitle: 'रोपाचा फोटो अपलोड करा',
    uploadLabel: 'पानाचा किंवा रोपाचा फोटो (JPEG, PNG, WEBP · कमाल 10 MB)',
    photoTips: 'टीप: बाधित पानापासून 15–25 सेमी अंतरावरून, दिवसाच्या उजेडात स्पष्ट फोटो काढा.',
    clearPhoto: 'फोटो काढा',
    linkFarmSummary: 'ऐच्छिक: शेताशी किंवा विभागाशी जोडा',
    farmLabel: 'नोंदवलेल्या शेताशी जोडा (ऐच्छिक)',
    zoneLabel: 'शेत विभाग (ऐच्छिक)',
    submitBtn: 'पानाचा फोटो तपासा',
    submittingBtn: 'तपासणी सुरू आहे…',
    emptyTitle: 'अजून कोणताही पानाचा फोटो तपासलेला नाही',
    emptyBody: 'पानाची स्पष्टता, डागांचे प्रमाण आणि संभाव्य लक्षणे तपासण्यासाठी डावीकडे फोटो अपलोड करा.',
    historyHeading: 'मागील पान तपासण्या',
    noHistory: 'अजून कोणतेही पानाचे फोटो अपलोड केलेले नाहीत.',
    viewDetails: 'तपशील पहा',
    deleteBtn: 'हटवा',
    deletingBtn: 'हटवत आहे…',
    confirmDelete: 'नक्की हटवा',
    cancelBtn: 'रद्द करा',
    statusMatch: 'संभाव्य जुळणी (खात्रीशीर नाही)',
    statusUnclear: 'अस्पष्ट — पुन्हा फोटो घ्या',
    statusSaved: 'तज्ज्ञ तपासणीसाठी जतन',
    matchListTitle: 'संभाव्य लक्षणे (खात्रीशीर नाही)',
    refPhotosTitle: 'तुलनेसाठी संदर्भ फोटो (केवळ पाहण्यासाठी)',
    causesTitle: 'संभाव्य कारणे',
    nextStepsTitle: 'पुढील सुचवलेली पावले',
  },
  hi: {
    eyebrow: 'अलग पत्ती फोटो जांच',
    heading: 'फसल रोग पहचान',
    subtitle:
      'फसल की पत्ती का साफ नजदीकी फोटो अपलोड करें। यह जांच उपग्रह खेत अलर्ट से पूरी तरह अलग है और पक्की पुष्टि नहीं करती।',
    notice:
      'पत्ती फोटो जांच केवल मार्गदर्शन के लिए है; किसी भी छिड़काव से पहले स्थानीय कृषि विशेषज्ञ या KVK से पुष्टि जरूर करें।',
    offlineNote:
      'स्वचालित रोग मिलान अभी उपलब्ध नहीं है। आपका फोटो स्पष्टता जांच के साथ विशेषज्ञ समीक्षा के लिए सुरक्षित रखा जाएगा।',
    uploadTitle: 'पौधे की फोटो अपलोड करें',
    uploadLabel: 'पत्ती या पौधे की फोटो (JPEG, PNG, WEBP · अधिकतम 10 MB)',
    photoTips: 'सुझाव: प्रभावित पत्ती से 15–25 सेमी दूरी पर, दिन की साफ रोशनी में फोकस फोटो लें।',
    clearPhoto: 'फोटो हटाएं',
    linkFarmSummary: 'वैकल्पिक: खेत या ज़ोन से जोड़ें',
    farmLabel: 'पंजीकृत खेत से जोड़ें (वैकल्पिक)',
    zoneLabel: 'खेत ज़ोन (वैकल्पिक)',
    submitBtn: 'पत्ती की फोटो जांचें',
    submittingBtn: 'फोटो जांची जा रही है…',
    emptyTitle: 'अभी कोई पत्ती फोटो जांची नहीं गई है',
    emptyBody: 'स्पष्टता, धब्बों का प्रतिशत और संभावित लक्षण जांचने के लिए बाईं ओर साफ फोटो अपलोड करें।',
    historyHeading: 'पिछली पत्ती जांचें',
    noHistory: 'अभी तक कोई पत्ती फोटो अपलोड नहीं किया गया है।',
    viewDetails: 'विवरण देखें',
    deleteBtn: 'हटाएं',
    deletingBtn: 'हटाया जा रहा है…',
    confirmDelete: 'पुष्टि करें',
    cancelBtn: 'रद्द करें',
    statusMatch: 'संभावित मिलान (अपुष्ट)',
    statusUnclear: 'अस्पष्ट — दोबारा फोटो लें',
    statusSaved: 'विशेषज्ञ जांच के लिए सहेजा गया',
    matchListTitle: 'संभावित दृश्य मिलान (अपुष्ट)',
    refPhotosTitle: 'तुलना के लिए संदर्भ फोटो (केवल मिलान हेतु)',
    causesTitle: 'संभावित कारण',
    nextStepsTitle: 'सुझाए गए अगले कदम',
  },
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function formatSimilarityLabel(confidence: number): string {
  if (confidence >= 0.85) return 'Stronger visual match (still verify with an expert)'
  if (confidence >= 0.65) return 'Moderate visual match (verify with an expert)'
  return 'Low / uncertain visual match'
}

function cleanPossibleCondition(item: DiseaseAssessment, savedFallbackLabel: string): string {
  const raw = item.prediction_result.possible_disease || ''
  if (item.prediction_result.status === 'model_unavailable' || raw.toLowerCase().includes('classification model')) {
    return savedFallbackLabel
  }
  return raw
}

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
  const detailPanelRef = useRef<HTMLElement | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [farmId, setFarmId] = useState<string>(activeFarm?.id || '')
  const [zoneLabel, setZoneLabel] = useState<string>('')

  const [busy, setBusy] = useState(false)
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null)
  const [error, setError] = useState('')

  const geoZones = zonesData?.geographical_zone_analysis?.zones || []

  useEffect(() => {
    if (activeFarm?.id && !farmId) {
      setFarmId(activeFarm.id)
    }
  }, [activeFarm?.id, farmId])

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null)
      return
    }
    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const loadData = useCallback(async () => {
    try {
      const [st, list] = await Promise.all([
        api<DiseaseModelStatus>('/disease/status'),
        api<DiseaseAssessment[]>('/disease/assessments'),
      ])
      setStatus(st)
      setAssessments(list)
      setSelectedResult(prev => prev ?? (list[0] || null))
    } catch (e) {
      setError((e as Error).message)
    }
  }, [])

  useEffect(() => {
    void loadData()
  }, [loadData])

  function clearSelectedFile() {
    setFile(null)
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  function handleFilePick(picked: File | null) {
    setError('')
    if (!picked) {
      setFile(null)
      return
    }
    if (picked.size === 0) {
      setError('Selected file is empty. Please choose a valid photograph.')
      clearSelectedFile()
      return
    }
    if (picked.size > 10 * 1024 * 1024) {
      setError('Selected photograph exceeds the 10 MB limit. Please upload a smaller image.')
      clearSelectedFile()
      return
    }
    const lower = picked.name.toLowerCase()
    const validExt = lower.endsWith('.jpg') || lower.endsWith('.jpeg') || lower.endsWith('.png') || lower.endsWith('.webp')
    const validMime = !picked.type || ['image/jpeg', 'image/png', 'image/webp'].includes(picked.type)
    if (!validExt && !validMime) {
      setError('Unsupported file format. Please upload a JPEG, PNG, or WEBP leaf photograph.')
      clearSelectedFile()
      return
    }
    setFile(picked)
  }

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault()
    if (!file) {
      setError('Select a leaf photograph to check.')
      return
    }
    setBusy(true)
    setError('')
    try {
      const form = new FormData()
      form.append('image', file)
      if (farmId) {
        form.append('farm_id', farmId)
        if (activeAnalysis && activeAnalysis.farm_id === farmId) {
          form.append('analysis_id', activeAnalysis.id)
        }
      }
      if (zoneLabel) form.append('zone_label', zoneLabel)

      const created = await apiUpload<DiseaseAssessment>('/disease/detect', form)
      setSelectedResult(created)
      setAssessments(prev => [created, ...prev])
      clearSelectedFile()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function handleDeleteAssessment(assessmentId: string) {
    setDeletingId(assessmentId)
    setError('')
    try {
      await api<void>(`/disease/assessments/${assessmentId}`, 'DELETE')
      setAssessments(prev => {
        const remaining = prev.filter(item => item.id !== assessmentId)
        setSelectedResult(curr => (curr?.id === assessmentId ? remaining[0] || null : curr))
        return remaining
      })
      setConfirmDeleteId(null)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setDeletingId(null)
    }
  }

  function statusBadgeLabel(st?: string): string {
    if (st === 'predicted') return copy.statusMatch
    if (st === 'inconclusive') return copy.statusUnclear
    return copy.statusSaved
  }

  const resultStatus = selectedResult?.prediction_result.status
  const resultCondition = selectedResult ? cleanPossibleCondition(selectedResult, copy.statusSaved) : ''
  const resultGuidance =
    selectedResult && resultStatus === 'model_unavailable'
      ? copy.offlineNote
      : selectedResult?.prediction_result.uncertainty_info

  return (
    <section className="panel" aria-labelledby="disease-heading">
      <div className="sat-header">
        <div>
          <p className="eyebrow">{copy.eyebrow}</p>
          <h1 id="disease-heading">{copy.heading}</h1>
          <p className="sat-subtitle">{copy.subtitle}</p>
        </div>
      </div>

      <div className="sat-provenance-banner" style={{ marginBottom: 16 }}>
        <div className="visit-head">
          <strong>
            <ShieldCheck size={16} aria-hidden="true" /> {copy.notice}
          </strong>
        </div>
        {status && !status.model_available && (
          <small className="hint" style={{ display: 'block', marginTop: 6 }}>
            {copy.offlineNote}
          </small>
        )}
      </div>

      <div className="disease-workspace">
        <div style={{ display: 'grid', gap: 18, alignContent: 'start' }}>
          <form className="visit-form" onSubmit={e => void handleSubmit(e)}>
            <h3>
              <Camera size={17} aria-hidden="true" /> {copy.uploadTitle}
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
            <small className="hint" style={{ display: 'block', marginTop: 4 }}>
              {copy.photoTips}
            </small>

            {previewUrl && file && (
              <div
                style={{
                  marginTop: 10,
                  padding: 10,
                  border: '1px solid #d7e1d6',
                  borderRadius: 10,
                  background: '#fafcf8',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 12,
                }}
              >
                <img
                  src={previewUrl}
                  alt="Selected leaf preview"
                  style={{ width: 72, height: 72, objectFit: 'cover', borderRadius: 8, flexShrink: 0 }}
                />
                <div style={{ minWidth: 0, flex: 1 }}>
                  <strong style={{ display: 'block', fontSize: 13, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {file.name}
                  </strong>
                  <small className="hint" style={{ display: 'block', marginTop: 2 }}>
                    {formatFileSize(file.size)}
                  </small>
                </div>
                <button
                  type="button"
                  className="secondary"
                  style={{ minHeight: 34, padding: '6px 10px', fontSize: 12 }}
                  onClick={clearSelectedFile}
                  aria-label={copy.clearPhoto}
                >
                  <X size={14} aria-hidden="true" /> {copy.clearPhoto}
                </button>
              </div>
            )}

            <details className="val-limits-details" style={{ marginTop: 12 }}>
              <summary>{copy.linkFarmSummary}</summary>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12, marginTop: 8 }}>
                <label style={{ margin: 0 }}>
                  {copy.farmLabel}
                  <select
                    value={farmId}
                    onChange={e => {
                      setFarmId(e.target.value)
                      setZoneLabel('')
                    }}
                  >
                    <option value="">Not linked to a farm</option>
                    {farms.map(f => (
                      <option key={f.id} value={f.id}>
                        {f.name}
                      </option>
                    ))}
                  </select>
                </label>

                <label style={{ margin: 0 }}>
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
            </details>

            {error && (
              <p role="alert" className="error">
                {error}
              </p>
            )}

            <button type="submit" className="wide" disabled={busy || !file}>
              {busy ? copy.submittingBtn : copy.submitBtn}
            </button>
          </form>

          <div className="visit-history" style={{ marginTop: 0 }}>
            <h3>
              <CheckCircle2 size={17} aria-hidden="true" /> {copy.historyHeading} ({assessments.length})
            </h3>
            {!assessments.length ? (
              <p className="hint">{copy.noHistory}</p>
            ) : (
              <ol className="visit-list">
                {assessments.map(item => {
                  const isSelected = selectedResult?.id === item.id
                  return (
                    <li
                      key={item.id}
                      className="visit-card"
                      style={isSelected ? { borderColor: '#2f7a53', background: '#f5faf4' } : undefined}
                    >
                      <div className="visit-head">
                        <strong>
                          {item.crop_type} ({item.plant_part}) — {cleanPossibleCondition(item, copy.statusSaved)}
                        </strong>
                        <small>
                          {item.created_at ? item.created_at.slice(0, 10) : ''}
                          {item.farm_name ? ` · ${item.farm_name}` : ''}
                          {item.zone_label ? ` (${item.zone_label})` : ''}
                        </small>
                      </div>
                      <p>{item.symptoms || item.image_filename}</p>
                      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10, marginTop: 4 }}>
                        <button
                          type="button"
                          className="text-button"
                          onClick={() => {
                            setConfirmDeleteId(null)
                            setSelectedResult(item)
                            detailPanelRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
                          }}
                        >
                          {copy.viewDetails}
                        </button>
                        {confirmDeleteId === item.id ? (
                          <>
                            <button
                              type="button"
                              className="text-button"
                              style={{ color: '#8c3e26', fontWeight: 600 }}
                              disabled={deletingId === item.id}
                              onClick={() => void handleDeleteAssessment(item.id)}
                            >
                              {deletingId === item.id ? copy.deletingBtn : copy.confirmDelete}
                            </button>
                            <button
                              type="button"
                              className="text-button"
                              disabled={deletingId === item.id}
                              onClick={() => setConfirmDeleteId(null)}
                            >
                              {copy.cancelBtn}
                            </button>
                          </>
                        ) : (
                          <button
                            type="button"
                            className="text-button"
                            style={{ color: '#8c3e26' }}
                            onClick={() => setConfirmDeleteId(item.id)}
                          >
                            <Trash2 size={13} aria-hidden="true" /> {copy.deleteBtn}
                          </button>
                        )}
                      </div>
                    </li>
                  )
                })}
              </ol>
            )}
          </div>
        </div>

        <aside className="disease-side" ref={detailPanelRef}>
          {selectedResult ? (
            <div className="disease-result-card">
              <div className="disease-result-head">
                <div>
                  <h2>{selectedResult.prediction_result.crop_identified || selectedResult.crop_type}</h2>
                  <span className="disease-result-sub">
                    {selectedResult.plant_part.replace('_', ' ')}
                    {selectedResult.created_at ? ` · ${selectedResult.created_at.slice(0, 10)}` : ''}
                  </span>
                </div>
                <span className={`sat-status-pill sat-status-${resultStatus === 'predicted' ? 'ready' : 'blocked'}`}>
                  {statusBadgeLabel(resultStatus)}
                </span>
              </div>

              <div className={selectedResult.image_url ? 'disease-hero' : undefined}>
                {selectedResult.image_url && (
                  <div className="disease-hero-img-wrap">
                    <img
                      src={selectedResult.image_url}
                      alt={`Uploaded ${selectedResult.crop_type} ${selectedResult.plant_part}`}
                    />
                  </div>
                )}

                <div className="disease-summary-fields">
                  <p>
                    <strong>Crop:</strong> {selectedResult.prediction_result.crop_identified || selectedResult.crop_type}
                  </p>
                  <p>
                    <strong>Assessment:</strong> {resultCondition}
                  </p>
                  {selectedResult.prediction_result.confidence != null && (
                    <p>
                      <strong>Visual similarity:</strong> {(selectedResult.prediction_result.confidence * 100).toFixed(0)}% ·{' '}
                      {formatSimilarityLabel(selectedResult.prediction_result.confidence)}
                    </p>
                  )}
                  {selectedResult.symptoms && (
                    <p>
                      <strong>Reported symptoms:</strong> {selectedResult.symptoms}
                    </p>
                  )}
                </div>
              </div>

              {!!selectedResult.quality_report.blocking_issues?.length && (
                <p className="error" style={{ margin: 0 }}>
                  <strong>Photo quality issue:</strong> {selectedResult.quality_report.blocking_issues.join(' ')}
                </p>
              )}

              {!!selectedResult.prediction_result.prediction_probabilities?.length && (
                <div className="disease-section">
                  <strong>{copy.matchListTitle}</strong>
                  <div style={{ display: 'grid', gap: 7 }}>
                    {selectedResult.prediction_result.prediction_probabilities.map(p => {
                      const pct = Math.max(0, Math.min(100, Math.round(p.probability * 100)))
                      return (
                        <div key={p.label} style={{ fontSize: 13 }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 3 }}>
                            <span>{p.label}</span>
                            <strong>{pct}%</strong>
                          </div>
                          <div style={{ height: 7, borderRadius: 999, background: '#e8eee2', overflow: 'hidden' }}>
                            <div style={{ width: `${pct}%`, height: '100%', background: '#2f7a53' }} />
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}

              {resultGuidance && (
                <div className="disease-guidance-box">
                  <AlertTriangle size={16} aria-hidden="true" />
                  <span>{resultGuidance}</span>
                </div>
              )}

              {!!selectedResult.prediction_result.reference_images?.length && (
                <div className="disease-section">
                  <strong>{copy.refPhotosTitle}</strong>
                  <div className="disease-ref-grid">
                    {selectedResult.prediction_result.reference_images.map((refImg, idx) => (
                      <a
                        key={refImg.url + idx}
                        href={refImg.url}
                        target="_blank"
                        rel="noreferrer"
                        className="disease-ref-card"
                      >
                        <img src={refImg.url} alt={`Reference sample ${idx + 1}`} />
                        {refImg.similarity != null && (
                          <small className="hint" style={{ display: 'block', marginTop: 4, fontSize: 11 }}>
                            {Math.round(refImg.similarity * 100)}% similar
                          </small>
                        )}
                      </a>
                    ))}
                  </div>
                </div>
              )}

              {selectedResult.prediction_result.visual_indicators && (
                <div className="disease-metrics-grid">
                  <div>
                    <span>Green leaf</span>
                    <strong>{selectedResult.prediction_result.visual_indicators.green_foliage_pct ?? '—'}%</strong>
                  </div>
                  <div>
                    <span>Spot area</span>
                    <strong>{selectedResult.prediction_result.visual_indicators.yellow_or_brown_spot_pct ?? '—'}%</strong>
                  </div>
                  <div>
                    <span>Sharpness</span>
                    <strong>{selectedResult.prediction_result.visual_indicators.sharpness_score ?? '—'}</strong>
                  </div>
                </div>
              )}

              {!!selectedResult.quality_report.warnings?.length && (
                <small className="hint" style={{ display: 'block', margin: 0 }}>
                  Note: {selectedResult.quality_report.warnings.join(' ')}
                </small>
              )}

              {!!selectedResult.prediction_result.possible_causes?.length && (
                <div className="disease-section">
                  <strong>{copy.causesTitle}</strong>
                  <ul className="disease-list">
                    {selectedResult.prediction_result.possible_causes.map((c, idx) => (
                      <li key={idx}>{c}</li>
                    ))}
                  </ul>
                </div>
              )}

              {!!selectedResult.prediction_result.suggested_next_steps?.length && (
                <div className="disease-section">
                  <strong>{copy.nextStepsTitle}</strong>
                  <ul className="disease-list">
                    {selectedResult.prediction_result.suggested_next_steps.map((s, idx) => (
                      <li key={idx}>{s}</li>
                    ))}
                  </ul>
                </div>
              )}

              <div className="disease-result-footer">
                <div className="disease-footer-meta">
                  <small>{selectedResult.prediction_result.expert_verification_note}</small>
                  {selectedResult.farm_name && (
                    <small>
                      Linked farm: {selectedResult.farm_name}
                      {selectedResult.zone_label ? ` · ${selectedResult.zone_label}` : ''} (satellite zones unchanged)
                    </small>
                  )}
                </div>

                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  {confirmDeleteId === selectedResult.id ? (
                    <>
                      <button
                        type="button"
                        className="secondary"
                        style={{ minHeight: 34, padding: '6px 12px', fontSize: 12, color: '#8c3e26', borderColor: '#f0cfbc', background: '#fff0e9' }}
                        disabled={deletingId === selectedResult.id}
                        onClick={() => void handleDeleteAssessment(selectedResult.id)}
                      >
                        {deletingId === selectedResult.id ? copy.deletingBtn : copy.confirmDelete}
                      </button>
                      <button
                        type="button"
                        className="secondary"
                        style={{ minHeight: 34, padding: '6px 12px', fontSize: 12 }}
                        disabled={deletingId === selectedResult.id}
                        onClick={() => setConfirmDeleteId(null)}
                      >
                        {copy.cancelBtn}
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      className="secondary"
                      style={{ minHeight: 34, padding: '6px 12px', fontSize: 12, color: '#8c3e26' }}
                      onClick={() => setConfirmDeleteId(selectedResult.id)}
                    >
                      <Trash2 size={14} aria-hidden="true" /> {copy.deleteBtn}
                    </button>
                  )}
                </div>
              </div>
            </div>
          ) : (
            <div className="disease-result-card">
              <strong>{copy.emptyTitle}</strong>
              <p className="hint" style={{ margin: 0 }}>{copy.emptyBody}</p>
            </div>
          )}
        </aside>
      </div>
    </section>
  )
}
