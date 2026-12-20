import { useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  ArrowUpRight,
  Bot,
  CloudRain,
  Leaf,
  MapPin,
  Plus,
  Sprout,
  Volume2,
  VolumeX,
} from 'lucide-react'
import {
  acres,
  hectares,
  type Analysis,
  type Farm,
  type FarmTimeline,
  type Lang,
  type MonitoringStatus,
  type User,
  type WeatherSnapshot,
  type ZonesPayload,
} from './api'
import { ageInDays, UI_COPY, ZONE_CLASS_NAMES, ZONE_SYMBOLS, type AppTab } from './i18n'
import { speakText, stopSpeaking } from './speech'

const STALE_IMAGE_DAYS = 14

export default function HomeView({
  lang,
  user,
  farms,
  total,
  busy,
  activeFarm,
  analyses,
  activeAnalysis,
  zonesData,
  weather,
  monitoring,
  timeline,
  onSelectFarm,
  onOpenFarm,
  onAddFarm,
  onLoadMore,
  onNavigate,
}: {
  lang: Lang
  user: User
  farms: Farm[]
  total: number
  busy: boolean
  activeFarm: Farm | null
  analyses: Analysis[]
  activeAnalysis: Analysis | null
  zonesData: ZonesPayload | null
  weather: WeatherSnapshot | null
  monitoring: MonitoringStatus | null
  timeline: FarmTimeline | null
  onSelectFarm: (farmId: string) => void
  onOpenFarm: (farmId: string) => void
  onAddFarm: () => void
  onLoadMore: () => void
  onNavigate: (tab: AppTab) => void
}) {
  const copy = UI_COPY[lang]
  const h = copy.home
  const [speaking, setSpeaking] = useState(false)
  const [speechUnsupported, setSpeechUnsupported] = useState(false)
  const [showTranscript, setShowTranscript] = useState(false)

  useEffect(() => () => stopSpeaking(), [activeFarm?.id, lang])

  const summary = useMemo(() => {
    if (!activeFarm) return null

    const geo = zonesData?.geographical_zone_analysis || null
    const topGeo = geo?.highest_priority_zone || null
    const geoAttentionCount = geo?.zones_needing_attention ?? 0

    const topPatch =
      zonesData?.zones.find(
        z => !z.is_overlay && (z.zone_class === 'check_first' || z.zone_class === 'moderate_decline' || z.zone_class === 'watch')
      ) || null

    const latestUsable =
      activeAnalysis && (activeAnalysis.state === 'ready' || activeAnalysis.state === 'partial')
        ? activeAnalysis
        : analyses.find(a => a.state === 'ready' || a.state === 'partial') || null

    const s2Source = latestUsable?.sources?.find(s => s.provider === 'earth-search' || s.observed_at)
    const obsDate =
      (latestUsable?.comparison_summary?.latest_date as string | undefined)?.slice(0, 10) ||
      s2Source?.observed_at?.slice(0, 10) ||
      null
    const ageDays = ageInDays(obsDate)
    const isStale = ageDays !== null && ageDays > STALE_IMAGE_DAYS
    const covPct = latestUsable ? Math.round(latestUsable.coverage_fraction * 100) : null
    const unknownPct = covPct !== null ? Math.max(0, 100 - covPct) : null

    let badgeText = h.priorityBadgeEmpty
    let badgeTone: 'high' | 'clear' | 'empty' | 'unclear' = 'empty'
    let title = h.noAnalysisYetTitle
    let step = h.noAnalysisYetStep
    let whySummary = ''
    let historicalNote = ''

    if (activeAnalysis && (activeAnalysis.state === 'no_data' || activeAnalysis.state === 'failed') && !latestUsable) {
      badgeText = h.priorityBadgeUnclear
      badgeTone = 'unclear'
      title = h.cloudyTitle
      step = activeAnalysis.advisory || h.cloudyStep
    } else if (latestUsable && topGeo && geoAttentionCount > 0) {
      badgeText =
        topGeo.priority_level === 'HIGH PRIORITY'
          ? `! ${geoAttentionCount} area(s) need attention`
          : `~ ${geoAttentionCount} area(s) to check soon`
      badgeTone = 'high'
      title = `${activeFarm.name} · Start by inspecting ${topGeo.zone_name} (${topGeo.position})`
      step = topGeo.recommended_inspection
      whySummary = (topGeo.why_flagged || []).join(' ')
      historicalNote = latestUsable.baseline_analysis_id
        ? `Compared with previous observation (${(latestUsable.comparison_summary?.baseline_date as string | undefined)?.slice(0, 10) || 'baseline'}).`
        : 'Single-date observation: historical change over time will unlock once a second clear date is analyzed.'
    } else if (latestUsable && topPatch) {
      const zName = ZONE_CLASS_NAMES[lang][topPatch.zone_class]
      const patchNum = topPatch.evidence?.patch_number ? ` #${topPatch.evidence.patch_number}` : ''
      badgeText = `${ZONE_SYMBOLS[topPatch.zone_class]} ${zName}`
      badgeTone = 'high'
      title = `${activeFarm.name} · ${zName}${patchNum} (${acres(topPatch.area_m2)} ${lang === 'mr' ? 'एकर' : lang === 'hi' ? 'एकड़' : 'acres'})`
      step =
        (lang === 'en' && topPatch.evidence?.next_step) ||
        timeline?.alerts[0]?.message ||
        h.openPriorityPatch
    } else if (latestUsable) {
      badgeText = h.priorityBadgeClear
      badgeTone = 'clear'
      title = topGeo
        ? `${activeFarm.name} · All ${geo?.total_zones || 1} analyzed zones steady`
        : `${activeFarm.name} · ${h.clearFieldTitle}`
      step = topGeo ? topGeo.recommended_inspection : h.clearFieldStep
      whySummary = topGeo ? (topGeo.why_flagged || []).join(' ') : ''
      historicalNote = latestUsable.baseline_analysis_id
        ? `Compared with previous observation (${(latestUsable.comparison_summary?.baseline_date as string | undefined)?.slice(0, 10) || 'baseline'}).`
        : 'Single-date observation: historical comparison will appear once a second clear date is analyzed.'
    }

    const latestForecast = (weather?.daily || []).find(d => d.kind === 'forecast') || (weather?.daily || [])[0]
    const weatherLine =
      weather?.status === 'available' && latestForecast
        ? `${latestForecast.date}: ${latestForecast.temp_min_c ?? '—'}–${latestForecast.temp_max_c ?? '—'}°C, ${latestForecast.precip_mm ?? 0} mm (${weather.attribution})`
        : h.weatherUnavailable

    const speechParts = [
      title,
      `${h.actionWalkPrefix} ${step}`,
      obsDate
        ? `${h.lastUsableImage}: ${obsDate}, ${covPct}% ${h.clearCoverage}.`
        : `${h.lastUsableImage}: ${h.noUsableDate}.`,
      isStale && obsDate && ageDays !== null ? h.staleWarning(ageDays, obsDate) : '',
      h.checkOnFootReminder,
    ].filter(Boolean)

    return {
      topPatch,
      topGeo,
      geoAttentionCount,
      latestUsable,
      obsDate,
      ageDays,
      isStale,
      covPct,
      unknownPct,
      badgeText,
      badgeTone,
      title,
      step,
      whySummary,
      historicalNote,
      weatherLine,
      spokenText: speechParts.join(' '),
    }
  }, [activeFarm, analyses, activeAnalysis, zonesData, weather, timeline, lang, h])

  function toggleSpeech() {
    if (!summary) return
    if (speaking) {
      stopSpeaking()
      setSpeaking(false)
      return
    }
    setShowTranscript(true)
    const ok = speakText(summary.spokenText, lang, {
      onStart: () => {
        setSpeaking(true)
        setSpeechUnsupported(false)
      },
      onEnd: () => setSpeaking(false),
      onUnsupported: () => {
        setSpeaking(false)
        setSpeechUnsupported(true)
      },
    })
    if (!ok) {
      setSpeaking(false)
      setSpeechUnsupported(true)
    }
  }

  if (!farms.length) {
    return (
      <section aria-labelledby="empty-farm-heading">
        <div className="empty-farms">
          <div className="empty-illustration" aria-hidden="true" />
          <span className="empty-icon"><MapPin size={27} /></span>
          <p className="eyebrow">{h.eyebrow}</p>
          <h1 id="empty-farm-heading">{h.emptyHeading}</h1>
          <p>{h.emptyBody}</p>
          <button type="button" onClick={onAddFarm}>
            <Plus size={18} />
            {copy.addFirstFarm}
          </button>
        </div>
      </section>
    )
  }

  return (
    <div className="home-view">
      <div className="page-heading">
        <div>
          <p className="eyebrow">{h.eyebrow}</p>
          <h1>{h.title}</h1>
          <p>{h.subtitle}</p>
        </div>
        {farms.length > 1 && activeFarm && (
          <label className="home-farm-picker">
            {h.selectActiveFarm}
            <select value={activeFarm.id} onChange={e => onSelectFarm(e.target.value)}>
              {farms.map(f => (
                <option key={f.id} value={f.id}>
                  {f.name} ({acres(f.area_m2)} ac)
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      {summary && activeFarm && (
        <section className={`panel home-priority-card home-tone-${summary.badgeTone}`} aria-labelledby="home-priority-title">
          <div className="home-priority-top">
            <span className={`home-priority-badge tone-${summary.badgeTone}`}>{summary.badgeText}</span>
            {user.read_aloud && (
              <div className="home-voice-actions">
                <button type="button" className="secondary" onClick={toggleSpeech} aria-pressed={speaking}>
                  {speaking ? <VolumeX size={16} /> : <Volume2 size={16} />}
                  {speaking ? h.stopReading : h.listenAloud}
                </button>
                <button
                  type="button"
                  className="secondary"
                  aria-expanded={showTranscript}
                  onClick={() => setShowTranscript(v => !v)}
                >
                  {h.showTranscript}
                </button>
              </div>
            )}
          </div>

          <h2 id="home-priority-title">{summary.title}</h2>
          <p className="home-next-action">
            <strong>{h.actionWalkPrefix}</strong> {summary.step}
          </p>
          {summary.whySummary && (
            <p className="hint" style={{ marginTop: 4 }}>
              <strong>Why this area:</strong> {summary.whySummary}
              {summary.historicalNote ? ` (${summary.historicalNote})` : ''}
            </p>
          )}

          {summary.isStale && summary.obsDate && summary.ageDays !== null && (
            <div className="map-note home-stale-warning" role="status">
              <AlertTriangle size={16} aria-hidden="true" />
              <span>{h.staleWarning(summary.ageDays, summary.obsDate)}</span>
            </div>
          )}

          <div className="home-facts-grid">
            <div className="home-fact-box">
              <span className="eyebrow">{h.lastUsableImage}</span>
              <strong>{summary.obsDate || h.noUsableDate}</strong>
              <small>
                {summary.covPct !== null
                  ? `${summary.covPct}% ${h.clearCoverage} · ${summary.unknownPct}% ${h.unknownCoverage}`
                  : activeAnalysis?.state === 'no_data'
                    ? h.cloudyTitle
                    : h.noAnalysisYetTitle}
              </small>
            </div>
            <div className="home-fact-box">
              <span className="eyebrow">{h.weatherSummary}</span>
              <strong>
                <CloudRain size={15} aria-hidden="true" />{' '}
                {weather?.status === 'available' ? copy.alertsTab.available : copy.alertsTab.unavailable}
              </strong>
              <small>
                {summary.weatherLine}
                {monitoring?.downtime_active ? ` · ! ${monitoring.latest_check?.status}` : ''}
              </small>
            </div>
          </div>

          {(showTranscript || speechUnsupported) && (
            <div className="home-transcript" role="region" aria-label={h.transcriptLabel}>
              <strong>{h.transcriptLabel}</strong>
              {speechUnsupported && <small>{h.speechUnsupportedNote}</small>}
              <p>{summary.spokenText}</p>
            </div>
          )}

          <div className="home-cta-row">
            <button type="button" onClick={() => onOpenFarm(activeFarm.id)}>
              {summary.latestUsable ? h.openPriorityPatch : h.getSatelliteImage}
              <ArrowUpRight size={17} />
            </button>
            <button type="button" className="secondary" onClick={() => onNavigate('ask-ai')}>
              <Bot size={16} />
              {h.askAiField}
            </button>
          </div>
          <p className="hint">{h.checkOnFootReminder}</p>
        </section>
      )}

      <section className="home-farms-section" aria-labelledby="saved-farms-heading">
        <div className="page-heading">
          <div>
            <p className="eyebrow">{copy.myFarms.toUpperCase()}</p>
            <h2 id="saved-farms-heading">{h.savedFieldsHeading}</h2>
          </div>
          <button type="button" className="secondary" onClick={onAddFarm}>
            <Plus size={18} />
            {copy.addFarm}
          </button>
        </div>

        <div className="farm-summary">
          <span>
            <b>{total || farms.length}</b> {h.savedFarmsCount(total || farms.length)}
          </span>
          <span>{h.ownerPrivacyNote}</span>
        </div>

        <div className="farm-cards">
          {farms.map((farm, i) => (
            <button key={farm.id} className="farm-card" onClick={() => onOpenFarm(farm.id)} disabled={busy}>
              <div className={'farm-card-art art-' + (i % 3)}>
                <Sprout size={37} />
                <span>{h.boundarySaved}</span>
              </div>
              <div className="farm-card-body">
                <h3>{farm.name}</h3>
                <p>
                  <MapPin size={15} />
                  {acres(farm.area_m2)} acres <span>· {hectares(farm.area_m2)} ha</span>
                </p>
                <div>
                  {h.openFarm} <ArrowUpRight size={19} />
                </div>
              </div>
            </button>
          ))}
        </div>

        {farms.length < total && (
          <button type="button" className="secondary" disabled={busy} onClick={onLoadMore}>
            {h.loadMoreFarms}
          </button>
        )}

        <div className="farm-help">
          <Leaf size={19} />
          <p>{h.checkOnFootReminder}</p>
        </div>
      </section>
    </div>
  )
}
