import type { RegionRecord } from '../types'

export interface Extras {
  percent: number; range_low: number; range_high: number; range_note: string
  status: 'ok' | 'unusual' | 'uncertain' | 'not_validated'; status_message: string; validated?: boolean; failed_checks?: string[]
  pushes_patient_like: { region_id: number; contribution: number }[]
  pushes_normal_like: { region_id: number; contribution: number }[]
  model_cv_auc: number
}
export interface Why {
  leading: 'parkinson' | 'alzheimer' | 'unclear'
  similarity: { parkinson: number; alzheimer: number }
  margin: number
  core_region_z: { parkinson: number | null; alzheimer: number | null }
  favours_parkinson: { region_id: number; delta: number }[]
  favours_alzheimer: { region_id: number; delta: number }[]
  note: string
}

export interface Schizo {
  similarity: number; label: string; match_percent: number
  group_shrinkage_z: Record<string, number>
  supports: { region_id: number; contribution: number }[]
  against: { region_id: number; contribution: number }[]
  other_similarity: { parkinson?: number; alzheimer?: number }; not_specific: boolean
  caveats: string[]; source: string
}

export function ScanExtras({ result, regions }: { result: { extras?: Extras | null; why?: Why | null; schizophrenia?: Schizo | null }; regions: RegionRecord[] }) {
  const e = result.extras, w = result.why, sz = result.schizophrenia
  const name = (id: number) => regions.find((r) => r.region_id === id)?.region_name ?? `Region ${id}`
  const list = (items: { region_id: number }[]) => items.map((i) => name(i.region_id)).join(', ') || 'none'
  const sd = (v: number | null) => (v === null ? 'n/a' : `${v >= 0 ? '+' : ''}${v.toFixed(1)} SD`)
  const title = w ? (w.leading === 'unclear' ? 'No clear match to either disease' : w.leading === 'parkinson' ? 'More Parkinson-like than Alzheimer-like' : 'More Alzheimer-like than Parkinson-like') : ''
  return (
    <div>
      {e && e.status !== 'ok' && <p className="caution" role="alert">⚠ {e.status_message}</p>}
      {e && e.status !== 'unusual' && <p><strong>{e.validated === false ? 'Exploratory estimate (NOT validated)' : 'Calibrated estimate'}: {e.percent}% patient-like</strong> (likely range {e.range_low}–{e.range_high}%). Calibrated so that scores near {e.percent}% matched real patients about that often in cross-validation. Model AUC {e.model_cv_auc.toFixed(2)}.</p>}
      {e && <p><strong>What pushed the score up</strong> (smaller grey matter than expected): {list(e.pushes_patient_like)}.</p>}
      {e && <p><strong>What pushed it down</strong> (looked normal or larger): {list(e.pushes_normal_like)}.</p>}
      {w && (
        <>
          <p><strong>Why: {title}</strong> (pattern match: Parkinson {w.similarity.parkinson.toFixed(2)}, Alzheimer {w.similarity.alzheimer.toFixed(2)}).</p>
          <p>Memory and temporal regions typical of Alzheimer’s: {sd(w.core_region_z.alzheimer)} from normal. Brainstem and basal ganglia regions typical of Parkinson’s: {sd(w.core_region_z.parkinson)} from normal.</p>
          {w.favours_parkinson.length > 0 && <p>Regions that favour Parkinson’s over Alzheimer’s: {list(w.favours_parkinson)}.</p>}
          {w.favours_alzheimer.length > 0 && <p>Regions that favour Alzheimer’s over Parkinson’s: {list(w.favours_alzheimer)}.</p>}
          <p className="caution">{w.note}</p>
        </>
      )}
      {sz && (
        <>
          <p><strong>Schizophrenia pattern (exploratory): {sz.label}</strong> — pattern match {sz.match_percent}% (similarity {sz.similarity.toFixed(2)}). This is a similarity to the findings reported in a literature review, not a probability and not a trained model.</p>
          {sz.not_specific && <p className="caution">This scan matches the Parkinson’s or Alzheimer’s pattern at least as well (Parkinson {sz.other_similarity.parkinson?.toFixed(2)}, Alzheimer {sz.other_similarity.alzheimer?.toFixed(2)}). The patterns overlap in the temporal lobe, so the schizophrenia match is not specific.</p>}
          {sz.supports.length > 0 && <p>Regions matching the schizophrenia pattern: {list(sz.supports)}.</p>}
          <p className="caution">{sz.caveats[1]} {sz.caveats[2]}</p>
        </>
      )}
      {e && <p className="caution">{e.range_note}.</p>}
    </div>
  )
}
