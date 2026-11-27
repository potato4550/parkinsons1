import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

/** Predicted 3D protein structure (AlphaFold DB) for a gene, in a large overlay window.
 *  Gene -> UniProt accession (rest.uniprot.org) -> AlphaFold model (alphafold.ebi.ac.uk) -> 3Dmol.js.
 *  Illustration only: the protein's shape does not explain a region's gene-enrichment signal. */

const KNOWN: Record<string, string> = { // UniProt accessions used when the live lookup is unreachable
  SNCA: 'P37840', LRRK2: 'Q5S007', PRKN: 'O60260', PARK2: 'O60260', PINK1: 'Q9BXM7', PARK7: 'Q99497', GBA: 'P04062', GBA1: 'P04062',
  MAPT: 'P10636', APP: 'P05067', TREM2: 'Q9NZC2', APOE: 'P02649', STK39: 'Q9UEE5', RIT2: 'Q99578',
}
// Well-documented pathogenic variants, shown as sticks (residue numbers follow the UniProt canonical sequence)
const VARIANTS: Record<string, { pos: number; label: string }[]> = {
  P37840: [{ pos: 30, label: 'A30P' }, { pos: 46, label: 'E46K' }, { pos: 53, label: 'A53T' }],
  Q5S007: [{ pos: 2019, label: 'G2019S' }],
}
const PLDDT = [[90, '#0053D6', 'Very high (>90)'], [70, '#65CBF3', 'Confident (70–90)'], [50, '#FFDB13', 'Low (50–70)'], [0, '#FF7D45', 'Very low (<50)']] as const
const plddtColor = (b: number) => (PLDDT.find(([t]) => b >= t) ?? PLDDT[3])[1]

interface Info { accession: string; protein: string; fn: string; pdbText: string; entry: string; meanPlddt: number | null }

const cacheGet = (k: string) => { try { const v = sessionStorage.getItem(k); return v ? (JSON.parse(v) as Omit<Info, 'pdbText'>) : null } catch { return null } }
const cacheSet = (k: string, v: unknown) => { try { sessionStorage.setItem(k, JSON.stringify(v)) } catch { /* storage unavailable */ } }

async function loadInfo(gene: string, signal: AbortSignal): Promise<Info> {
  const key = `protein:${gene}`; const cached = cacheGet(key)
  let accession = cached?.accession ?? '', protein = cached?.protein ?? '', fn = cached?.fn ?? ''
  if (!accession) {
    try {
      const q = encodeURIComponent(`gene_exact:${gene} AND organism_id:9606 AND reviewed:true`)
      const r = await fetch(`https://rest.uniprot.org/uniprotkb/search?query=${q}&fields=accession,protein_name,cc_function&format=json&size=1`, { signal })
      const j = await r.json(); const hit = j.results?.[0]
      if (hit) {
        accession = hit.primaryAccession
        protein = hit.proteinDescription?.recommendedName?.fullName?.value ?? hit.proteinDescription?.submissionNames?.[0]?.fullName?.value ?? ''
        fn = hit.comments?.find((c: { commentType: string }) => c.commentType === 'FUNCTION')?.texts?.[0]?.value ?? ''
      }
    } catch (e) { if ((e as Error).name === 'AbortError') throw e }
  }
  if (!accession) accession = KNOWN[gene.toUpperCase()] ?? ''
  if (!accession) throw new Error(`No human protein was found for gene “${gene}”.`)
  const r = await fetch(`https://alphafold.ebi.ac.uk/api/prediction/${accession}`, { signal })
  if (!r.ok) throw new Error(`AlphaFold has no predicted structure for ${gene} (${accession}).`)
  const arr = await r.json(); const m = arr?.[0]
  if (!m?.pdbUrl) throw new Error(`AlphaFold has no structure file for ${gene} (${accession}).`)
  const pdbText = await (await fetch(m.pdbUrl, { signal })).text()
  cacheSet(key, { accession, protein, fn, entry: m.entryId, meanPlddt: m.globalMetricValue ?? null })
  return { accession, protein, fn, pdbText, entry: m.entryId, meanPlddt: m.globalMetricValue ?? null }
}

type Mode = 'cartoon' | 'surface'
export function ProteinViewer({ gene, context, onClose }: { gene: string; context?: string; onClose: () => void }) {
  const host = useRef<HTMLDivElement>(null)
  const view = useRef<any>(null) // eslint-disable-line @typescript-eslint/no-explicit-any
  const [info, setInfo] = useState<Info | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [mode, setMode] = useState<Mode>('cartoon')
  const [spin, setSpin] = useState(true)
  const [ready, setReady] = useState(false)

  useEffect(() => {
    const ac = new AbortController(); setInfo(null); setErr(null); setReady(false)
    loadInfo(gene, ac.signal).then(setInfo).catch((e: Error) => { if (e.name !== 'AbortError') setErr(e.message.startsWith('Failed') || e.message.includes('fetch') ? 'Could not reach the structure database. Check the internet connection and try again.' : e.message) })
    return () => ac.abort()
  }, [gene])
  useEffect(() => { const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose(); window.addEventListener('keydown', k); return () => window.removeEventListener('keydown', k) }, [onClose])

  useEffect(() => { // build the scene once the structure text is here
    if (!info || !host.current) return; let dead = false
    import('3dmol').then((mod) => {
      if (dead || !host.current) return
      const $3Dmol = (mod as any).default ?? mod // eslint-disable-line @typescript-eslint/no-explicit-any
      host.current.innerHTML = ''
      const v = $3Dmol.createViewer(host.current, { backgroundColor: '#0b1215', antialias: true, id: 'protein-3d' })
      v.addModel(info.pdbText, 'pdb'); view.current = v; setReady(true)
    })
    return () => { dead = true; try { view.current?.clear() } catch { /* ignore */ } view.current = null }
  }, [info])

  useEffect(() => { // (re)style whenever mode or spin changes
    const v = view.current; if (!ready || !v || !info) return
    v.removeAllSurfaces(); v.removeAllLabels()
    v.setStyle({}, { cartoon: { colorfunc: (a: { b: number }) => plddtColor(a.b), thickness: 0.4, arrows: true, opacity: mode === 'surface' ? 0.35 : 1 } })
    if (mode === 'surface') v.addSurface('VDW', { opacity: 0.85, colorfunc: (a: { b: number }) => plddtColor(a.b) }, {})
    for (const x of VARIANTS[info.accession] ?? []) {
      v.addStyle({ resi: x.pos }, { stick: { radius: 0.28, colorscheme: 'magentaCarbon' } })
      v.addLabel(x.label, { position: { resi: x.pos }, backgroundColor: '#ff2d95', fontColor: 'white', fontSize: 13, borderRadius: 4, backgroundOpacity: 0.9, showBackground: true, inFront: true }, { resi: x.pos })
    }
    v.resize(); v.zoomTo(); v.zoom(1.5); v.render(); v.spin(spin ? 'y' : false, 0.6)
  }, [ready, mode, spin, info])

  const variants = info ? VARIANTS[info.accession] : undefined
  return createPortal(
    <div className="protein-overlay" role="dialog" aria-modal="true" aria-label={`3D protein structure for ${gene}`} onClick={onClose}>
      <div className="protein-window" onClick={(e) => e.stopPropagation()}>
        <header><div><strong>{gene}</strong>{info?.protein && <span> · {info.protein}</span>}<div className="protein-sub">Predicted protein structure (AlphaFold){info ? ` · ${info.accession}` : ''}{info?.meanPlddt != null ? ` · mean confidence ${info.meanPlddt.toFixed(0)}` : ''}</div></div>
          <button onClick={onClose} aria-label="Close protein viewer">×</button></header>
        <div className="protein-stage">
          <div ref={host} className="protein-canvas" />
          {!info && !err && <p className="protein-msg" role="status">Loading structure for {gene}…</p>}
          {err && <p className="protein-msg" role="alert">{err}</p>}
        </div>
        {info && (
          <div className="protein-controls">
            <button onClick={() => setMode(mode === 'cartoon' ? 'surface' : 'cartoon')}>{mode === 'cartoon' ? 'Show surface' : 'Show ribbon'}</button>
            <button onClick={() => setSpin(!spin)}>{spin ? 'Pause rotation' : 'Rotate'}</button>
            <button onClick={() => { view.current?.resize(); view.current?.zoomTo(); view.current?.zoom(1.5); view.current?.render() }}>Reset view</button>
            <span className="protein-legend">{PLDDT.map(([, c, l]) => <span key={l}><i style={{ background: c }} />{l}</span>)}</span>
          </div>
        )}
        {info?.fn && <p className="protein-fn"><strong>What it does (UniProt):</strong> {info.fn.length > 380 ? info.fn.slice(0, 380).replace(/\s\S*$/, '') + '…' : info.fn}</p>}
        {variants && <p className="protein-fn">Pink sticks: well-known disease-linked variants ({variants.map((x) => x.label).join(', ')}).</p>}
        {context && <p className="protein-fn">{context}</p>}
        <p className="caution">Illustration only. This is the AlphaFold-predicted shape of the protein this gene makes. It does not explain why this brain region has a gene signal, and it is not evidence of disease. Colour shows prediction confidence, not biology.</p>
      </div>
    </div>,
    document.body,
  )
}
