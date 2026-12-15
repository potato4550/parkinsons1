import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { computeHBonds, type Atom, type HBond } from './hbonds'
import { assignSS, type Residue, type Summary } from './ss'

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

// Larger proteins (with atoms and bonds drawn around them) need a wider view, or they run off the edge while rotating
const fitZoom = (residues: number) => (residues <= 150 ? 1.4 : residues <= 400 ? 1.2 : 1.0)
type Mode = 'cartoon' | 'surface'
type BondMode = 'off' | 'backbone' | 'all' | 'variants'
type ColorMode = 'confidence' | 'structure' | 'rainbow'
const SS_COLOR = { H: '#ff5d73', E: '#ffd23f', C: '#9fb3ba' } as const
const SS_NAME = { H: 'Helix', E: 'β-strand', C: 'Loop / coil' } as const
export function ProteinViewer({ gene, context, onClose }: { gene: string; context?: string; onClose: () => void }) {
  const host = useRef<HTMLDivElement>(null)
  const view = useRef<any>(null) // eslint-disable-line @typescript-eslint/no-explicit-any
  const [info, setInfo] = useState<Info | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [mode, setMode] = useState<Mode>('cartoon')
  const [spin, setSpin] = useState(true)
  const [ready, setReady] = useState(false)
  const [bondMode, setBondMode] = useState<BondMode>('off')
  const [colorMode, setColorMode] = useState<ColorMode>('confidence')
  const [atomsOn, setAtomsOn] = useState(true)
  const [bonds, setBonds] = useState<HBond[]>([])
  const [struct, setStruct] = useState<{ residues: Residue[]; summary: Summary; size: number } | null>(null)
  const [selRes, setSelRes] = useState<string | null>(null)
  const seqRef = useRef<HTMLDivElement>(null)
  useEffect(() => { if (selRes) seqRef.current?.querySelector(`[data-key="${selRes}"]`)?.scrollIntoView({ block: 'nearest' }) }, [selRes])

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
      const model = v.addModel(info.pdbText, 'pdb'); view.current = v
      v.setClickable({}, true, (a: any) => { if (a) setSelRes((cur) => (cur === `${a.chain}:${a.resi}` ? null : `${a.chain}:${a.resi}`)) }) // eslint-disable-line @typescript-eslint/no-explicit-any
      const atoms: Atom[] = model.selectedAtoms({}).map((a: any) => ({ serial: a.serial, chain: a.chain, resi: a.resi, resn: a.resn, name: a.atom, elem: a.elem, x: a.x, y: a.y, z: a.z, b: a.b })) // eslint-disable-line @typescript-eslint/no-explicit-any
      try { const hb = computeHBonds(atoms); setBonds(hb); setAtomsOn(hb.length <= 400) } catch { setBonds([]) } // many bonds: start with atoms hidden so the fold stays visible
      try {
        const st = assignSS(atoms); const ssOf = new Map(st.residues.map((r) => [r.key, r.ss])); const arr = st.residues
        const first = new Set<string>(), last = new Set<string>()
        arr.forEach((r, i) => { const pv = arr[i - 1], nx = arr[i + 1]; if (r.ss !== 'C') { if (!pv || pv.ss !== r.ss || pv.chain !== r.chain) first.add(r.key); if (!nx || nx.ss !== r.ss || nx.chain !== r.chain) last.add(r.key) } })
        for (const a of model.selectedAtoms({}) as any[]) { // eslint-disable-line @typescript-eslint/no-explicit-any
          const k = `${a.chain}:${a.resi}`, s = ssOf.get(k) ?? 'C'
          a.ss = s === 'H' ? 'h' : s === 'E' ? 's' : 'c'; a.ssbegin = first.has(k); a.ssend = last.has(k)
        }
        const xs = atoms.map((a) => a.x), ys = atoms.map((a) => a.y), zs = atoms.map((a) => a.z)
        const size = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), Math.max(...zs) - Math.min(...zs))
        setStruct({ ...st, size })
      } catch { setStruct(null) }
      setReady(true)
    })
    return () => { dead = true; try { view.current?.clear() } catch { /* ignore */ } view.current = null }
  }, [info])

  const shown = (() => {
    if (!info || bondMode === 'off') return [] as HBond[]
    if (bondMode === 'backbone') return bonds.filter((b) => b.kind === 'backbone')
    if (bondMode === 'variants') {
      const vs = VARIANTS[info.accession] ?? []; if (!vs.length) return []
      const ca = view.current?.getModel().selectedAtoms({ atom: 'CA', resi: vs.map((x) => x.pos) }) ?? []
      return bonds.filter((b) => ca.some((c: { x: number; y: number; z: number }) => [b.donor, b.acceptor].some((a) => Math.hypot(a.x - c.x, a.y - c.y, a.z - c.z) < 10)))
    }
    return bonds
  })()
  const bondKey = `${bondMode}:${bonds.length}`

  useEffect(() => { // (re)style whenever any display option changes
    const v = view.current; if (!ready || !v || !info) return
    v.removeAllSurfaces(); v.removeAllLabels(); v.removeAllShapes()
    const ssMap = new Map((struct?.residues ?? []).map((r) => [r.key, r.ss]))
    const ssColor = (a: { chain: string; resi: number }) => SS_COLOR[ssMap.get(`${a.chain}:${a.resi}`) ?? 'C']
    const cart = colorMode === 'rainbow' ? { color: 'spectrum' } : colorMode === 'structure' ? { colorfunc: ssColor } : { colorfunc: (a: { b: number }) => plddtColor(a.b) }
    v.setStyle({}, { cartoon: { ...cart, thickness: 0.4, arrows: true, opacity: mode === 'surface' ? 0.35 : 1 } })
    if (mode === 'surface') v.addSurface('VDW', { opacity: 0.85, ...(colorMode === 'rainbow' ? { color: 'white' } : colorMode === 'structure' ? { colorfunc: ssColor } : { colorfunc: (a: { b: number }) => plddtColor(a.b) }) }, {})
    if (shown.length) {
      if (atomsOn) { // ball-and-stick for the residues that make the bonds: grey carbon, blue N, red O
        const keys = new Set<string>(); for (const b of shown) { keys.add(`${b.donor.chain}:${b.donor.resi}`); keys.add(`${b.acceptor.chain}:${b.acceptor.resi}`) }
        const byChain = new Map<string, number[]>(); for (const k of keys) { const [c, r] = k.split(':'); (byChain.get(c) ?? byChain.set(c, []).get(c)!).push(Number(r)) }
        for (const [chain, resi] of byChain) v.addStyle({ chain, resi }, { stick: { radius: 0.13, colorscheme: 'whiteCarbon' }, sphere: { scale: 0.24, colorscheme: 'whiteCarbon' } })
      }
      for (const b of shown) v.addCylinder({ start: { x: b.donor.x, y: b.donor.y, z: b.donor.z }, end: { x: b.acceptor.x, y: b.acceptor.y, z: b.acceptor.z }, radius: 0.1, fromCap: 1, toCap: 1, color: '#ffe14d', dashed: true, dashLength: 0.22, gapLength: 0.14 })
    }
    if (selRes) { const [c, r] = selRes.split(':'); v.addStyle({ chain: c, resi: Number(r) }, { stick: { radius: 0.3, colorscheme: 'yellowCarbon' } }); v.addStyle({ chain: c, resi: Number(r), atom: 'CA' }, { sphere: { radius: 3, color: '#ffd23f', opacity: 1 } }); v.addLabel(`${struct?.residues.find((x) => x.key === selRes)?.resn ?? ''} ${r}`, { position: { chain: c, resi: Number(r) }, backgroundColor: '#ffd23f', fontColor: '#111', fontSize: 13, borderRadius: 4, backgroundOpacity: 0.95, showBackground: true, inFront: true }, { chain: c, resi: Number(r) }) }
    for (const x of VARIANTS[info.accession] ?? []) {
      v.addStyle({ resi: x.pos }, { stick: { radius: 0.28, colorscheme: 'magentaCarbon' } })
      v.addLabel(x.label, { position: { resi: x.pos }, backgroundColor: '#ff2d95', fontColor: 'white', fontSize: 13, borderRadius: 4, backgroundOpacity: 0.9, showBackground: true, inFront: true }, { resi: x.pos })
    }
    v.resize(); v.zoomTo(); v.zoom(fitZoom(struct?.summary.length ?? 0)); v.render(); v.spin(spin ? 'y' : false, 0.6)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, mode, spin, info, colorMode, atomsOn, bondKey, struct, selRes])

  // Double-click the structure -> open the protein's UniProt entry (UniProt Consortium: EMBL-EBI, SIB, PIR): function, disease links, variants, references
  useEffect(() => {
    const el = host.current
    if (!el || !info || !/^[A-Z0-9]{6,10}$/.test(info.accession)) return
    const open = () => { window.open(`https://www.uniprot.org/uniprotkb/${encodeURIComponent(info.accession)}/entry`, '_blank', 'noopener,noreferrer') }
    el.addEventListener('dblclick', open)
    return () => el.removeEventListener('dblclick', open)
  }, [info])
  const variants = info ? VARIANTS[info.accession] : undefined
  return createPortal(
    <div className="protein-overlay" role="dialog" aria-modal="true" aria-label={`3D protein structure for ${gene}`} onClick={onClose}>
      <div className="protein-window" onClick={(e) => e.stopPropagation()}>
        <header><div><strong>{gene}</strong>{info?.protein && <span> · {info.protein}</span>}<div className="protein-sub">Predicted protein structure (AlphaFold){info ? ` · ${info.accession}` : ''}{info?.meanPlddt != null ? ` · mean confidence ${info.meanPlddt.toFixed(0)}` : ''}{info ? ' · double-click the structure for its UniProt page' : ''}</div></div>
          <button onClick={onClose} aria-label="Close protein viewer">×</button></header>
        <div className="protein-stage">
          <div ref={host} className="protein-canvas" title="Double-click to open this protein’s UniProt page" />
          {!info && !err && <p className="protein-msg" role="status">Loading structure for {gene}…</p>}
          {err && <p className="protein-msg" role="alert">{err}</p>}
        </div>
        {info && (
          <div className="protein-controls">
            <button onClick={() => setMode(mode === 'cartoon' ? 'surface' : 'cartoon')}>{mode === 'cartoon' ? 'Show surface' : 'Show ribbon'}</button>
            <button onClick={() => setSpin(!spin)}>{spin ? 'Pause rotation' : 'Rotate'}</button>
            <label className="protein-select">Colour by{' '}
              <select value={colorMode} onChange={(e) => setColorMode(e.target.value as ColorMode)}>
                <option value="confidence">Confidence</option><option value="structure">Structure (helix / sheet / loop)</option><option value="rainbow">Rainbow (chain order)</option>
              </select>
            </label>
            <label className="protein-select">Hydrogen bonds{' '}
              <select value={bondMode} onChange={(e) => setBondMode(e.target.value as BondMode)}>
                <option value="off">Off</option><option value="backbone">Backbone</option><option value="all">All</option>
                {variants && <option value="variants">Near disease variants</option>}
              </select>
            </label>
            {bondMode !== 'off' && <button onClick={() => setAtomsOn(!atomsOn)}>{atomsOn ? 'Hide atoms' : 'Show atoms'}</button>}
            <button onClick={() => { view.current?.resize(); view.current?.zoomTo(); view.current?.zoom(fitZoom(struct?.summary.length ?? 0)); view.current?.render() }}>Reset view</button>
            <span className="protein-legend">{colorMode === 'rainbow' ? <span>Rainbow runs from the start (blue) to the end (red) of the protein chain</span> : colorMode === 'structure' ? (['H', 'E', 'C'] as const).map((k) => <span key={k}><i style={{ background: SS_COLOR[k] }} />{SS_NAME[k]}</span>) : PLDDT.map(([, c, l]) => <span key={l}><i style={{ background: c }} />{l}</span>)}</span>
          </div>
        )}
        {info && struct && (
          <section className="protein-levels" aria-label="Levels of protein structure">
            <h3>Levels of protein structure</h3>
            <p><strong>1. Primary — amino-acid sequence.</strong> {struct.summary.length} residues. Click a letter to find it in the 3D view (a yellow ball marks it), or click the structure to find its letter.</p>
            <div className="protein-seq" ref={seqRef} role="group" aria-label="Amino-acid sequence">
              {struct.residues.map((r) => <button key={r.key} data-key={r.key} className={`seq-aa${selRes === r.key ? ' sel' : ''}`} style={{ color: SS_COLOR[r.ss] }} title={`${r.resn} ${r.resi} · ${SS_NAME[r.ss]} · confidence ${r.plddt.toFixed(0)}`} onClick={() => setSelRes(selRes === r.key ? null : r.key)}>{r.letter}</button>)}
            </div>
            <p><strong>2. Secondary — local shape.</strong> {Math.round(100 * struct.summary.helix)}% helix ({struct.summary.helices} {struct.summary.helices === 1 ? 'helix' : 'helices'}), {Math.round(100 * struct.summary.strand)}% β-strand ({struct.summary.strands} {struct.summary.strands === 1 ? 'strand' : 'strands'}), {Math.round(100 * struct.summary.coil)}% loop or coil. Letters above are coloured the same way. Estimated from backbone hydrogen bonds with a simplified DSSP method, so it can differ slightly from published assignments.</p>
            <p><strong>3. Tertiary — overall 3D fold.</strong> This is the single folded chain shown above, about {struct.size.toFixed(0)} Å across{info.meanPlddt != null ? `, with mean prediction confidence ${info.meanPlddt.toFixed(0)} out of 100` : ''}. Parts with confidence below 70 (orange or yellow in the confidence colouring) may be flexible or unstructured.</p>
            <p><strong>4. Quaternary — how chains assemble.</strong> Not shown: AlphaFold predicts one chain at a time.</p>
            <p><strong>Fold family names</strong> (for example CATH or SCOP classes) are not given by AlphaFold. See them for this protein here:{' '}
              <a href={`https://www.ebi.ac.uk/interpro/protein/UniProt/${info.accession}/`} target="_blank" rel="noreferrer">InterPro (domains and CATH-Gene3D)</a> ·{' '}
              <a href={`https://alphafold.ebi.ac.uk/entry/${info.accession}`} target="_blank" rel="noreferrer">AlphaFold DB</a> ·{' '}
              <a href={`https://www.uniprot.org/uniprotkb/${info.accession}`} target="_blank" rel="noreferrer">UniProt</a> ·{' '}
              <a href={`https://www.ebi.ac.uk/pdbe/pdbe-kb/proteins/${info.accession}`} target="_blank" rel="noreferrer">PDBe-KB</a>
            </p>
          </section>
        )}
        {bondMode !== 'off' && <p className="protein-fn">{shown.length} hydrogen bonds shown (yellow dashes; {shown.filter((b) => b.kind === 'backbone').length} backbone, {shown.filter((b) => b.kind === 'side').length} side chain), only between well-predicted residues (confidence ≥ 70). They are estimated from the atom positions of a predicted structure, not measured.</p>}
        {info?.fn && <p className="protein-fn"><strong>What it does (UniProt):</strong> {info.fn.length > 380 ? info.fn.slice(0, 380).replace(/\s\S*$/, '') + '…' : info.fn}</p>}
        {variants && <p className="protein-fn">Pink sticks: well-known disease-linked variants ({variants.map((x) => x.label).join(', ')}).</p>}
        {context && <p className="protein-fn">{context}</p>}
        <p className="caution">Illustration only. This is the AlphaFold-predicted shape of the protein this gene makes. It does not explain why this brain region has a gene signal, and it is not evidence of disease. Colours show prediction confidence or structure type, not biology.</p>
      </div>
    </div>,
    document.body,
  )
}
