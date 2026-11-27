/** Approximate hydrogen-bond detection for a protein model that has no hydrogen atoms (e.g. AlphaFold).
 *  Backbone N–H···O=C: DSSP electrostatic energy (Kabsch & Sander 1983), H placed from the previous residue's C=O.
 *  Side chains: donor/acceptor heavy atoms 2.6–3.4 Å apart (no angle test, so it can over-report). Geometry only. */
export interface Atom { serial: number; chain: string; resi: number; resn: string; name: string; elem: string; x: number; y: number; z: number; b: number }
export interface HBond { donor: Atom; acceptor: Atom; dist: number; kind: 'backbone' | 'side' }

const SC_DONORS: Record<string, string[]> = { ARG: ['NE', 'NH1', 'NH2'], ASN: ['ND2'], GLN: ['NE2'], HIS: ['ND1', 'NE2'], LYS: ['NZ'], TRP: ['NE1'], SER: ['OG'], THR: ['OG1'], TYR: ['OH'] }
const SC_ACCEPTORS: Record<string, string[]> = { ASP: ['OD1', 'OD2'], GLU: ['OE1', 'OE2'], ASN: ['OD1'], GLN: ['OE1'], HIS: ['ND1', 'NE2'], SER: ['OG'], THR: ['OG1'], TYR: ['OH'] }
const d3 = (a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z)

export function computeHBonds(atoms: Atom[], minConfidence = 70): HBond[] {
  const key = (a: Atom) => `${a.chain}:${a.resi}`
  const res = new Map<string, Record<string, Atom>>()
  for (const a of atoms) { const k = key(a); if (!res.has(k)) res.set(k, {}); res.get(k)![a.name] = a }
  const donors: { atom: Atom; backbone: boolean; h?: { x: number; y: number; z: number } }[] = []
  const acceptors: { atom: Atom; backbone: boolean }[] = []
  for (const [k, r] of res) {
    const [chain, resiS] = k.split(':'); const resi = Number(resiS); const resn = (r.CA ?? r.N ?? r.C ?? Object.values(r)[0]).resn
    if (r.O) acceptors.push({ atom: r.O, backbone: true })
    const prev = res.get(`${chain}:${resi - 1}`)
    if (r.N && resn !== 'PRO' && prev?.C && prev?.O) {
      const v = { x: prev.C.x - prev.O.x, y: prev.C.y - prev.O.y, z: prev.C.z - prev.O.z }, n = Math.hypot(v.x, v.y, v.z) || 1
      donors.push({ atom: r.N, backbone: true, h: { x: r.N.x + v.x / n, y: r.N.y + v.y / n, z: r.N.z + v.z / n } })
    }
    for (const nme of SC_DONORS[resn] ?? []) if (r[nme]) donors.push({ atom: r[nme], backbone: false })
    for (const nme of SC_ACCEPTORS[resn] ?? []) if (r[nme]) acceptors.push({ atom: r[nme], backbone: false })
  }
  const CELL = 3.5, grid = new Map<string, typeof acceptors>(), cell = (v: number) => Math.floor(v / CELL)
  for (const a of acceptors) { const g = `${cell(a.atom.x)},${cell(a.atom.y)},${cell(a.atom.z)}`; (grid.get(g) ?? grid.set(g, []).get(g)!).push(a) }
  const out: HBond[] = [], seen = new Set<string>()
  for (const d of donors) {
    if (d.atom.b < minConfidence) continue
    const cx = cell(d.atom.x), cy = cell(d.atom.y), cz = cell(d.atom.z)
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++) for (const a of grid.get(`${cx + i},${cy + j},${cz + k}`) ?? []) {
      if (a.atom.b < minConfidence || (a.atom.chain === d.atom.chain && a.atom.resi === d.atom.resi)) continue
      const dist = d3(d.atom, a.atom); if (dist > 3.5) continue
      const gap = a.atom.chain === d.atom.chain ? Math.abs(a.atom.resi - d.atom.resi) : 99
      if (d.backbone && a.backbone) {
        if (gap < 3) continue
        const prevC = res.get(`${a.atom.chain}:${a.atom.resi}`)?.C; if (!prevC || !d.h) continue
        const rON = dist, rCH = d3(prevC, d.h), rOH = d3(a.atom, d.h), rCN = d3(prevC, d.atom)
        if (0.084 * 332 * (1 / rON + 1 / rCH - 1 / rOH - 1 / rCN) > -0.5) continue // DSSP threshold, kcal/mol
        const id = `${d.atom.serial}-${a.atom.serial}`; if (!seen.has(id)) { seen.add(id); out.push({ donor: d.atom, acceptor: a.atom, dist, kind: 'backbone' }) }
      } else {
        if (dist < 2.6 || dist > 3.4 || gap < 1) continue
        if (d.backbone && d.h && d3(d.h, a.atom) > 2.7) continue // backbone N–H pointing away from the acceptor
        if (!d.backbone && !a.backbone && gap < 2 && d.atom.chain === a.atom.chain) continue
        const id = `${d.atom.serial}-${a.atom.serial}`; if (!seen.has(id)) { seen.add(id); out.push({ donor: d.atom, acceptor: a.atom, dist, kind: 'side' }) }
      }
    }
  }
  return out
}
