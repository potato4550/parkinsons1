/** Other bond types inferred from the atom positions of a predicted protein model (e.g. AlphaFold). Geometry only; nothing here is measured.
 *  - Peptide bond: C(i)–N(i+1), the covalent link between neighbouring amino acids (about 1.33 Å).
 *  - Disulfide bond: S–S between two cysteine side chains (about 2.0 Å); only exists in some proteins, mostly outside the cell.
 *  - Salt bridge: attraction between a negative (Asp/Glu) and a positive (Lys/Arg) side chain, nitrogen–oxygen distance up to 4 Å (Barlow & Thornton 1983). */
import type { Atom } from './hbonds'

export interface Pair { a: Atom; b: Atom; dist: number }
export interface OtherBonds { peptide: Pair[]; disulfide: Pair[]; salt: Pair[] }
export type BondKind = keyof OtherBonds

const d3 = (a: Atom, b: Atom) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z)
const NEG: Record<string, string[]> = { ASP: ['OD1', 'OD2'], GLU: ['OE1', 'OE2'] }
const POS: Record<string, string[]> = { LYS: ['NZ'], ARG: ['NE', 'NH1', 'NH2'] }

export function computeOtherBonds(atoms: Atom[], minConfidence = 70): OtherBonds {
  const res = new Map<string, Record<string, Atom>>(), order: string[] = []
  for (const at of atoms) { const k = `${at.chain}:${at.resi}`; if (!res.has(k)) { res.set(k, {}); order.push(k) } res.get(k)![at.name] = at }
  const out: OtherBonds = { peptide: [], disulfide: [], salt: [] }
  // peptide bonds: C of one residue to N of the next one in the same chain
  for (const k of order) {
    const [chain, r] = k.split(':'); const c = res.get(k)!.C, n = res.get(`${chain}:${Number(r) + 1}`)?.N
    if (c && n) { const dist = d3(c, n); if (dist > 1.0 && dist < 1.7) out.peptide.push({ a: c, b: n, dist }) }
  }
  // disulfide bonds: sulfur atoms of two cysteines
  const sg = atoms.filter((x) => x.resn === 'CYS' && x.name === 'SG' && x.b >= minConfidence)
  for (let i = 0; i < sg.length; i++) for (let j = i + 1; j < sg.length; j++) { const dist = d3(sg[i], sg[j]); if (dist >= 1.7 && dist <= 2.6) out.disulfide.push({ a: sg[i], b: sg[j], dist }) }
  // salt bridges: closest charged-atom pair for each acid/base residue pair, 4 Å or less, not neighbours in the chain
  const neg: Atom[] = [], pos: Atom[] = []
  for (const at of atoms) { if (at.b < minConfidence) continue; if (NEG[at.resn]?.includes(at.name)) neg.push(at); else if (POS[at.resn]?.includes(at.name)) pos.push(at) }
  const best = new Map<string, Pair>()
  for (const n of neg) for (const p of pos) {
    if (n.chain === p.chain && Math.abs(n.resi - p.resi) < 2) continue
    const dist = d3(n, p); if (dist > 4.0) continue
    const k = `${n.chain}:${n.resi}|${p.chain}:${p.resi}`; const cur = best.get(k)
    if (!cur || dist < cur.dist) best.set(k, { a: n, b: p, dist })
  }
  out.salt = [...best.values()]
  return out
}
