/** Simplified DSSP secondary-structure assignment (Kabsch & Sander 1983) from backbone hydrogen bonds.
 *  H = helix (α, plus 3-10), E = β-strand (in a bridge ladder), C = loop/coil. Approximate: it can differ slightly from published DSSP. */
import { computeHBonds, type Atom } from './hbonds'

export type SS = 'H' | 'E' | 'C'
const three2one: Record<string, string> = { ALA: 'A', ARG: 'R', ASN: 'N', ASP: 'D', CYS: 'C', GLN: 'Q', GLU: 'E', GLY: 'G', HIS: 'H', ILE: 'I', LEU: 'L', LYS: 'K', MET: 'M', PHE: 'F', PRO: 'P', SER: 'S', THR: 'T', TRP: 'W', TYR: 'Y', VAL: 'V' }

export interface Residue { key: string; chain: string; resi: number; resn: string; letter: string; ss: SS; plddt: number }
export interface Summary { helix: number; strand: number; coil: number; helices: number; strands: number; length: number }

export function assignSS(atoms: Atom[]): { residues: Residue[]; summary: Summary } {
  const byKey = new Map<string, Residue>(), order: string[] = []
  for (const a of atoms) {
    const k = `${a.chain}:${a.resi}`
    if (!byKey.has(k)) { byKey.set(k, { key: k, chain: a.chain, resi: a.resi, resn: a.resn, letter: three2one[a.resn] ?? 'X', ss: 'C', plddt: a.b }); order.push(k) }
    if (a.name === 'CA') byKey.get(k)!.plddt = a.b
  }
  const bonds = computeHBonds(atoms, 0).filter((b) => b.kind === 'backbone')
  const hb = new Set<string>() // `${donor residue}>${acceptor residue}`: N-H of donor bonds to C=O of acceptor
  for (const b of bonds) hb.add(`${b.donor.chain}:${b.donor.resi}>${b.acceptor.chain}:${b.acceptor.resi}`)
  const H = (c1: string, r1: number, c2: string, r2: number) => hb.has(`${c1}:${r1}>${c2}:${r2}`)
  const turn = (n: number, k: string) => { const r = byKey.get(k)!; return H(r.chain, r.resi + n, r.chain, r.resi) } // C=O of i bonded to N-H of i+n
  const mark = new Map<string, SS>()
  for (const n of [4, 3]) { // α-helix first, then 3-10 where not already helix
    for (const k of order) {
      const r = byKey.get(k)!, prev = `${r.chain}:${r.resi - 1}`
      if (byKey.has(prev) && turn(n, prev) && turn(n, k)) for (let j = 0; j < n; j++) { const kk = `${r.chain}:${r.resi + j}`; if (byKey.has(kk) && !mark.has(kk)) mark.set(kk, 'H') }
    }
  }
  // β bridges
  const bridge = new Set<string>()
  const keys = order
  for (const ki of keys) for (const kj of keys) {
    if (ki >= kj) continue
    const a = byKey.get(ki)!, b = byKey.get(kj)!
    if (a.chain === b.chain && Math.abs(a.resi - b.resi) < 3) continue
    const at = (r: Residue, d: number) => ({ c: r.chain, i: r.resi + d })
    const hh = (x: { c: string; i: number }, y: { c: string; i: number }) => H(x.c, x.i, y.c, y.i)
    const par = (hh(at(a, -1), at(b, 0)) && hh(at(b, 0), at(a, 1))) || (hh(at(b, -1), at(a, 0)) && hh(at(a, 0), at(b, 1)))
    const anti = (hh(at(a, 0), at(b, 0)) && hh(at(b, 0), at(a, 0))) || (hh(at(a, -1), at(b, 1)) && hh(at(b, -1), at(a, 1)))
    if (par || anti) { bridge.add(ki); bridge.add(kj) }
  }
  for (const k of order) {
    const r = byKey.get(k)!
    if (bridge.has(k) && (bridge.has(`${r.chain}:${r.resi - 1}`) || bridge.has(`${r.chain}:${r.resi + 1}`)) && !mark.has(k)) mark.set(k, 'E')
  }
  const residues = order.map((k) => { const r = byKey.get(k)!; r.ss = mark.get(k) ?? 'C'; return r })
  const count = (s: SS) => residues.filter((r) => r.ss === s).length
  const runs = (s: SS) => { let n = 0; residues.forEach((r, i) => { if (r.ss === s && !(i > 0 && residues[i - 1].ss === s && residues[i - 1].chain === r.chain)) n++ }); return n }
  const L = residues.length || 1
  return { residues, summary: { helix: count('H') / L, strand: count('E') / L, coil: count('C') / L, helices: runs('H'), strands: runs('E'), length: residues.length } }
}
