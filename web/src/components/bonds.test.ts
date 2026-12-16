import { describe, expect, it } from 'vitest'
import { computeOtherBonds } from './bonds'
import type { Atom } from './hbonds'

let serial = 0
const at = (resi: number, resn: string, name: string, x: number, y: number, z: number, b = 90): Atom => ({ serial: ++serial, chain: 'A', resi, resn, name, elem: name[0], x, y, z, b })

describe('computeOtherBonds', () => {
  it('finds a peptide bond between neighbouring residues, but not across a gap', () => {
    const a = [at(1, 'ALA', 'C', 0, 0, 0), at(2, 'ALA', 'N', 1.33, 0, 0), at(2, 'ALA', 'C', 3, 0, 0), at(4, 'ALA', 'N', 4.3, 0, 0)]
    expect(computeOtherBonds(a).peptide).toHaveLength(1)
  })
  it('finds a disulfide bond between two cysteines about 2 Å apart, and ignores far ones', () => {
    expect(computeOtherBonds([at(5, 'CYS', 'SG', 0, 0, 0), at(20, 'CYS', 'SG', 2.05, 0, 0)]).disulfide).toHaveLength(1)
    expect(computeOtherBonds([at(5, 'CYS', 'SG', 0, 0, 0), at(20, 'CYS', 'SG', 5, 0, 0)]).disulfide).toHaveLength(0)
  })
  it('finds a salt bridge for Asp–Lys within 4 Å, not for same-sign or distant pairs, and ignores low-confidence atoms', () => {
    const base = [at(3, 'ASP', 'OD1', 0, 0, 0), at(9, 'LYS', 'NZ', 3, 0, 0)]
    expect(computeOtherBonds(base).salt).toHaveLength(1)
    expect(computeOtherBonds([at(3, 'ASP', 'OD1', 0, 0, 0), at(9, 'GLU', 'OE1', 3, 0, 0)]).salt).toHaveLength(0)
    expect(computeOtherBonds([at(3, 'ASP', 'OD1', 0, 0, 0), at(9, 'LYS', 'NZ', 6, 0, 0)]).salt).toHaveLength(0)
    expect(computeOtherBonds([at(3, 'ASP', 'OD1', 0, 0, 0, 40), at(9, 'LYS', 'NZ', 3, 0, 0)]).salt).toHaveLength(0)
  })
})
