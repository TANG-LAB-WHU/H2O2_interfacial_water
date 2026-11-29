#!/usr/bin/env python3
"""
Zero-Tolerance Physical, Valence & Topology Gate for PDMS, Water, and
Assembled PDMS-Water Interfaces (v2).

NEVER guesses hidden cell widths or applies fake local Z-wrapping.
All distances are evaluated using the actual simulation cell PBC.

Exit status:
  0  -> ALL physical checks passed
  1  -> One or more chemical, valence, steric, or stoichiometry violations found
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase import Atoms
from ase.io import read as ase_read


def _mass_to_symbol(mass: float) -> str:
    m = round(mass)
    mapping = {1: "H", 12: "C", 16: "O", 23: "Na", 28: "Si"}
    if m in mapping:
        return mapping[m]
    raise ValueError(f"Unsupported atomic mass {mass}")


def _read_xyz_allow_custom_species(path: str) -> Atoms:
    """Read standard or extxyz, normalizing CP2K custom kind labels (Op->O, Hp->H)."""
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()
    if len(lines) < 3:
        raise ValueError(f"Malformed XYZ file: {path}")
    n_atoms = int(lines[0].strip())
    comment = lines[1].strip()
    cell = None
    m_lat = re.search(r'Lattice="([^"]+)"', comment)
    if m_lat:
        nums = [float(x) for x in m_lat.group(1).split()]
        if len(nums) == 9:
            cell = np.array(nums).reshape(3, 3)

    syms: List[str] = []
    pos: List[List[float]] = []
    for line in lines[2: 2 + n_atoms]:
        parts = line.split()
        raw_s = parts[0]
        s = "O" if raw_s == "Op" else ("H" if raw_s == "Hp" else raw_s)
        syms.append(s)
        pos.append([float(parts[1]), float(parts[2]), float(parts[3])])

    atoms = Atoms(symbols=syms, positions=pos)
    if cell is not None:
        atoms.set_cell(cell)
        atoms.set_pbc([True, True, True])
    return atoms


def load_structure(path: str) -> Atoms:
    """Load .xyz/.extxyz or .lmpdat (atomic or full, unwrapping image flags)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Structure file not found: {path}")

    if not path.endswith(".lmpdat") and not path.endswith(".data"):
        try:
            return ase_read(path)
        except KeyError:
            return _read_xyz_allow_custom_species(path)

    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()

    xlo = xhi = ylo = yhi = zlo = zhi = 0.0
    mass_map: Dict[int, str] = {}
    rows = []
    section = None
    atom_style_hint = "atomic"

    for line in lines:
        s = line.strip()
        if not s:
            continue
        if "xlo xhi" in line:
            p = s.split()
            xlo, xhi = float(p[0]), float(p[1])
            continue
        if "ylo yhi" in line:
            p = s.split()
            ylo, yhi = float(p[0]), float(p[1])
            continue
        if "zlo zhi" in line:
            p = s.split()
            zlo, zhi = float(p[0]), float(p[1])
            continue

        head = s.split("#")[0].strip()
        if head in {"Masses", "Pair Coeffs", "Bond Coeffs", "Angle Coeffs", "Dihedral Coeffs",
                    "Improper Coeffs", "Atoms", "Velocities", "Bonds", "Angles", "Dihedrals", "Impropers"}:
            section = head
            if head == "Atoms" and "full" in s.lower():
                atom_style_hint = "full"
            continue
        if s.startswith("#"):
            continue

        parts = s.split()
        if section == "Masses" and len(parts) >= 2:
            mass_map[int(parts[0])] = _mass_to_symbol(float(parts[1]))
        elif section == "Atoms":
            aid = int(parts[0])
            if atom_style_hint == "full" or len(parts) in (7, 10):
                # full: id mol type q x y z [nx ny nz]
                atype = int(parts[2])
                x, y, z = float(parts[4]), float(parts[5]), float(parts[6])
                nx, ny, nz = (int(parts[7]), int(parts[8]), int(parts[9])) if len(parts) >= 10 else (0, 0, 0)
            else:
                # atomic: id type x y z [nx ny nz]
                atype = int(parts[1])
                x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                nx, ny, nz = (int(parts[5]), int(parts[6]), int(parts[7])) if len(parts) >= 8 else (0, 0, 0)
            rows.append((aid, mass_map[atype], x, y, z, nx, ny, nz))

    lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
    if lx <= 0 or ly <= 0 or lz <= 0 or not rows:
        raise ValueError(f"Invalid LAMMPS data file {path}")

    rows.sort(key=lambda r: r[0])
    symbols = [r[1] for r in rows]
    positions = [[r[2] + r[5] * lx - xlo, r[3] + r[6] * ly - ylo, r[4] + r[7] * lz - zlo] for r in rows]
    return Atoms(symbols=symbols, positions=positions, cell=[lx, ly, lz], pbc=[True, True, True])


def _pbc_vectors(delta: np.ndarray, box_lengths: np.ndarray, pbc: Tuple[bool, bool, bool]) -> np.ndarray:
    out = delta.copy()
    for axis in range(3):
        if pbc[axis] and box_lengths[axis] > 1e-6:
            out[:, axis] -= np.round(out[:, axis] / box_lengths[axis]) * box_lengths[axis]
    return out


def verify_structure(
    atoms: Atoms,
    mode: str = "interface",
    pbc_z: Optional[bool] = None,
    o2_count: int = 0,
    na_count: int = 0,
    min_crosslinks: int = 0,
    allow_silanolate: bool = False,
    check_no_z_wrap_triples: bool = False,
    n_pdms_meta: Optional[int] = None,
    expected_waters_meta: Optional[int] = None,
) -> Tuple[bool, Dict]:
    """Run strict valence, steric, and stoichiometry validation under real PBC."""
    pos = atoms.get_positions()
    # Normalize mixed-basis labels (Op -> O, Hp -> H) if inspecting _cp2k_mixed.xyz
    raw_syms = atoms.get_chemical_symbols()
    syms = ["O" if s == "Op" else ("H" if s == "Hp" else s) for s in raw_syms]

    cell_lengths = atoms.get_cell().lengths()
    if pbc_z is None:
        use_pbc_z = (mode != "pdms")
    else:
        use_pbc_z = pbc_z
    pbc = (True, True, use_pbc_z)

    n = len(syms)
    if np.any(cell_lengths[:2] < 1.0) or (use_pbc_z and cell_lengths[2] < 1.0):
        return False, {"errors": [f"Missing or zero cell dimensions in structure: {cell_lengths.tolist()}"]}

    # Cutoff matrix for chemical bonding
    si_o_cut = 2.05
    si_c_cut = 2.25
    c_h_cut = 1.35
    c_c_cut = 1.85
    o_h_cut = 1.25
    o_o_cut = 1.45
    h_h_cut = 1.00

    neighbors: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    min_all_pair = 999.0
    min_all_pair_ids = (-1, -1)
    clash_pairs = []
    h2_pairs = []
    cc_pairs = []

    for i in range(n - 1):
        dv = _pbc_vectors(pos[i + 1:] - pos[i], cell_lengths, pbc)
        dists = np.linalg.norm(dv, axis=1)
        idx_local_min = int(np.argmin(dists))
        d_min_i = float(dists[idx_local_min])
        if d_min_i < min_all_pair:
            min_all_pair = d_min_i
            min_all_pair_ids = (i, i + 1 + idx_local_min)

        close_mask = np.where(dists < 2.35)[0]
        si = syms[i]
        for off in close_mask:
            j = i + 1 + int(off)
            d = float(dists[off])
            sj = syms[j]

            if d < 0.85:
                clash_pairs.append((i, j, si, sj, d))

            pair = {si, sj}
            bonded = False
            if si == "H" and sj == "H":
                if d < h_h_cut:
                    h2_pairs.append((i, j, d))
                    bonded = True
            elif pair == {"Si", "O"} and d < si_o_cut:
                bonded = True
            elif pair == {"Si", "C"} and d < si_c_cut:
                bonded = True
            elif pair == {"C", "H"} and d < c_h_cut:
                bonded = True
            elif pair == {"C"} and d < c_c_cut:
                bonded = True
                cc_pairs.append((i, j, d))
            elif pair == {"O", "H"} and d < o_h_cut:
                bonded = True
            elif pair == {"O"} and d < o_o_cut:
                bonded = True

            if bonded:
                neighbors[i].append((j, d))
                neighbors[j].append((i, d))

    errors: List[str] = []

    if clash_pairs:
        errors.append(f"Steric clashes (<0.85 A): {len(clash_pairs)} pairs, e.g. {clash_pairs[:5]}")
    if h2_pairs:
        errors.append(f"Molecular H2 / close H-H (<1.00 A): {len(h2_pairs)} pairs, e.g. {h2_pairs[:5]}")

    # Check every atom's coordination and species identity
    si_bad = []
    c_bad = []
    h_detached = []
    h_over = []
    na_indices = []
    siloxane_o = []
    silanolate_o = []
    intact_h2o = []
    o2_atoms = []
    bad_o = []

    for i, s in enumerate(syms):
        nbrs = neighbors[i]
        nbr_syms = [syms[j] for j, _ in nbrs]

        if s == "Si":
            if len(nbrs) != 4 or any(ns not in {"O", "C"} for ns in nbr_syms):
                si_bad.append((i, nbr_syms))
        elif s == "C":
            if len(nbrs) != 4 or any(ns not in {"Si", "C", "H"} for ns in nbr_syms):
                c_bad.append((i, nbr_syms))
        elif s == "H":
            if len(nbrs) == 0:
                h_detached.append(i)
            elif len(nbrs) > 1:
                h_over.append((i, nbr_syms))
        elif s == "Na":
            na_indices.append(i)
            # Check Na minimum distance to any atom
            dv = _pbc_vectors(pos - pos[i], cell_lengths, pbc)
            d_other = np.linalg.norm(dv, axis=1)
            d_other[i] = 999.0
            min_na = float(np.min(d_other))
            if min_na < 1.85:
                errors.append(f"Na+ atom {i} too close to neighbor: min_r = {min_na:.3f} A")
        elif s == "O":
            n_si = nbr_syms.count("Si")
            n_h = nbr_syms.count("H")
            n_o = nbr_syms.count("O")
            n_c = nbr_syms.count("C")
            if n_c > 0:
                bad_o.append((i, "C-O", nbr_syms))
            elif n_si == 2 and n_h == 0 and n_o == 0:
                siloxane_o.append(i)
            elif n_si == 1 and n_h == 0 and n_o == 0:
                silanolate_o.append(i)
            elif n_si == 0 and n_h == 2 and n_o == 0:
                intact_h2o.append(i)
            elif n_si == 0 and n_h == 0 and n_o == 1:
                o2_atoms.append((i, nbrs[0][0], nbrs[0][1]))
            else:
                bad_o.append((i, f"Si={n_si},H={n_h},O={n_o}", nbr_syms))

    if si_bad:
        errors.append(f"Under/over-coordinated Si (!=4): {len(si_bad)}, e.g. {si_bad[:5]}")
    if c_bad:
        errors.append(f"Under/over-coordinated C (!=4): {len(c_bad)}, e.g. {c_bad[:5]}")
    if h_detached:
        errors.append(f"Detached H atoms (0 bonds): {len(h_detached)}, ids={h_detached[:10]}")
    if h_over:
        errors.append(f"Over-coordinated H atoms (>1 bond): {len(h_over)}, e.g. {h_over[:5]}")
    if bad_o:
        errors.append(f"Broken/unexpected O species (bare O, *OH, H3O+, Si-OH, etc.): {len(bad_o)}, e.g. {bad_o[:8]}")

    if allow_silanolate:
        if len(silanolate_o) != 1:
            errors.append(f"Expected exactly 1 silanolate Si-O-, found {len(silanolate_o)}: {silanolate_o}")
    else:
        if silanolate_o:
            errors.append(f"Unexpected terminal Si-O- oxygens ({len(silanolate_o)}): {silanolate_o}")

    # Check O2 pairing and bond range [1.05, 1.40] A
    if len(o2_atoms) % 2 != 0:
        errors.append(f"Odd number of O2-bonded oxygen atoms: {len(o2_atoms)}")
    found_o2 = len(o2_atoms) // 2
    if found_o2 != o2_count:
        errors.append(f"Expected {o2_count} O2 molecules, found {found_o2}")
    for oi, oj, roo in o2_atoms:
        if not (1.05 <= roo <= 1.40):
            errors.append(f"Unphysical O2 bond length ({oi},{oj}) = {roo:.3f} A")

    if len(na_indices) != na_count:
        errors.append(f"Expected {na_count} Na+ ions, found {len(na_indices)}")
    if len(cc_pairs) < min_crosslinks:
        errors.append(f"Insufficient C-C crosslinks for elastomer gate: expected >= {min_crosslinks}, found {len(cc_pairs)}")

    if mode == "water" and (siloxane_o or si_bad or c_bad):
        errors.append("Non-water PDMS atoms found in water mode.")
    if mode in ("water", "interface") and len(intact_h2o) == 0:
        errors.append("Zero intact H2O molecules found.")
    if expected_waters_meta is not None and len(intact_h2o) != expected_waters_meta:
        errors.append(f"Water count mismatch vs metadata: expected {expected_waters_meta}, found {len(intact_h2o)}")

    # Optional check: ensure assembled (pre-MD) water triples aren't sheared across Z in raw Cartesian XYZ
    if check_no_z_wrap_triples and n_pdms_meta is not None:
        sheared = []
        end_w = n_pdms_meta + len(intact_h2o) * 3
        for idx in range(n_pdms_meta, min(end_w, n), 3):
            if idx + 2 < n and syms[idx] == "O" and syms[idx + 1] == "H" and syms[idx + 2] == "H":
                d1 = float(np.linalg.norm(pos[idx + 1] - pos[idx]))
                d2 = float(np.linalg.norm(pos[idx + 2] - pos[idx]))
                if d1 > 1.35 or d2 > 1.35:
                    sheared.append((idx, d1, d2))
        if sheared:
            errors.append(f"Sheared raw Cartesian H2O triples (broken across box!): {len(sheared)}, e.g. {sheared[:5]}")

    summary = {
        "n_atoms": n,
        "cell_A": [float(x) for x in cell_lengths],
        "pbc_z": use_pbc_z,
        "counts": {k: syms.count(k) for k in ("Si", "C", "O", "H", "Na") if syms.count(k) > 0},
        "siloxane_O": len(siloxane_o),
        "silanolate_O": len(silanolate_o),
        "cc_crosslinks": len(cc_pairs),
        "intact_H2O": len(intact_h2o),
        "O2_molecules": found_o2,
        "Na_ions": len(na_indices),
        "min_interatomic_dist_A": float(min_all_pair),
        "min_pair_indices": min_all_pair_ids,
        "errors": errors,
    }
    return len(errors) == 0, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-tolerance structural & valence gate (v2).")
    parser.add_argument("--input", required=True, help="Path to .xyz, .extxyz, or .lmpdat")
    parser.add_argument("--mode", choices=["pdms", "water", "interface"], default="interface")
    parser.add_argument("--meta", default="", help="Optional assembly_metadata.json to auto-load counts")
    parser.add_argument("--o2-count", type=int, default=0)
    parser.add_argument("--na-count", type=int, default=0)
    parser.add_argument("--min-crosslinks", type=int, default=0,
                        help="Minimum required C-C crosslink bridges (e.g. 8 for 9-chain spanning elastomer)")
    parser.add_argument("--allow-silanolate", action="store_true")
    parser.add_argument("--check-no-z-wrap", action="store_true",
                        help="Verify raw Cartesian O-H bonds inside stacked H2O triples are < 1.35 A")
    pbc_group = parser.add_mutually_exclusive_group()
    pbc_group.add_argument("--pbc-z", dest="pbc_z", action="store_const", const=True, default=None)
    pbc_group.add_argument("--no-pbc-z", dest="pbc_z", action="store_const", const=False)

    args = parser.parse_args()

    n_pdms_meta = None
    expected_waters_meta = None
    o2_count = args.o2_count
    na_count = args.na_count
    allow_sil = args.allow_silanolate

    if args.meta:
        with open(args.meta, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        n_pdms_meta = meta.get("n_pdms")
        expected_waters_meta = meta.get("n_water_molecules")
        o2_count = meta.get("o2_count", o2_count)
        na_count = meta.get("na_count", na_count)
        allow_sil = (meta.get("charge_mode") == "silanolate_na") or allow_sil

    atoms = load_structure(args.input)
    passed, summary = verify_structure(
        atoms,
        mode=args.mode,
        pbc_z=args.pbc_z,
        o2_count=o2_count,
        na_count=na_count,
        min_crosslinks=args.min_crosslinks,
        allow_silanolate=allow_sil,
        check_no_z_wrap_triples=args.check_no_z_wrap,
        n_pdms_meta=n_pdms_meta,
        expected_waters_meta=expected_waters_meta,
    )

    print("=" * 68)
    print(f"Rigorous Gate Check: {args.input} (mode={args.mode}, pbc_z={summary['pbc_z']})")
    print("=" * 68)
    print(f"  Atoms:         {summary['n_atoms']}  {summary['counts']}")
    print(f"  Box (A):       {summary['cell_A'][0]:.4f} x {summary['cell_A'][1]:.4f} x {summary['cell_A'][2]:.4f}")
    print(f"  Siloxane O:    {summary['siloxane_O']}   Silanolate O-: {summary['silanolate_O']}   C-C crosslinks: {summary['cc_crosslinks']}")
    print(f"  Intact H2O:    {summary['intact_H2O']}   O2: {summary['O2_molecules']}   Na+: {summary['Na_ions']}")
    print(f"  Min pair dist: {summary['min_interatomic_dist_A']:.4f} A (atoms {summary['min_pair_indices']})")

    if passed:
        print("  VERDICT:       PASS (0 broken bonds, 0 radicals, 0 clashes)")
        print("=" * 68)
        sys.exit(0)
    else:
        print("  VERDICT:       FAIL")
        for err in summary["errors"]:
            print(f"    [X] {err}")
        print("=" * 68)
        sys.exit(1)


if __name__ == "__main__":
    main()
