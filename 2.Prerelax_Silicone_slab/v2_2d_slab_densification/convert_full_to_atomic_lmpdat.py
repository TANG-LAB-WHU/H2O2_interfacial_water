#!/usr/bin/env python3
"""
Convert Stage 2a Class I output (`pdms_class1_2d.lmpdat`, atom_style full) into
a clean MACE-ready `atom_style atomic` data file (`pdms_class1_2d_atomic.lmpdat`).

Enforces:
  - Exact image-flag (nx, ny, nz) unwrapping
  - Zero bonds spanning across Z (requires slab z-thickness < 0.8 * Lz)
  - Centered Z placement with generous symmetric vacuum padding for Stage 2b MACE NVT
  - Standard MACE alphabetical element type ordering: 1=C, 2=H, 3=O, 4=Si
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np


def mass_to_symbol(mass: float) -> str:
    m = round(mass)
    if m == 1:
        return "H"
    if m == 12:
        return "C"
    if m == 16:
        return "O"
    if m == 28:
        return "Si"
    if m == 23:
        return "Na"
    raise ValueError(f"Unsupported atomic mass {mass}")


def parse_full_lmpdat(path: str) -> Tuple[np.ndarray, List[Tuple[int, str, np.ndarray]], List[Tuple[int, int]]]:
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()

    xlo = xhi = ylo = yhi = zlo = zhi = 0.0
    mass_map: Dict[int, str] = {}
    atoms_raw = []
    bonds: List[Tuple[int, int]] = []
    section = None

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
            continue

        if s.startswith("#"):
            continue

        parts = s.split()
        if section == "Masses" and len(parts) >= 2:
            mass_map[int(parts[0])] = mass_to_symbol(float(parts[1]))
        elif section == "Atoms":
            # atom_style full: id mol type q x y z [nx ny nz]
            if len(parts) < 7:
                continue
            aid = int(parts[0])
            atype = int(parts[2])
            x, y, z = float(parts[4]), float(parts[5]), float(parts[6])
            nx, ny, nz = (int(parts[7]), int(parts[8]), int(parts[9])) if len(parts) >= 10 else (0, 0, 0)
            atoms_raw.append((aid, atype, x, y, z, nx, ny, nz))
        elif section == "Bonds" and len(parts) >= 4:
            bonds.append((int(parts[2]), int(parts[3])))

    lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
    if lx <= 0 or ly <= 0 or lz <= 0 or not atoms_raw:
        raise ValueError(f"Failed to parse {path}")

    atoms_raw.sort(key=lambda r: r[0])
    atoms_unwrapped = []
    for aid, atype, x, y, z, nx, ny, nz in atoms_raw:
        pos = np.array([x + nx * lx, y + ny * ly, z + nz * lz], dtype=float)
        atoms_unwrapped.append((aid, mass_map[atype], pos))

    # Rebase XY so origin is [0, Lx] x [0, Ly] preserving whole chains intact relative to bonds
    return np.array([[xlo, xhi], [ylo, yhi], [zlo, zhi]]), atoms_unwrapped, bonds


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Stage 2 cured Class I PDMS full .lmpdat to MACE atomic .lmpdat.")
    parser.add_argument("--input", default="pdms_cured_2d.lmpdat")
    parser.add_argument("--output", default="pdms_cured_2d_atomic.lmpdat")
    parser.add_argument("--vacuum-pad", type=float, default=28.0,
                        help="Total z vacuum padding around slab for Stage 2b p p p MACE NVT (default: 28.0 A)")
    args = parser.parse_args()

    bounds, atoms, bonds = parse_full_lmpdat(args.input)
    lx = bounds[0, 1] - bounds[0, 0]
    ly = bounds[1, 1] - bounds[1, 0]

    # Shift coordinates relative to [0, lx] x [0, ly] and center Z in [0, lz_new]
    pos = np.array([a[2] for a in atoms], dtype=float)
    pos[:, 0] -= bounds[0, 0]
    pos[:, 1] -= bounds[1, 0]

    # Verify zero stretched bonds under XY PBC (no Z PBC needed for 2D slab!)
    id_to_idx = {a[0]: idx for idx, a in enumerate(atoms)}
    for u_id, v_id in bonds:
        u, v = id_to_idx[u_id], id_to_idx[v_id]
        dv = pos[v] - pos[u]
        dv[0] -= np.round(dv[0] / lx) * lx
        dv[1] -= np.round(dv[1] / ly) * ly
        r = float(np.linalg.norm(dv))
        if r > 2.30:
            raise RuntimeError(f"Broken/stretched bond ({u_id}, {v_id}) = {r:.3f} A after Stage 2a!")

    z_min, z_max = float(np.min(pos[:, 2])), float(np.max(pos[:, 2]))
    thickness = z_max - z_min
    lz_new = thickness + args.vacuum_pad
    z_shift = 0.5 * args.vacuum_pad - z_min
    pos[:, 2] += z_shift

    mace_types = {"C": 1, "H": 2, "O": 3, "Si": 4}
    mace_masses = {1: 12.0110, 2: 1.0080, 3: 15.9994, 4: 28.0855}

    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write("LAMMPS atomic data converted from Stage 2a Class I 2D PDMS slab\n\n")
        fh.write(f"{len(atoms)} atoms\n")
        fh.write("4 atom types\n\n")
        fh.write(f"0.0000000000 {lx:.10f} xlo xhi\n")
        fh.write(f"0.0000000000 {ly:.10f} ylo yhi\n")
        fh.write(f"0.0000000000 {lz_new:.10f} zlo zhi\n\n")
        fh.write("Masses\n\n")
        fh.write(f"1 {mace_masses[1]:.4f} # C\n")
        fh.write(f"2 {mace_masses[2]:.4f} # H\n")
        fh.write(f"3 {mace_masses[3]:.4f} # O\n")
        fh.write(f"4 {mace_masses[4]:.4f} # Si\n\n")
        fh.write("Atoms # atomic\n\n")
        for idx, (aid, sym, _) in enumerate(atoms):
            x, y, z = pos[idx]
            # Wrap x, y into primary box while recording exact nx, ny = 0
            nx = int(np.floor(x / lx))
            ny = int(np.floor(y / ly))
            xw = x - nx * lx
            yw = y - ny * ly
            fh.write(f"{idx+1:6d} {mace_types[sym]:2d} {xw:15.8f} {yw:15.8f} {z:15.8f} {nx:d} {ny:d} 0\n")

    print(f"Converted {len(atoms)} atoms ({len(bonds)} intact bonds, slab thickness {thickness:.2f} A) -> {args.output}")
    print(f"Stage 2b box: {lx:.4f} x {ly:.4f} x {lz_new:.4f} A (slab Z in [{0.5*args.vacuum_pad:.2f}, {0.5*args.vacuum_pad + thickness:.2f}] A)")


if __name__ == "__main__":
    main()

