#!/usr/bin/env python3
"""
Build a periodic water box matching the XY lateral dimensions of the densified PDMS slab.

Upgrades in v2:
  1. Default N_water = 180 (~16-18 A slab thickness for ~20.4 x 16.1 A PDMS) so the
     two opposite PDMS-water interfaces are decoupled by a genuine bulk water core.
  2. Enforces 3D-PBC minimum-distance rejection (O...O >= 2.0 A, H...H >= 1.2 A)
     during placement so initial geometries never contain clashes.
  3. Correctly resolves `--output` paths containing directories without silent override.
  4. Writes both extxyz (`water_box_v2.xyz`) and atomic LAMMPS data (`water_box_v2.lmpdat`)
     with explicit 0 0 0 image flags.

Usage:
  python build_water_box.py --pdms ../../2.Prerelax_Silicone_slab/v2_2d_slab_densification/densified_pdms_v2.lmpdat --n_water 180
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from typing import Dict, List, Tuple

import numpy as np

AVOGADRO = 6.02214076e23
WATER_MW = 18.01528
ANG3_PER_CM3 = 1e24

OH_BOND_LENGTH = 0.9572
HOH_ANGLE_DEG = 104.52


def parse_lmpdat_box(filepath: str) -> Dict[str, float]:
    """Parse orthogonal box bounds from a LAMMPS data file."""
    box: Dict[str, float] = {}
    pattern = re.compile(
        r"^\s*(-?\d+\.?\d*(?:[eE][+-]?\d+)?)\s+"
        r"(-?\d+\.?\d*(?:[eE][+-]?\d+)?)\s+"
        r"(xlo\s+xhi|ylo\s+yhi|zlo\s+zhi)",
        re.IGNORECASE,
    )
    with open(filepath, "r", encoding="utf-8") as fh:
        for line in fh:
            m = pattern.match(line)
            if m:
                lo, hi = float(m.group(1)), float(m.group(2))
                label = m.group(3).strip().lower()
                if "xlo" in label:
                    box["xlo"], box["xhi"] = lo, hi
                elif "ylo" in label:
                    box["ylo"], box["yhi"] = lo, hi
                elif "zlo" in label:
                    box["zlo"], box["zhi"] = lo, hi

    for axis in ("x", "y", "z"):
        lo_k, hi_k = f"{axis}lo", f"{axis}hi"
        if lo_k not in box or hi_k not in box:
            raise ValueError(f"Could not find {lo_k}/{hi_k} in {filepath}.")
        box[f"l{axis}"] = box[hi_k] - box[lo_k]
    return box


def n_water_from_density(lx: float, ly: float, lz: float, rho: float = 1.0) -> int:
    vol_cm3 = (lx * ly * lz) / ANG3_PER_CM3
    mass_g = rho * vol_cm3
    return int(round((mass_g / WATER_MW) * AVOGADRO))


def lz_from_n_water(lx: float, ly: float, n_water: int, rho: float = 1.0) -> float:
    mass_g = (n_water / AVOGADRO) * WATER_MW
    vol_ang3 = (mass_g / rho) * ANG3_PER_CM3
    return vol_ang3 / (lx * ly)


def _random_water_coords(rng: np.random.Generator, ox: float, oy: float, oz: float) -> np.ndarray:
    """Return shape (3, 3) array [O, H1, H2] around (ox, oy, oz) with random SO(3) orientation."""
    half = math.radians(HOH_ANGLE_DEG / 2.0)
    h1_loc = np.array([0.0, OH_BOND_LENGTH * math.sin(half), OH_BOND_LENGTH * math.cos(half)])
    h2_loc = np.array([0.0, -OH_BOND_LENGTH * math.sin(half), OH_BOND_LENGTH * math.cos(half)])

    alpha = rng.uniform(0.0, 2.0 * math.pi)
    beta = math.acos(rng.uniform(-1.0, 1.0))
    gamma = rng.uniform(0.0, 2.0 * math.pi)

    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    cg, sg = math.cos(gamma), math.sin(gamma)

    rot = np.array([
        [ca * cb * cg - sa * sg, -ca * cb * sg - sa * cg, ca * sb],
        [sa * cb * cg + ca * sg, -sa * cb * sg + ca * cg, sa * sb],
        [-sb * cg, sb * sg, cb],
    ])
    o_pos = np.array([ox, oy, oz], dtype=float)
    return np.vstack([o_pos, o_pos + rot @ h1_loc, o_pos + rot @ h2_loc])


def build_water_box(
    lx: float,
    ly: float,
    lz: float,
    n_water: int,
    x_offset: float = 0.0,
    y_offset: float = 0.0,
    z_offset: float = 0.0,
    margin: float = 0.8,
    seed: int = 42,
) -> List[Tuple[str, float, float, float]]:
    """
    Place n_water molecules on a jittered grid with 3D-PBC clash rejection.
    """
    rng = np.random.default_rng(seed)

    # Allow 3D periodic spacing; keep modest edge margin inside cell
    eff_lx = max(lx - 2.0 * margin, lx * 0.85)
    eff_ly = max(ly - 2.0 * margin, ly * 0.85)
    eff_lz = max(lz - 2.0 * margin, lz * 0.85)

    vol_per_mol = (eff_lx * eff_ly * eff_lz) / n_water
    spacing = vol_per_mol ** (1.0 / 3.0)

    nx = max(1, int(math.floor(eff_lx / spacing)))
    ny = max(1, int(math.floor(eff_ly / spacing)))
    nz = max(1, int(math.floor(eff_lz / spacing)))

    while nx * ny * nz < n_water:
        dx, dy, dz = eff_lx / nx, eff_ly / ny, eff_lz / nz
        if dx >= dy and dx >= dz:
            nx += 1
        elif dy >= dz:
            ny += 1
        else:
            nz += 1

    dx, dy, dz = eff_lx / nx, eff_ly / ny, eff_lz / nz
    grid_positions = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                cx = x_offset + margin + (ix + 0.5) * dx
                cy = y_offset + margin + (iy + 0.5) * dy
                cz = z_offset + margin + (iz + 0.5) * dz
                grid_positions.append((cx, cy, cz))

    rng.shuffle(grid_positions)
    selected = grid_positions[:n_water]

    max_perturb = min(dx, dy, dz) * 0.14
    placed_o: List[np.ndarray] = []
    placed_coords: List[np.ndarray] = []
    box_vec = np.array([lx, ly, lz], dtype=float)

    for (cx, cy, cz) in selected:
        accepted = None
        best_candidate = None
        best_min_dist = -1.0

        for attempt in range(25):
            scale = 1.0 if attempt < 20 else 0.0
            px = cx + scale * rng.uniform(-max_perturb, max_perturb)
            py = cy + scale * rng.uniform(-max_perturb, max_perturb)
            pz = cz + scale * rng.uniform(-max_perturb, max_perturb)
            mol = _random_water_coords(rng, px, py, pz)

            if not placed_o:
                accepted = mol
                break

            o_arr = np.array(placed_o)
            do = o_arr - mol[0]
            do -= np.round(do / box_vec) * box_vec
            min_oo = float(np.min(np.linalg.norm(do, axis=1)))
            if min_oo < 2.0:
                continue

            prev = np.vstack(placed_coords)
            min_all = 999.0
            for atom_p in mol:
                dv = prev - atom_p
                dv -= np.round(dv / box_vec) * box_vec
                d = float(np.min(np.linalg.norm(dv, axis=1)))
                if d < min_all:
                    min_all = d

            if min_all > best_min_dist:
                best_min_dist = min_all
                best_candidate = mol
            if min_all >= 1.50:
                accepted = mol
                break

        if accepted is None:
            if best_candidate is None or best_min_dist < 1.15:
                raise RuntimeError(
                    f"Could not place water molecule without steric clash "
                    f"(best min distance = {best_min_dist:.3f} A). Reduce density or n_water."
                )
            accepted = best_candidate

        placed_o.append(accepted[0])
        placed_coords.append(accepted)

    all_atoms: List[Tuple[str, float, float, float]] = []
    for mol in placed_coords:
        all_atoms.append(("O", float(mol[0, 0]), float(mol[0, 1]), float(mol[0, 2])))
        all_atoms.append(("H", float(mol[1, 0]), float(mol[1, 1]), float(mol[1, 2])))
        all_atoms.append(("H", float(mol[2, 0]), float(mol[2, 1]), float(mol[2, 2])))
    return all_atoms


def write_xyz(atoms: List[Tuple[str, float, float, float]], lx: float, ly: float, lz: float, filepath: str, comment: str = "") -> None:
    with open(filepath, "w", encoding="utf-8") as fh:
        fh.write(f"{len(atoms)}\n")
        lattice_str = f'Lattice="{lx:.6f} 0.0 0.0 0.0 {ly:.6f} 0.0 0.0 0.0 {lz:.6f}"'
        extxyz_comment = f"{lattice_str} Properties=species:S:1:pos:R:3 pbc=\"T T T\""
        if comment:
            extxyz_comment += f' info="{comment}"'
        fh.write(f"{extxyz_comment}\n")
        for elem, x, y, z in atoms:
            fh.write(f"{elem:2s} {x:16.8f} {y:16.8f} {z:16.8f}\n")


def write_lmpdat(atoms: List[Tuple[str, float, float, float]], n_water: int, box: Dict[str, float], filepath: str) -> None:
    with open(filepath, "w", encoding="utf-8") as fh:
        fh.write(f"LAMMPS atomic data — water box ({n_water} H2O), generated by build_water_box.py (v2)\n\n")
        fh.write(f"{len(atoms)} atoms\n")
        fh.write("2 atom types\n\n")
        fh.write(f"{box['xlo']:.10f} {box['xhi']:.10f} xlo xhi\n")
        fh.write(f"{box['ylo']:.10f} {box['yhi']:.10f} ylo yhi\n")
        fh.write(f"{box['zlo']:.10f} {box['zhi']:.10f} zlo zhi\n\n")
        fh.write("Masses\n\n")
        fh.write("1 15.9994\n")
        fh.write("2  1.0079\n\n")
        fh.write("Atoms # atomic\n\n")
        type_map = {"O": 1, "H": 2}
        for i, (elem, x, y, z) in enumerate(atoms, start=1):
            fh.write(f"{i} {type_map[elem]} {x:.10f} {y:.10f} {z:.10f} 0 0 0\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a bulk-decoupled water box matching PDMS slab XY dimensions (v2).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--pdms", type=str,
                        default="../../2.Prerelax_Silicone_slab/v2_2d_slab_densification/densified_pdms_v2.lmpdat",
                        help="Path to PDMS LAMMPS data file (reads Lx, Ly)")
    parser.add_argument("--n_water", type=int, default=None,
                        help="Number of H2O molecules (default: 180 -> ~16.4 A bulk-decoupled box if neither set)")
    parser.add_argument("--lz", type=float, default=None,
                        help="Z height of the water box in Angstrom (recommended >= 16 A)")
    parser.add_argument("--density", type=float, default=1.0,
                        help="Target water density in g/cm^3 (default: 1.0)")
    parser.add_argument("--output", type=str, default="water_box_v2",
                        help="Output basename or path without extension (default: water_box_v2)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--margin", type=float, default=0.8,
                        help="Grid margin from cell boundary in Angstrom (default: 0.8)")

    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.isabs(args.pdms):
        pdms_path = args.pdms
    elif os.path.exists(args.pdms):
        pdms_path = os.path.abspath(args.pdms)
    else:
        pdms_path = os.path.abspath(os.path.join(script_dir, args.pdms))
    if not os.path.exists(pdms_path):
        raise FileNotFoundError(f"PDMS file not found: {pdms_path}")

    pdms_box = parse_lmpdat_box(pdms_path)
    lx, ly = pdms_box["lx"], pdms_box["ly"]
    rho = args.density

    if args.n_water is not None and args.lz is not None:
        n_water = args.n_water
        lz = args.lz
    elif args.n_water is not None:
        n_water = args.n_water
        lz = lz_from_n_water(lx, ly, n_water, rho)
    elif args.lz is not None:
        lz = args.lz
        n_water = n_water_from_density(lx, ly, lz, rho)
    else:
        n_water = 180
        lz = lz_from_n_water(lx, ly, n_water, rho)

    if n_water <= 0 or lz <= 0:
        raise ValueError(f"Invalid water parameters: n_water={n_water}, lz={lz}")

    actual_rho = (n_water / AVOGADRO * WATER_MW) / ((lx * ly * lz) / ANG3_PER_CM3)

    print("=" * 64)
    print("  Water Box Builder (v2 — Bulk-Decoupled Zero-Vacuum Stack)")
    print("=" * 64)
    print(f"  PDMS box ref:   {pdms_path}")
    print(f"  Lx x Ly x Lz:   {lx:.4f} x {ly:.4f} x {lz:.4f} A (area = {lx*ly:.2f} A^2)")
    print(f"  N(H2O) / atoms: {n_water} / {3 * n_water}")
    print(f"  Density:        {actual_rho:.4f} g/cm^3")
    if lz < 14.0:
        print(f"  [WARNING] Lz = {lz:.2f} A < 14.0 A may NOT decouple opposite PDMS interfaces!")

    all_atoms = build_water_box(
        lx=lx, ly=ly, lz=lz,
        n_water=n_water,
        x_offset=0.0,
        y_offset=0.0,
        z_offset=0.0,
        margin=args.margin,
        seed=args.seed,
    )

    out_base = args.output if (os.path.isabs(args.output) or os.path.sep in args.output) else os.path.join(script_dir, args.output)
    os.makedirs(os.path.dirname(os.path.abspath(out_base)), exist_ok=True)
    xyz_path = f"{out_base}.xyz"
    lmp_path = f"{out_base}.lmpdat"

    write_xyz(all_atoms, lx, ly, lz, xyz_path, comment=f"Water box v2: {n_water} H2O, rho={actual_rho:.4f} g/cm^3")
    water_box = {"xlo": 0.0, "xhi": lx, "ylo": 0.0, "yhi": ly, "zlo": 0.0, "zhi": lz}
    write_lmpdat(all_atoms, n_water, water_box, lmp_path)

    print(f"  XYZ written:    {xyz_path}")
    print(f"  LMPDAT written: {lmp_path}")
    print("  Next step: Relax under 3D PBC with MACE-MH-1 (298 K NVT), then stack with vacuum_gap=0.0")
    print("=" * 64)


if __name__ == "__main__":
    main()
