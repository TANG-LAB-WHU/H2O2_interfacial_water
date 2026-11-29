#!/usr/bin/env python3
"""
Assemble a defect-free, zero-vacuum (or custom-vacuum) 3D-periodic PDMS-Water
interface directly from LAMMPS `.lmpdat` files with mandatory image-flag
unwrapping and built-in zero-tolerance validation (v2).

Key Guarantees:
  1. Legacy `--use-pdms-xyz`, `--use-water-xyz`, and `--no-wrap-water` bypasses
     are BLOCKED (image flags are mandatory so zero bonds/waters break).
  2. Symmetric Zero-Vacuum Default (`--vacuum-gap 0.0`, `--z-gap 2.0`):
     eliminates empty slab vacuum for CP2K constant-D (`/PERIODIC_EFIELD`) runs
     and halves FFT/XC grid cost.
  3. Supports Paradigm A (`--charge-mode none` for constant-D scanning) AND
     Paradigm B (`--charge-mode silanolate_na` creating 1 surface Si-O- + 1 bulk Na+).
  4. Writes standard `.xyz`, mixed-basis `_cp2k_mixed.xyz` (`Op`, `Hp` for PDMS),
     Stage 4b MACE NP_zT `.lmpdat`, and `assembly_metadata.json` with exact Berry-phase
     branch-cut ceilings and 1-based CP2K atom index groups.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase import Atom, Atoms
from ase.io import write as ase_write

from check_output_rigorous import verify_structure

BOHR_PER_ANGSTROM = 1.8897261246257702
AU_TO_V_PER_NM = 514.220674763
E_CHARGE_MC = 1.602176634e-16  # mC per elementary charge


def _mass_to_symbol(mass: float) -> str:
    m = round(mass)
    mapping = {1: "H", 12: "C", 16: "O", 23: "Na", 28: "Si"}
    if m in mapping:
        return mapping[m]
    raise ValueError(f"Unsupported atomic mass {mass}")


def read_lmpdat_unwrapped(filepath: str) -> Tuple[Atoms, Optional[List[int]]]:
    """
    Read atomic or full LAMMPS data file, unwrap exact (nx, ny, nz) image flags,
    shift origin to (0, 0, 0), and return (Atoms, optional mol_ids).
    """
    with open(filepath, "r", encoding="utf-8") as fh:
        lines = fh.readlines()

    xlo = xhi = ylo = yhi = zlo = zhi = 0.0
    mass_map: Dict[int, str] = {}
    rows = []
    section = None
    style_hint = "atomic"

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
                style_hint = "full"
            continue
        if s.startswith("#"):
            continue

        parts = s.split()
        if section == "Masses" and len(parts) >= 2:
            mass_map[int(parts[0])] = _mass_to_symbol(float(parts[1]))
        elif section == "Atoms":
            aid = int(parts[0])
            if style_hint == "full" or len(parts) in (7, 10):
                mol = int(parts[1])
                atype = int(parts[2])
                x, y, z = float(parts[4]), float(parts[5]), float(parts[6])
                nx, ny, nz = (int(parts[7]), int(parts[8]), int(parts[9])) if len(parts) >= 10 else (0, 0, 0)
            else:
                mol = 0
                atype = int(parts[1])
                x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                nx, ny, nz = (int(parts[5]), int(parts[6]), int(parts[7])) if len(parts) >= 8 else (0, 0, 0)
            rows.append((aid, mol, mass_map[atype], x, y, z, nx, ny, nz))

    lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
    if lx <= 0 or ly <= 0 or lz <= 0 or not rows:
        raise ValueError(f"Failed to parse {filepath}")

    rows.sort(key=lambda r: r[0])
    symbols = [r[2] for r in rows]
    mol_ids = [r[1] for r in rows] if any(r[1] != 0 for r in rows) else None
    positions = [[r[3] + r[6] * lx - xlo, r[4] + r[7] * ly - ylo, r[5] + r[8] * lz - zlo] for r in rows]
    atoms = Atoms(symbols=symbols, positions=positions, cell=[lx, ly, lz], pbc=[True, True, True])
    return atoms, mol_ids


def _wrap_molecules_into_box(atoms: Atoms, box_lengths: np.ndarray, axes: Tuple[int, ...]) -> Atoms:
    """Wrap O-H-H water molecules intact into [0, L) along specified axes."""
    pos = atoms.get_positions().copy()
    syms = atoms.get_chemical_symbols()
    if len(pos) % 3 != 0:
        raise ValueError("Water box atom count is not divisible by 3.")
    for i in range(0, len(pos), 3):
        if syms[i] != "O" or syms[i + 1] != "H" or syms[i + 2] != "H":
            raise ValueError(f"Expected (O,H,H) ordering at atom {i}, got {syms[i:i+3]}")
        o = pos[i]
        # Repair any residual intra-water PBC split relative to O using box_lengths
        for h_idx in (i + 1, i + 2):
            d = pos[h_idx] - o
            for ax in range(3):
                d[ax] -= np.round(d[ax] / box_lengths[ax]) * box_lengths[ax]
            pos[h_idx] = o + d
        com = np.mean(pos[i:i + 3], axis=0)
        for ax in axes:
            shift = -math.floor(com[ax] / box_lengths[ax]) * box_lengths[ax]
            pos[i:i + 3, ax] += shift
    out = atoms.copy()
    out.set_positions(pos)
    return out


def _min_dist_pbc(point: np.ndarray, coords: np.ndarray, box_vec: np.ndarray, pbc: Tuple[bool, bool, bool]) -> float:
    dv = coords - point
    for ax in range(3):
        if pbc[ax]:
            dv[:, ax] -= np.round(dv[:, ax] / box_vec[ax]) * box_vec[ax]
    return float(np.min(np.linalg.norm(dv, axis=1)))


def _find_best_o2_pose(
    z_min: float,
    z_max: float,
    existing_coords: np.ndarray,
    box_vec: np.ndarray,
    r_oo: float = 1.21,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Grid search horizontal/slightly tilted O2 placements maximizing 3D-PBC clearance."""
    lx, ly, _ = box_vec
    nx, ny = 14, 14
    nz = max(4, int(round((z_max - z_min) / 0.35)) + 1)
    xs = np.linspace(0.5, lx - 0.5, nx, endpoint=False)
    ys = np.linspace(0.5, ly - 0.5, ny, endpoint=False)
    zs = np.linspace(z_min, z_max, nz)
    dirs = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0),
        np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0),
    ]

    best_r = -1.0
    best_p1 = best_p2 = None

    # Coarse screen by midpoint clearance first for speed
    candidates = []
    for x in xs:
        for y in ys:
            for z in zs:
                c = np.array([x, y, z])
                r_c = _min_dist_pbc(c, existing_coords, box_vec, (True, True, True))
                if r_c >= 1.65:
                    candidates.append((r_c, c))
    candidates.sort(key=lambda t: -t[0])

    for _, c in candidates[:60]:
        for u in dirs:
            p1 = c - 0.5 * r_oo * u
            p2 = c + 0.5 * r_oo * u
            r1 = _min_dist_pbc(p1, existing_coords, box_vec, (True, True, True))
            r2 = _min_dist_pbc(p2, existing_coords, box_vec, (True, True, True))
            r = min(r1, r2)
            if r > best_r:
                best_r = r
                best_p1, best_p2 = p1, p2

    if best_p1 is None:
        return -1.0, np.zeros(3), np.zeros(3)
    return best_r, best_p1, best_p2


def _create_silanolate_on_pdms(
    pdms_pos: np.ndarray,
    pdms_syms: List[str],
    lx: float,
    ly: float,
) -> Tuple[np.ndarray, List[str], int]:
    """
    Convert one top-surface -Si(CH3)n methyl group into a terminal -Si-O(-) group.
    Preserves Si 4-coordination cleanly without altering Si-O backbone.
    Returns (new_pdms_pos, new_pdms_syms, silanolate_o_index).
    """
    n = len(pdms_syms)
    box_xy = np.array([lx, ly, 1e6])

    # Build Si->C and C->H bonding under XY PBC
    si_to_c: Dict[int, List[int]] = defaultdict(list)
    c_to_h: Dict[int, List[int]] = defaultdict(list)

    for i in range(n):
        if pdms_syms[i] == "Si":
            dv = pdms_pos - pdms_pos[i]
            dv[:, 0] -= np.round(dv[:, 0] / lx) * lx
            dv[:, 1] -= np.round(dv[:, 1] / ly) * ly
            dists = np.linalg.norm(dv, axis=1)
            for j in np.where((dists < 2.25) & (dists > 0.5))[0]:
                if pdms_syms[j] == "C":
                    si_to_c[i].append(int(j))
        elif pdms_syms[i] == "C":
            dv = pdms_pos - pdms_pos[i]
            dv[:, 0] -= np.round(dv[:, 0] / lx) * lx
            dv[:, 1] -= np.round(dv[:, 1] / ly) * ly
            dists = np.linalg.norm(dv, axis=1)
            for j in np.where((dists < 1.35) & (dists > 0.5))[0]:
                if pdms_syms[j] == "H":
                    c_to_h[i].append(int(j))

    # Candidate top-surface Si atoms
    si_z = [(i, pdms_pos[i, 2]) for i in range(n) if pdms_syms[i] == "Si"]
    max_si_z = max(z for _, z in si_z)

    best_candidate = None
    best_score = -999.0
    for si_idx, z_si in si_z:
        if z_si < max_si_z - 4.5:
            continue
        for c_idx in si_to_c[si_idx]:
            if len(c_to_h[c_idx]) != 3:
                continue  # skip crosslinked methylene C
            dz = pdms_pos[c_idx, 2] - z_si
            if dz <= 0.15:
                continue
            score = pdms_pos[c_idx, 2] + 0.5 * dz
            if score > best_score:
                best_score = score
                best_candidate = (si_idx, c_idx, c_to_h[c_idx])

    # Fallback if methyl points only slightly upward
    if best_candidate is None:
        for si_idx, z_si in sorted(si_z, key=lambda x: -x[1]):
            for c_idx in si_to_c[si_idx]:
                if len(c_to_h[c_idx]) == 3:
                    best_candidate = (si_idx, c_idx, c_to_h[c_idx])
                    break
            if best_candidate is not None:
                break

    if best_candidate is None:
        raise RuntimeError("Could not find an exposed methyl group on the top PDMS surface for silanolate functionalization.")

    si_idx, c_idx, h_idxs = best_candidate
    u_vec = pdms_pos[c_idx] - pdms_pos[si_idx]
    u_vec[0] -= np.round(u_vec[0] / lx) * lx
    u_vec[1] -= np.round(u_vec[1] / ly) * ly
    u_hat = u_vec / np.linalg.norm(u_vec)
    o_sil_pos = pdms_pos[si_idx] + 1.58 * u_hat

    delete_set = {c_idx} | set(h_idxs)
    new_pos_list = []
    new_sym_list = []
    for k in range(n):
        if k in delete_set:
            continue
        new_pos_list.append(pdms_pos[k].copy())
        new_sym_list.append(pdms_syms[k])

    silanolate_o_idx = len(new_pos_list)
    new_pos_list.append(o_sil_pos)
    new_sym_list.append("O")

    return np.array(new_pos_list, dtype=float), new_sym_list, silanolate_o_idx


def write_extxyz_raw(
    filepath: str,
    symbols: List[str],
    positions: np.ndarray,
    cell_lengths: Tuple[float, float, float],
    comment: str = "",
) -> None:
    """Write extxyz allowing CP2K mixed-basis species labels (e.g. Op, Hp)."""
    lx, ly, lz = cell_lengths
    with open(filepath, "w", encoding="utf-8") as fh:
        fh.write(f"{len(symbols)}\n")
        header = f'Lattice="{lx:.8f} 0.0 0.0 0.0 {ly:.8f} 0.0 0.0 0.0 {lz:.8f}" Properties=species:S:1:pos:R:3 pbc="T T T"'
        if comment:
            header += f' info="{comment}"'
        fh.write(header + "\n")
        for sym, p in zip(symbols, positions):
            fh.write(f"{sym:4s} {p[0]:16.8f} {p[1]:16.8f} {p[2]:16.8f}\n")


def write_lammps_atomic(atoms: Atoms, filepath: str) -> None:
    """Write Stage 4b MACE NP_zT atomic LAMMPS data file (sorted elements)."""
    syms = atoms.get_chemical_symbols()
    pos = atoms.get_positions()
    lx, ly, lz = atoms.get_cell().lengths()

    present = sorted(set(syms))
    mass_table = {"C": 12.0110, "H": 1.0080, "Na": 22.9898, "O": 15.9994, "Si": 28.0855}
    type_map = {el: tid for tid, el in enumerate(present, start=1)}

    with open(filepath, "w", encoding="utf-8") as fh:
        fh.write(f"LAMMPS atomic interface for Stage 4b MACE NP_zT ({' '.join(present)})\n\n")
        fh.write(f"{len(syms)} atoms\n")
        fh.write(f"{len(present)} atom types\n\n")
        fh.write(f"0.0000000000 {lx:.10f} xlo xhi\n")
        fh.write(f"0.0000000000 {ly:.10f} ylo yhi\n")
        fh.write(f"0.0000000000 {lz:.10f} zlo zhi\n\n")
        fh.write("Masses\n\n")
        for el in present:
            fh.write(f"{type_map[el]:d} {mass_table[el]:10.4f}  # {el}\n")
        fh.write("\nAtoms # atomic\n\n")
        for idx, (s, p) in enumerate(zip(syms, pos), start=1):
            nx = int(math.floor(p[0] / lx))
            ny = int(math.floor(p[1] / ly))
            nz = int(math.floor(p[2] / lz))
            xw = p[0] - nx * lx
            yw = p[1] - ny * ly
            zw = p[2] - nz * lz
            fh.write(f"{idx:6d} {type_map[s]:2d} {xw:15.8f} {yw:15.8f} {zw:15.8f} {nx:d} {ny:d} {nz:d}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assemble defect-free PDMS-Water interfaces from unwrapped .lmpdat files (v2).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--pdms", required=True, help="Path to equilibrated PDMS .lmpdat")
    parser.add_argument("--water", required=True, help="Path to equilibrated Water .lmpdat")
    parser.add_argument("--z-gap", type=float, default=2.0,
                        help="Symmetric interfacial clearance gap in Angstrom (default: 2.0)")
    parser.add_argument("--vacuum-gap", type=float, default=0.0,
                        help="Additional Z vacuum gap in Angstrom (default: 0.0 = zero-vacuum 3D capacitor cell!)")
    parser.add_argument("--o2-mode", choices=["none", "interface", "water"], default="none",
                        help="Molecular O2 placement mode")
    parser.add_argument("--o2-count", type=int, default=1,
                        help="Number of O2 molecules when --o2-mode != none (default: 1)")
    parser.add_argument("--charge-mode", choices=["none", "silanolate_na"], default="none",
                        help="none (Paradigm A constant-D) or silanolate_na (Paradigm B explicit Si-O- + Na+)")
    parser.add_argument("--output-dir", default="assembled_v2",
                        help="Directory to write assembled outputs")
    parser.add_argument("--output", default="assembled_interface.xyz",
                        help="Output XYZ filename inside --output-dir")

    # Blocked legacy unsafe bypass flags
    parser.add_argument("--use-pdms-xyz", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--use-water-xyz", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-wrap-water", action="store_true", help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.use_pdms_xyz or args.use_water_xyz or args.no_wrap_water:
        raise SystemExit(
            "[FATAL] --use-pdms-xyz, --use-water-xyz, and --no-wrap-water are permanently DISABLED in v2.\n"
            "Those flags discarded LAMMPS image flags and broke 11 H2O molecules across Z PBC.\n"
            "Always supply unwrapped .lmpdat files from Stages 2 and 3."
        )

    print("=" * 68)
    print("  PDMS-Water Interface Assembly Builder (v2)")
    print("=" * 68)

    # 1. Read & unwrap PDMS and Water
    pdms_atoms, _ = read_lmpdat_unwrapped(args.pdms)
    water_atoms_raw, _ = read_lmpdat_unwrapped(args.water)

    pdms_cell = pdms_atoms.get_cell().lengths()
    water_cell = water_atoms_raw.get_cell().lengths()
    if abs(pdms_cell[0] - water_cell[0]) > 0.08 or abs(pdms_cell[1] - water_cell[1]) > 0.08:
        raise ValueError(
            f"XY cell mismatch between PDMS ({pdms_cell[:2]}) and Water ({water_cell[:2]}). "
            "Rebuild water box matching the densified PDMS XY."
        )

    lx, ly = float(pdms_cell[0]), float(pdms_cell[1])
    water_atoms = _wrap_molecules_into_box(water_atoms_raw, water_cell, axes=(0, 1, 2))

    # Shift PDMS slab so bottom sits cleanly at z_gap / 2
    pdms_pos = pdms_atoms.get_positions().copy()
    pdms_syms = pdms_atoms.get_chemical_symbols()
    if np.ptp(pdms_pos[:, 2]) > pdms_cell[2] * 1.15:
        raise RuntimeError(
            f"PDMS Z span ({np.ptp(pdms_pos[:,2]):.2f} A) exceeds Stage 2 cell Lz ({pdms_cell[2]:.2f} A)!"
        )
    pdms_pos[:, 2] += (0.5 * args.z_gap) - float(np.min(pdms_pos[:, 2]))

    # Optional Paradigm B: create 1 terminal Si-O- on top PDMS surface
    silanolate_o_idx: Optional[int] = None
    if args.charge_mode == "silanolate_na":
        pdms_pos, pdms_syms, silanolate_o_idx = _create_silanolate_on_pdms(pdms_pos, pdms_syms, lx, ly)
        print(f"  [Paradigm B] Created surface silanolate Si-O- at pdms index {silanolate_o_idx}, Z={pdms_pos[silanolate_o_idx,2]:.2f} A")

    # Verify PDMS alone passes strict 2D slab gate
    ok_p, sum_p = verify_structure(
        Atoms(symbols=pdms_syms, positions=pdms_pos, cell=[lx, ly, 60.0], pbc=[True, True, False]),
        mode="pdms", pbc_z=False, allow_silanolate=(args.charge_mode == "silanolate_na"),
    )
    if not ok_p:
        raise RuntimeError(f"Input PDMS failed zero-tolerance check: {sum_p['errors']}")

    pdms_z_min = float(np.min(pdms_pos[:, 2]))
    pdms_z_max = float(np.max(pdms_pos[:, 2]))

    # Shift Water box above PDMS with exact z_gap clearance
    water_pos = water_atoms.get_positions().copy()
    water_syms = water_atoms.get_chemical_symbols()
    water_pos[:, 2] += (pdms_z_max + args.z_gap) - float(np.min(water_pos[:, 2]))

    water_z_min = float(np.min(water_pos[:, 2]))
    water_z_max = float(np.max(water_pos[:, 2]))
    water_z_mid = 0.5 * (water_z_min + water_z_max)

    # Set total cell height Lz (zero-vacuum makes bottom periodic image gap == z_gap!)
    lz = water_z_max + 0.5 * args.z_gap + args.vacuum_gap
    box_vec = np.array([lx, ly, lz], dtype=float)

    n_water = len(water_pos) // 3
    removed_water_ids: set = set()
    extra_solutes: List[Tuple[str, np.ndarray]] = []

    def _current_coords() -> np.ndarray:
        keep_w = [i for i in range(n_water) if i not in removed_water_ids]
        pts = [pdms_pos]
        if keep_w:
            idx_list = [k for w in keep_w for k in (3 * w, 3 * w + 1, 3 * w + 2)]
            pts.append(water_pos[idx_list])
        for _, ep in extra_solutes:
            pts.append(ep.reshape(1, 3))
        return np.vstack(pts)

    # Optional Paradigm B: place 1 Na+ counterion at bulk water center with max clearance
    na_role = False
    if args.charge_mode == "silanolate_na":
        na_role = True
        bulk_candidates = [
            w for w in range(n_water)
            if abs(water_pos[3 * w, 2] - water_z_mid) <= max(3.5, 0.25 * (water_z_max - water_z_min))
        ]
        if not bulk_candidates:
            bulk_candidates = sorted(range(n_water), key=lambda w: abs(water_pos[3 * w, 2] - water_z_mid))[:10]

        best_na_w = bulk_candidates[0]
        best_na_pos = water_pos[3 * best_na_w].copy()
        best_na_r = -1.0
        for w_cand in bulk_candidates:
            removed_water_ids.add(w_cand)
            coords_wo = _current_coords()
            o_base = water_pos[3 * w_cand]
            for dx in (-0.4, 0.0, 0.4):
                for dy in (-0.4, 0.0, 0.4):
                    for dz in (-0.4, 0.0, 0.4):
                        trial = o_base + np.array([dx, dy, dz])
                        r_trial = _min_dist_pbc(trial, coords_wo, box_vec, (True, True, True))
                        if r_trial > best_na_r:
                            best_na_r = r_trial
                            best_na_w = w_cand
                            best_na_pos = trial.copy()
            removed_water_ids.remove(w_cand)

        removed_water_ids.add(best_na_w)
        extra_solutes.append(("Na", best_na_pos))
        print(f"  [Paradigm B] Placed counterion Na+ at bulk water Z={best_na_pos[2]:.2f} A (replaced water #{best_na_w}, min_r={best_na_r:.2f} A)")

    # Optional O2 doping
    o2_added = 0
    if args.o2_mode != "none":
        for k_o2 in range(args.o2_count):
            cur_coords = _current_coords()
            if args.o2_mode == "interface":
                best_r, p1, p2 = _find_best_o2_pose(
                    z_min=pdms_z_max + 0.3,
                    z_max=pdms_z_max + args.z_gap + 1.6,
                    existing_coords=cur_coords,
                    box_vec=box_vec,
                )
                if best_r < 2.0:
                    # Replace nearest available interfacial water to ensure clash-free placement
                    avail = [w for w in range(n_water) if w not in removed_water_ids]
                    avail.sort(key=lambda w: water_pos[3 * w, 2])
                    w_sub = avail[0]
                    c = water_pos[3 * w_sub].copy()
                    removed_water_ids.add(w_sub)
                    cur_coords = _current_coords()
                    best_dir = np.array([1.0, 0.0, 0.0])
                    best_r_sub = -1.0
                    for ang in np.linspace(0, np.pi, 8, endpoint=False):
                        u = np.array([math.cos(ang), math.sin(ang), 0.0])
                        r_test = min(
                            _min_dist_pbc(c - 0.605 * u, cur_coords, box_vec, (True, True, True)),
                            _min_dist_pbc(c + 0.605 * u, cur_coords, box_vec, (True, True, True)),
                        )
                        if r_test > best_r_sub:
                            best_r_sub = r_test
                            best_dir = u
                    p1 = c - 0.605 * best_dir
                    p2 = c + 0.605 * best_dir
                    best_r = best_r_sub
                    print(f"  [O2-interface] Substituted 1 interfacial water #{w_sub} for clash-free cavity (min_r={best_r:.2f} A)")
                else:
                    print(f"  [O2-interface] Inserted O2 #{k_o2+1} in interfacial gap at Z={0.5*(p1[2]+p2[2]):.2f} A (min_r={best_r:.2f} A)")
                extra_solutes.append(("O", p1))
                extra_solutes.append(("O", p2))
                o2_added += 1

            elif args.o2_mode == "water":
                avail = [w for w in range(n_water) if w not in removed_water_ids]
                avail.sort(key=lambda w: abs(water_pos[3 * w, 2] - water_z_mid))
                w_sub = avail[0]
                c = water_pos[3 * w_sub].copy()
                removed_water_ids.add(w_sub)
                cur_coords = _current_coords()
                best_dir = np.array([1.0, 0.0, 0.0])
                best_r_sub = -1.0
                for ang in np.linspace(0, np.pi, 8, endpoint=False):
                    u = np.array([math.cos(ang), math.sin(ang), 0.0])
                    r_test = min(
                        _min_dist_pbc(c - 0.605 * u, cur_coords, box_vec, (True, True, True)),
                        _min_dist_pbc(c + 0.605 * u, cur_coords, box_vec, (True, True, True)),
                    )
                    if r_test > best_r_sub:
                        best_r_sub = r_test
                        best_dir = u
                p1 = c - 0.605 * best_dir
                p2 = c + 0.605 * best_dir
                extra_solutes.append(("O", p1))
                extra_solutes.append(("O", p2))
                o2_added += 1
                print(f"  [O2-bulk] Substituted bulk water #{w_sub} (Z={c[2]:.2f} A) with O2 (min_r={best_r_sub:.2f} A)")

    # Assemble final atom arrays: [PDMS atoms] + [remaining H2O triples] + [extra solutes (Na, O2)]
    final_syms: List[str] = list(pdms_syms)
    mixed_syms: List[str] = []
    for k, s in enumerate(pdms_syms):
        if silanolate_o_idx is not None and k == silanolate_o_idx:
            mixed_syms.append("O")  # silanolate O- keeps full TZVP water/reactive quality
        elif s == "O":
            mixed_syms.append("Op")
        elif s == "H":
            mixed_syms.append("Hp")
        else:
            mixed_syms.append(s)

    final_pos_list: List[np.ndarray] = [p.copy() for p in pdms_pos]
    n_pdms = len(pdms_syms)

    kept_waters = 0
    for w in range(n_water):
        if w in removed_water_ids:
            continue
        kept_waters += 1
        for k in (3 * w, 3 * w + 1, 3 * w + 2):
            final_syms.append(water_syms[k])
            mixed_syms.append(water_syms[k])
            final_pos_list.append(water_pos[k].copy())

    na_indices_1based: List[int] = []
    o2_indices_1based: List[int] = []
    for sym, ep in extra_solutes:
        idx_1based = len(final_syms) + 1
        final_syms.append(sym)
        mixed_syms.append(sym)
        final_pos_list.append(ep.copy())
        if sym == "Na":
            na_indices_1based.append(idx_1based)
        elif sym == "O":
            o2_indices_1based.append(idx_1based)

    final_pos = np.array(final_pos_list, dtype=float)
    combined = Atoms(symbols=final_syms, positions=final_pos, cell=[lx, ly, lz], pbc=[True, True, True])

    # Identify middle third of PDMS Si atoms (1-based) for CP2K FIXED_ATOMS
    si_atoms = [(k + 1, final_pos[k, 2]) for k in range(n_pdms) if final_syms[k] == "Si"]
    si_atoms.sort(key=lambda x: x[1])
    mid_lo = len(si_atoms) // 3
    mid_hi = (2 * len(si_atoms)) // 3
    fixed_si_1based = sorted(idx for idx, _ in si_atoms[mid_lo:mid_hi])

    # Write outputs
    os.makedirs(args.output_dir, exist_ok=True)
    xyz_path = os.path.join(args.output_dir, args.output)
    stem, ext = os.path.splitext(xyz_path)
    mixed_xyz_path = f"{stem}_cp2k_mixed{ext or '.xyz'}"
    lmp_path = f"{stem}.lmpdat"
    meta_path = os.path.join(args.output_dir, "assembly_metadata.json")

    area_A2 = lx * ly
    area_bohr2 = area_A2 * (BOHR_PER_ANGSTROM ** 2)
    d_max_branch_au = (2.0 * math.pi) / area_bohr2
    d_max_branch_Vnm = d_max_branch_au * AU_TO_V_PER_NM
    sigma_mc_m2 = (-E_CHARGE_MC / (area_A2 * 1e-20)) if na_role else 0.0

    metadata = {
        "lx_A": lx,
        "ly_A": ly,
        "lz_A": lz,
        "area_A2": area_A2,
        "area_bohr2": area_bohr2,
        "D_max_branch_au": d_max_branch_au,
        "D_max_branch_Vnm": d_max_branch_Vnm,
        "D_safe_max_Vnm": 0.70 * d_max_branch_Vnm,
        "vacuum_gap_A": args.vacuum_gap,
        "z_gap_A": args.z_gap,
        "n_atoms": len(final_syms),
        "n_pdms": n_pdms,
        "n_water_molecules": kept_waters,
        "water_replaced_count": len(removed_water_ids),
        "o2_mode": args.o2_mode,
        "o2_count": o2_added,
        "na_count": 1 if na_role else 0,
        "charge_mode": args.charge_mode,
        "surface_charge_mC_m2": sigma_mc_m2,
        "pdms_indices_1based": [1, n_pdms],
        "water_and_solute_indices_1based": [n_pdms + 1, len(final_syms)],
        "fixed_pdms_si_indices_1based": fixed_si_1based,
        "silanolate_o_index_1based": (silanolate_o_idx + 1) if silanolate_o_idx is not None else None,
        "na_indices_1based": na_indices_1based,
        "o2_indices_1based": o2_indices_1based,
        "files": {
            "xyz": os.path.basename(xyz_path),
            "cp2k_mixed_xyz": os.path.basename(mixed_xyz_path),
            "lmpdat": os.path.basename(lmp_path),
        },
    }

    ase_write(xyz_path, combined, format="extxyz")
    write_extxyz_raw(mixed_xyz_path, mixed_syms, final_pos, (lx, ly, lz), comment="CP2K mixed-basis Op/Hp")
    write_lammps_atomic(combined, lmp_path)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    # Zero-tolerance physical validation before declaring success
    ok, summary = verify_structure(
        combined,
        mode="interface",
        pbc_z=True,
        o2_count=o2_added,
        na_count=1 if na_role else 0,
        allow_silanolate=na_role,
        check_no_z_wrap_triples=True,
        n_pdms_meta=n_pdms,
        expected_waters_meta=kept_waters,
    )
    if not ok:
        raise RuntimeError(f"Zero-tolerance post-assembly check FAILED: {summary['errors']}")

    print(f"  Cell (A):       {lx:.4f} x {ly:.4f} x {lz:.4f} (vacuum_gap={args.vacuum_gap:.2f} A)")
    print(f"  Berry ceiling:  D_max_branch = {d_max_branch_au:.6f} a.u. ({d_max_branch_Vnm:.2f} V/nm)")
    print(f"  Safe D window:  0.00 - {0.70 * d_max_branch_Vnm:.2f} V/nm (<= {0.70 * d_max_branch_au:.6f} a.u.)")
    print(f"  Composition:    PDMS={n_pdms} atoms, H2O={kept_waters} mols, O2={o2_added}, Na+={1 if na_role else 0}, Total={len(final_syms)}")
    print(f"  Min pair dist:  {summary['min_interatomic_dist_A']:.4f} A (GATE: PASS)")
    print(f"  Outputs in:     {args.output_dir}")
    print("=" * 68)


if __name__ == "__main__":
    main()
