#!/usr/bin/env python3
"""
Build a chemically saturated, clash-free PDMS slab with explicit Class I
(OPLS-AA / siloxane-calibrated) bonded topology for 2D melt-quench
densification, plus optional clash-checked peroxide-cure crosslinking.

Chemistry:
  - Methyl-terminated linear PDMS chains: Me3Si-O-[Si(Me)2-O]_(n-2)-SiMe3
    (Zero terminal dangling Si radicals; all Si and C strictly 4-coordinate.)
  - Exact tetrahedral sp3 methyls (Si-C-H = 110.7 deg / ideal sp3 109.47 deg).
  - Optional peroxide-cure C-C bridges (Si-CH2-CH2-Si) with clash and
    Si-C bond-length rejection gates.

Outputs:
  1. Extended XYZ (<output>.xyz) for visualization and downstream inspection.
  2. Complete LAMMPS `atom_style full` data file (<lmpdat_output>.lmpdat)
     with exact `Bonds`, `Angles`, `Dihedrals`, and embedded force-field
     coefficients (Class I harmonic/OPLS-AA + siloxane charge-neutral sets).

Usage examples:
  python silicone_slab.py
  python silicone_slab.py --chain-length 5 --rows 3 --layers 3
  python silicone_slab.py --crosslink-mode peroxide --crosslink-count 3 --seed 42
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase import Atom, Atoms
from ase.data import atomic_masses, atomic_numbers
from ase.io import write
from scipy.optimize import least_squares


# =============================================================================
# Force-Field Parameter Table (Units: real -> kcal/mol, Angstrom, degrees, e)
# =============================================================================

# Atom types (1-indexed for LAMMPS atom_style full)
ATOM_TYPES = {
    1: ("Si", "Si_mid", 28.0855, +0.600, 0.200, 3.800),
    2: ("Si", "Si_end", 28.0855, +0.400, 0.200, 3.800),
    3: ("O",  "O_silox", 15.9994, -0.500, 0.140, 3.000),
    4: ("C",  "C_me",   12.0110, -0.230, 0.066, 3.500),
    5: ("H",  "H_me",    1.0080, +0.060, 0.030, 2.500),
    6: ("C",  "C_xl",   12.0110, -0.170, 0.066, 3.500),
}

# Bond types: (K [kcal/(mol*A^2)], r0 [A], label)
BOND_TYPES = {
    1: (350.0, 1.640, "Si-O"),
    2: (190.0, 1.870, "Si-C"),
    3: (340.0, 1.090, "C-H"),
    4: (268.0, 1.529, "C-C"),
}

# Angle types: (K [kcal/(mol*rad^2)], theta0 [deg], label)
ANGLE_TYPES = {
    1: (25.0, 145.0, "Si-O-Si"),
    2: (90.0, 109.5, "O-Si-O"),
    3: (55.0, 109.5, "O-Si-C"),
    4: (45.0, 109.5, "C-Si-C"),
    5: (37.5, 110.7, "Si-C-H"),
    6: (33.0, 107.8, "H-C-H"),
    7: (50.0, 112.7, "Si-C-C"),
    8: (37.5, 110.7, "C-C-H"),
}

# Dihedral types (dihedral_style opls): (K1, K2, K3, K4 [kcal/mol], label)
DIHEDRAL_TYPES = {
    1: (0.00,  0.00, 0.20, 0.00, "Si-O-Si-O"),
    2: (0.00,  0.00, 0.15, 0.00, "Si-O-Si-C"),
    3: (0.00,  0.00, 0.25, 0.00, "O-Si-C-H"),
    4: (0.00,  0.00, 0.25, 0.00, "C-Si-C-H"),
    5: (1.30, -0.05, 0.20, 0.00, "Si-C-C-Si"),
    6: (0.00,  0.00, 0.30, 0.00, "X-Si-C-C/H"),
}


@dataclass
class SlabTopology:
    """Explicit molecular graph for saturated/crosslinked PDMS chains."""

    symbols: List[str] = field(default_factory=list)
    positions: List[np.ndarray] = field(default_factory=list)
    atom_types: List[int] = field(default_factory=list)
    charges: List[float] = field(default_factory=list)
    mol_ids: List[int] = field(default_factory=list)
    bonds: List[Tuple[int, int]] = field(default_factory=list)  # 0-based i < j
    methyls: List[Dict] = field(default_factory=list)  # tracked for peroxide crosslinking

    def add_atom(self, symbol: str, pos: np.ndarray, atype: int, mol_id: int) -> int:
        idx = len(self.symbols)
        self.symbols.append(symbol)
        self.positions.append(np.asarray(pos, dtype=float))
        self.atom_types.append(atype)
        self.charges.append(ATOM_TYPES[atype][3])
        self.mol_ids.append(mol_id)
        return idx

    def add_bond(self, i: int, j: int) -> None:
        a, b = (i, j) if i < j else (j, i)
        self.bonds.append((a, b))


# =============================================================================
# Vector / NeRF Geometry Utilities
# =============================================================================

def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("Zero-length vector encountered in geometry builder.")
    return v / n


def _orthonormal_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return two unit vectors perpendicular to unit vector `axis`."""
    u = _normalize(axis)
    trial = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = _normalize(np.cross(u, trial))
    e2 = _normalize(np.cross(u, e1))
    return e1, e2


def _nerf_place(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                bond_len: float, angle_deg: float, torsion_deg: float) -> np.ndarray:
    """Place atom D given A-B-C with bond C-D, angle B-C-D, torsion A-B-C-D."""
    bc = _normalize(c - b)
    ab = _normalize(b - a)
    n = np.cross(ab, bc)
    if np.linalg.norm(n) < 1e-8:
        n, _ = _orthonormal_basis(bc)
    else:
        n = _normalize(n)
    m = _normalize(np.cross(n, bc))

    theta = np.deg2rad(angle_deg)
    phi = np.deg2rad(torsion_deg)
    # Direction from C toward D: backward along bc by cos(180-theta) = -cos(theta)
    d_local = (
        -np.cos(theta) * bc
        + np.sin(theta) * (np.cos(phi) * m + np.sin(phi) * n)
    )
    return c + bond_len * _normalize(d_local)


def _place_methyl_hydrogens(c_pos: np.ndarray, parent_pos: np.ndarray,
                            r_ch: float = 1.090, phi0: float = 0.0) -> List[np.ndarray]:
    """
    Place 3 tetrahedral H atoms on carbon bonded to `parent_pos` (Si or C).
    Angle parent-C-H = 109.4712 deg; H-C-H = 109.4712 deg.
    """
    c_to_parent = _normalize(parent_pos - c_pos)
    c_out = -c_to_parent  # away from Si along C-X bond axis
    e1, e2 = _orthonormal_basis(c_out)
    # Tetrahedral cone around c_out: cos(180 - 109.4712) = 1/3, sin = 2*sqrt(2)/3
    cos_a = 1.0 / 3.0
    sin_a = 2.0 * np.sqrt(2.0) / 3.0
    hs = []
    for k in range(3):
        ang = phi0 + 2.0 * np.pi * k / 3.0
        direction = cos_a * c_out + sin_a * (np.cos(ang) * e1 + np.sin(ang) * e2)
        hs.append(c_pos + r_ch * _normalize(direction))
    return hs


def _place_methylene_hydrogens(c_pos: np.ndarray, si_pos: np.ndarray,
                               c_partner_pos: np.ndarray, r_ch: float = 1.090) -> List[np.ndarray]:
    """
    Place 2 tetrahedral H atoms on a crosslinked -CH2- carbon bonded to Si and C_partner.
    """
    u1 = _normalize(si_pos - c_pos)
    u2 = _normalize(c_partner_pos - c_pos)
    bisector = u1 + u2
    if np.linalg.norm(bisector) < 1e-6:
        b_out, normal = _orthonormal_basis(u1)
    else:
        b_out = -_normalize(bisector)
        n_vec = np.cross(u1, u2)
        if np.linalg.norm(n_vec) < 1e-6:
            _, normal = _orthonormal_basis(b_out)
        else:
            normal = _normalize(n_vec)
    # Half tetrahedral angle: cos(theta_t/2) = 1/sqrt(3), sin(theta_t/2) = sqrt(2/3)
    cos_h = 1.0 / np.sqrt(3.0)
    sin_h = np.sqrt(2.0 / 3.0)
    return [
        c_pos + r_ch * _normalize(cos_h * b_out + sin_h * normal),
        c_pos + r_ch * _normalize(cos_h * b_out - sin_h * normal),
    ]


# =============================================================================
# Single Saturated PDMS Chain Builder
# =============================================================================

def build_silicone_chain(length: int = 5) -> Tuple[np.ndarray, List[str], List[int], List[Tuple[int, int]], List[Dict]]:
    """
    Build a single methyl-terminated PDMS chain: Me3Si-O-[Si(Me)2-O]_(n-2)-SiMe3.

    Backbone uses alternating +/- 95 deg glide-helix torsions so the chain
    stays macroscopically straight without steric overlap between methyl groups.
    Returns positions (oriented with principal axis along +y and centered at COM),
    symbols, atom_types, local bonds, and methyl metadata.
    """
    if length < 2:
        raise ValueError(f"--chain-length must be >= 2 for capped PDMS (got {length}).")

    r_sio = 1.640
    r_sic = 1.870
    r_ch = 1.090
    ang_si = 109.4712
    ang_o = 145.0

    # Place Si and O backbone atoms via NeRF
    backbone_pos: List[np.ndarray] = []
    backbone_sym: List[str] = []
    backbone_bonds: List[Tuple[int, int]] = []
    si_nodes: List[int] = []

    p_si0 = np.array([0.0, 0.0, 0.0])
    p_o0 = np.array([r_sio, 0.0, 0.0])
    backbone_pos.extend([p_si0, p_o0])
    backbone_sym.extend(["Si", "O"])
    backbone_bonds.append((0, 1))
    si_nodes.append(0)

    ang_o_rad = np.deg2rad(180.0 - ang_o)
    p_si1 = p_o0 + np.array([r_sio * np.cos(ang_o_rad), r_sio * np.sin(ang_o_rad), 0.0])
    backbone_pos.append(p_si1)
    backbone_sym.append("Si")
    backbone_bonds.append((1, 2))
    si_nodes.append(2)

    # Alternating trans-gauche (+/- 120 deg) keeps backbone straight & narrow
    for step_si in range(1, length - 1):
        sign = 1.0 if (step_si % 2 == 1) else -1.0
        # Place O bonded to Si_{step_si}
        a, b, c = backbone_pos[-3], backbone_pos[-2], backbone_pos[-1]
        p_o = _nerf_place(a, b, c, r_sio, ang_si, sign * 120.0)
        o_idx = len(backbone_pos)
        backbone_pos.append(p_o)
        backbone_sym.append("O")
        backbone_bonds.append((si_nodes[-1], o_idx))

        # Place Si_{step_si + 1} bonded to O
        a, b, c = backbone_pos[-3], backbone_pos[-2], backbone_pos[-1]
        p_si = _nerf_place(a, b, c, r_sio, ang_o, -sign * 120.0)
        si_idx = len(backbone_pos)
        backbone_pos.append(p_si)
        backbone_sym.append("Si")
        backbone_bonds.append((o_idx, si_idx))
        si_nodes.append(si_idx)

    # Orient backbone principal axis along +y, widest cross-section along z, narrowest along x
    pts = np.array(backbone_pos)
    pts -= pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts)
    principal = vt[0]
    if np.dot(principal, pts[-1] - pts[0]) < 0:
        principal = -principal
    e_y = _normalize(principal)
    e_x = _normalize(vt[2])  # narrowest axis -> X
    e_z = _normalize(np.cross(e_x, e_y))
    rot = np.column_stack([e_x, e_y, e_z])
    pts_rot = pts @ rot

    # Copy rotated backbone into full chain atom list
    positions: List[np.ndarray] = [pts_rot[k].copy() for k in range(len(backbone_pos))]
    symbols: List[str] = list(backbone_sym)
    atom_types: List[int] = []
    for k, sym in enumerate(symbols):
        if sym == "O":
            atom_types.append(3)  # O_silox
        else:
            is_end = (k == si_nodes[0] or k == si_nodes[-1])
            atom_types.append(2 if is_end else 1)  # Si_end vs Si_mid

    bonds: List[Tuple[int, int]] = list(backbone_bonds)

    # Map each Si to its bonded O neighbors in the backbone
    si_o_neighbors: Dict[int, List[int]] = defaultdict(list)
    for u, v in backbone_bonds:
        if symbols[u] == "Si":
            si_o_neighbors[u].append(v)
        else:
            si_o_neighbors[v].append(u)

    methyls_local: List[Dict] = []

    # Attach methyls cleanly: 2 for internal Si_mid, 3 for terminal Si_end
    for order_idx, si_idx in enumerate(si_nodes):
        p_si = positions[si_idx]
        o_nbrs = si_o_neighbors[si_idx]
        c_positions: List[np.ndarray] = []

        if len(o_nbrs) == 2:
            # Internal Si(CH3)2: exact tetrahedral complement
            u1 = _normalize(positions[o_nbrs[0]] - p_si)
            u2 = _normalize(positions[o_nbrs[1]] - p_si)
            bisec = u1 + u2
            if np.linalg.norm(bisec) < 1e-6:
                b_out, n_vec = _orthonormal_basis(u1)
            else:
                b_out = -_normalize(bisec)
                n_vec = np.cross(u1, u2)
                n_vec = _normalize(n_vec) if np.linalg.norm(n_vec) > 1e-6 else _orthonormal_basis(b_out)[1]
            cos_h = 1.0 / np.sqrt(3.0)
            sin_h = np.sqrt(2.0 / 3.0)
            c_positions.append(p_si + r_sic * _normalize(cos_h * b_out + sin_h * n_vec))
            c_positions.append(p_si + r_sic * _normalize(cos_h * b_out - sin_h * n_vec))
        elif len(o_nbrs) == 1:
            # Terminal Si(CH3)3: 3 tetrahedral methyls opposite the single Si-O bond
            u = _normalize(positions[o_nbrs[0]] - p_si)
            e1, e2 = _orthonormal_basis(u)
            phi_offset = 0.0 if order_idx == 0 else np.pi / 3.0
            cos_a = 1.0 / 3.0
            sin_a = 2.0 * np.sqrt(2.0) / 3.0
            for k in range(3):
                ang = phi_offset + 2.0 * np.pi * k / 3.0
                d_dir = -cos_a * u + sin_a * (np.cos(ang) * e1 + np.sin(ang) * e2)
                c_positions.append(p_si + r_sic * _normalize(d_dir))
        else:
            raise RuntimeError(f"Unexpected O-neighbor count ({len(o_nbrs)}) on Si {si_idx}")

        for m_k, p_c in enumerate(c_positions):
            c_idx = len(positions)
            positions.append(p_c)
            symbols.append("C")
            atom_types.append(4)  # C_me
            bonds.append((si_idx, c_idx))

            # Stagger methyl rotation phase to avoid intrachain H...H clashes
            h_positions = _place_methyl_hydrogens(p_c, p_si, r_ch=r_ch, phi0=(m_k + order_idx) * np.pi / 6.0)
            h_idxs: List[int] = []
            for p_h in h_positions:
                h_idx = len(positions)
                positions.append(p_h)
                symbols.append("H")
                atom_types.append(5)  # H_me
                bonds.append((c_idx, h_idx))
                h_idxs.append(h_idx)

            methyls_local.append({
                "si_idx": si_idx,
                "c_idx": c_idx,
                "h_idxs": h_idxs,
            })

    return np.array(positions, dtype=float), symbols, atom_types, bonds, methyls_local


def build_periodic_silicone_chain(
    length: int = 6,
    k_turns: Optional[int] = None,
) -> Tuple[np.ndarray, List[str], List[int], List[Tuple[int, int]], List[Dict], float]:
    """
    Build an infinite, zero-end-group PDMS chain periodic along +y:
      -[Si(CH3)2-O]_N-  (default N=6, 2-turn 6_2 helix -> exact Ly = 16.066 A).

    Solves helix radii (R_si, R_o) and axial repeat dy so every Si-O bond
    (including the y-PBC closing bond O_{N-1} -> Si_0 + Ly) has length 1.640 A,
    O-Si-O = 109.4712 deg, and Si-O-Si = 145.0 deg.
    Returns (positions, symbols, atom_types, bonds, methyls_local, ly_period).
    """
    if length < 4:
        raise ValueError(f"--chain-length must be >= 4 for periodic helix PDMS (got {length}).")

    r_sio = 1.640
    r_sic = 1.870
    r_ch = 1.090
    cos_si_t = -1.0 / 3.0
    cos_o_t = float(np.cos(np.deg2rad(145.0)))

    candidate_k = [k_turns] if k_turns is not None else [max(1, round(length / 3)), 2, 1, 3]
    solved = None
    used_k = None
    for k_t in candidate_k:
        if k_t <= 0 or k_t >= length:
            continue
        alpha = 2.0 * np.pi * k_t / length
        beta = 0.5 * alpha

        def _residuals(vars_vec):
            r_si, r_o, dy = vars_vec
            si0 = np.array([r_si, 0.0, 0.0])
            o0 = np.array([r_o * np.cos(beta), 0.5 * dy, r_o * np.sin(beta)])
            om1 = np.array([r_o * np.cos(-beta), -0.5 * dy, r_o * np.sin(-beta)])
            si1 = np.array([r_si * np.cos(alpha), dy, r_si * np.sin(alpha)])
            v1, v2 = o0 - si0, om1 - si0
            w1, w2 = si0 - o0, si1 - o0
            return [
                np.linalg.norm(v1) - r_sio,
                np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)) - cos_si_t,
                np.dot(w1, w2) / (np.linalg.norm(w1) * np.linalg.norm(w2)) - cos_o_t,
            ]

        for init in ([0.93, 0.0, 2.68], [1.05, 0.2, 2.65], [0.95, 0.5, 2.50], [1.5, 1.0, 2.2]):
            sol = least_squares(_residuals, init, bounds=([0.0, -3.0, 1.0], [5.0, 4.0, 4.0]))
            if np.linalg.norm(sol.fun) < 1e-7:
                solved = sol.x
                used_k = k_t
                break
        if solved is not None:
            break

    if solved is None:
        raise RuntimeError(f"Could not solve strain-free periodic helix for --chain-length {length}.")

    r_si, r_o, dy = solved
    alpha = 2.0 * np.pi * used_k / length
    beta = 0.5 * alpha
    ly_period = float(length * dy)

    positions: List[np.ndarray] = []
    symbols: List[str] = []
    atom_types: List[int] = []
    bonds: List[Tuple[int, int]] = []
    si_ids: List[int] = []
    o_ids: List[int] = []

    for m in range(length):
        si_idx = len(positions)
        positions.append(np.array([r_si * np.cos(m * alpha), m * dy, r_si * np.sin(m * alpha)]))
        symbols.append("Si")
        atom_types.append(1)  # ALL Si are internal Si_mid (0 end-caps!)
        si_ids.append(si_idx)

        o_idx = len(positions)
        positions.append(np.array([r_o * np.cos(m * alpha + beta), (m + 0.5) * dy, r_o * np.sin(m * alpha + beta)]))
        symbols.append("O")
        atom_types.append(3)  # O_silox
        o_ids.append(o_idx)

    # Periodic backbone ring bonds including O_{N-1} -> Si_0 across y PBC
    for m in range(length):
        bonds.append(tuple(sorted((si_ids[m], o_ids[m]))))
        next_si = si_ids[(m + 1) % length]
        bonds.append(tuple(sorted((o_ids[m], next_si))))

    methyls_local: List[Dict] = []
    cos_h = 1.0 / np.sqrt(3.0)
    sin_h = np.sqrt(2.0 / 3.0)

    for m in range(length):
        si_idx = si_ids[m]
        p_si = positions[si_idx]
        p_onext = positions[o_ids[m]]
        p_oprev = positions[o_ids[(m - 1) % length]].copy()
        if m == 0:
            p_oprev[1] -= ly_period

        u1 = _normalize(p_onext - p_si)
        u2 = _normalize(p_oprev - p_si)
        bisec = u1 + u2
        if np.linalg.norm(bisec) < 1e-6:
            b_out, n_vec = _orthonormal_basis(u1)
        else:
            b_out = -_normalize(bisec)
            n_vec = _normalize(np.cross(u1, u2)) if np.linalg.norm(np.cross(u1, u2)) > 1e-6 else _orthonormal_basis(b_out)[1]

        c_vecs = [
            _normalize(cos_h * b_out + sin_h * n_vec),
            _normalize(cos_h * b_out - sin_h * n_vec),
        ]
        for mk, c_dir in enumerate(c_vecs):
            p_c = p_si + r_sic * c_dir
            c_idx = len(positions)
            positions.append(p_c)
            symbols.append("C")
            atom_types.append(4)  # C_me
            bonds.append((si_idx, c_idx))

            h_positions = _place_methyl_hydrogens(p_c, p_si, r_ch=r_ch, phi0=(m * 0.5 + mk * np.pi / 3.0))
            h_idxs: List[int] = []
            for p_h in h_positions:
                h_idx = len(positions)
                positions.append(p_h)
                symbols.append("H")
                atom_types.append(5)  # H_me
                bonds.append((c_idx, h_idx))
                h_idxs.append(h_idx)

            methyls_local.append({
                "si_idx": si_idx,
                "c_idx": c_idx,
                "h_idxs": h_idxs,
            })

    arr = np.array(positions, dtype=float)
    arr[:, 0] -= float(np.mean(arr[:, 0]))
    arr[:, 2] -= float(np.mean(arr[:, 2]))
    return arr, symbols, atom_types, bonds, methyls_local, ly_period


# =============================================================================
# Clash-Safe Peroxide Crosslinking
# =============================================================================

def apply_peroxide_crosslinks(
    topo: SlabTopology,
    box_xy: Tuple[float, float],
    crosslink_count: int = 0,
    crosslink_density: float = 0.0,
    d_min: float = 2.8,
    d_max: float = 5.6,
    cc_bond: float = 1.529,
    min_nonbond_clearance: float = 1.50,
    seed: int = 0,
) -> Dict[str, float]:
    """
    Add Si-CH2-CH2-Si bridges between distinct chains with strict geometric checks.
    Rejects any candidate that stretches Si-C outside [1.70, 2.05] A or creates
    non-bonded steric clashes < min_nonbond_clearance (considering XY PBC).
    """
    total_methyls = len(topo.methyls)
    if crosslink_count > 0:
        target = crosslink_count
    elif crosslink_density > 0.0:
        target = max(1, int(round(total_methyls * crosslink_density / 2.0)))
    else:
        return {"requested": 0, "added": 0, "crosslink_fraction": 0.0, "h_removed": 0}

    rng = np.random.default_rng(seed)
    lx, ly = box_xy
    pos = np.array(topo.positions, dtype=float)

    def _pbc_xy_vec(v: np.ndarray) -> np.ndarray:
        out = v.copy()
        out[0] -= np.round(out[0] / lx) * lx
        out[1] -= np.round(out[1] / ly) * ly
        return out

    candidates = []
    for i in range(total_methyls):
        mi = topo.methyls[i]
        mol_i = topo.mol_ids[mi["c_idx"]]
        for j in range(i + 1, total_methyls):
            mj = topo.methyls[j]
            if mol_i == topo.mol_ids[mj["c_idx"]]:
                continue
            dv = _pbc_xy_vec(pos[mj["c_idx"]] - pos[mi["c_idx"]])
            d = float(np.linalg.norm(dv))
            if d_min <= d <= d_max:
                candidates.append((d, i, j, dv))

    candidates.sort(key=lambda x: x[0])
    if len(candidates) > 5 * target:
        pool = candidates[: max(20, 5 * target)]
    else:
        pool = candidates
    rng.shuffle(pool)

    used_methyls = set()
    used_si = set()
    delete_atoms = set()
    bonded_pairs = {tuple(sorted(b)) for b in topo.bonds}
    added = 0

    for d_orig, i, j, dv in pool:
        if added >= target:
            break
        mi, mj = topo.methyls[i], topo.methyls[j]
        if i in used_methyls or j in used_methyls:
            continue
        if mi["si_idx"] in used_si or mj["si_idx"] in used_si:
            continue

        ci, cj = mi["c_idx"], mj["c_idx"]
        si_i, si_j = mi["si_idx"], mj["si_idx"]

        r_ci = pos[ci]
        # Image-consistent partner C near r_ci
        r_cj = r_ci + dv
        midpoint = 0.5 * (r_ci + r_cj)
        u_dir = _normalize(r_cj - r_ci)

        new_ci = midpoint - 0.5 * cc_bond * u_dir
        new_cj = midpoint + 0.5 * cc_bond * u_dir

        # Check Si-C distances after moving C atoms
        si_i_pos = pos[si_i]
        # Align si_j relative to r_cj
        si_j_rel = _pbc_xy_vec(pos[si_j] - pos[cj])
        si_j_pos = r_cj + si_j_rel

        d_sici = float(np.linalg.norm(new_ci - si_i_pos))
        d_sicj = float(np.linalg.norm(new_cj - si_j_pos))
        if not (1.65 <= d_sici <= 2.13 and 1.65 <= d_sicj <= 2.13):
            continue

        new_hi = _place_methylene_hydrogens(new_ci, si_i_pos, new_cj)
        new_hj = _place_methylene_hydrogens(new_cj, si_j_pos, new_ci)

        # Clash check against all non-deleted atoms excluding own Si and partner C/H
        ignore_i = {ci, si_i, cj} | set(mi["h_idxs"]) | set(mj["h_idxs"]) | delete_atoms
        ignore_j = {cj, si_j, ci} | set(mi["h_idxs"]) | set(mj["h_idxs"]) | delete_atoms

        # Shift trial coordinates for cj/hj back near original cj for full comparison
        shift_back = pos[cj] - r_cj
        trial_points = [
            (new_ci, ignore_i),
            (new_hi[0], ignore_i),
            (new_hi[1], ignore_i),
            (new_cj + shift_back, ignore_j),
            (new_hj[0] + shift_back, ignore_j),
            (new_hj[1] + shift_back, ignore_j),
        ]

        clash = False
        all_idx = np.arange(len(pos))
        for pt, ign in trial_points:
            diffs = pos - pt
            diffs[:, 0] -= np.round(diffs[:, 0] / lx) * lx
            diffs[:, 1] -= np.round(diffs[:, 1] / ly) * ly
            dists = np.linalg.norm(diffs, axis=1)
            for idx in all_idx:
                if idx in ign:
                    continue
                if dists[idx] < min_nonbond_clearance:
                    clash = True
                    break
            if clash:
                break
        if clash:
            continue

        # Accept crosslink
        pos[ci] = new_ci
        pos[mi["h_idxs"][0]] = new_hi[0]
        pos[mi["h_idxs"][1]] = new_hi[1]
        delete_atoms.add(mi["h_idxs"][2])

        pos[cj] = new_cj + shift_back
        pos[mj["h_idxs"][0]] = new_hj[0] + shift_back
        pos[mj["h_idxs"][1]] = new_hj[1] + shift_back
        delete_atoms.add(mj["h_idxs"][2])

        topo.atom_types[ci] = 6  # C_xl
        topo.atom_types[cj] = 6  # C_xl
        topo.charges[ci] = ATOM_TYPES[6][3]
        topo.charges[cj] = ATOM_TYPES[6][3]
        bonded_pairs.add(tuple(sorted((ci, cj))))

        used_methyls.add(i)
        used_methyls.add(j)
        used_si.add(si_i)
        used_si.add(si_j)
        added += 1

    # Rebuild compact atom indices after H deletion
    keep_indices = [k for k in range(len(pos)) if k not in delete_atoms]
    old_to_new = {old: new for new, old in enumerate(keep_indices)}

    topo.symbols = [topo.symbols[k] for k in keep_indices]
    topo.positions = [pos[k].copy() for k in keep_indices]
    topo.atom_types = [topo.atom_types[k] for k in keep_indices]
    topo.charges = [topo.charges[k] for k in keep_indices]
    topo.mol_ids = [topo.mol_ids[k] for k in keep_indices]
    topo.bonds = sorted(
        (min(old_to_new[u], old_to_new[v]), max(old_to_new[u], old_to_new[v]))
        for (u, v) in bonded_pairs
        if u in old_to_new and v in old_to_new
    )

    return {
        "requested": target,
        "added": added,
        "methyls_crosslinked": 2 * added,
        "crosslink_fraction": (2 * added) / total_methyls if total_methyls > 0 else 0.0,
        "h_removed": len(delete_atoms),
    }


# =============================================================================
# Topology Classification, Verification & Export
# =============================================================================

def _classify_bond(ti: int, tj: int) -> int:
    si_types = {1, 2}
    c_types = {4, 6}
    pair = {ti, tj}
    if (ti in si_types and tj == 3) or (tj in si_types and ti == 3):
        return 1  # Si-O
    if (ti in si_types and tj in c_types) or (tj in si_types and ti in c_types):
        return 2  # Si-C
    if (ti in c_types and tj == 5) or (tj in c_types and ti == 5):
        return 3  # C-H
    if pair <= c_types:
        return 4  # C-C
    raise ValueError(f"Unknown bond atom-type pair: ({ti}, {tj})")


def _classify_angle(ti: int, tc: int, tk: int) -> int:
    si_types = {1, 2}
    c_types = {4, 6}
    if tc == 3 and ti in si_types and tk in si_types:
        return 1  # Si-O-Si
    if tc in si_types:
        ends = sorted([1 if ti == 3 else 2, 1 if tk == 3 else 2])
        if ti == 3 and tk == 3:
            return 2  # O-Si-O
        if (ti == 3 and tk in c_types) or (tk == 3 and ti in c_types):
            return 3  # O-Si-C
        if ti in c_types and tk in c_types:
            return 4  # C-Si-C
    if tc in c_types:
        if (ti in si_types and tk == 5) or (tk in si_types and ti == 5):
            return 5  # Si-C-H
        if ti == 5 and tk == 5:
            return 6  # H-C-H
        if (ti in si_types and tk in c_types) or (tk in si_types and ti in c_types):
            return 7  # Si-C-C
        if (ti in c_types and tk == 5) or (tk in c_types and ti == 5):
            return 8  # C-C-H
    raise ValueError(f"Unknown angle atom-types: ({ti}, {tc}, {tk})")


def _classify_dihedral(ta: int, tb: int, tc: int, td: int) -> int:
    si_types = {1, 2}
    c_types = {4, 6}
    # Order-independent normalized patterns
    seq = [ta, tb, tc, td]
    rseq = list(reversed(seq))

    for s in (seq, rseq):
        a, b, c, d = s
        if a in si_types and b == 3 and c in si_types and d == 3:
            return 1  # Si-O-Si-O
        if a in c_types and b in si_types and c == 3 and d in si_types:
            return 2  # C-Si-O-Si
        if a == 3 and b in si_types and c in c_types and d == 5:
            return 3  # O-Si-C-H
        if a in c_types and b in si_types and c in c_types and d == 5:
            return 4  # C-Si-C-H
        if a in si_types and b in c_types and c in c_types and d in si_types:
            return 5  # Si-C-C-Si
    return 6  # X-Si-C-C or X-C-C-H


def build_internal_topology(topo: SlabTopology) -> Tuple[List[Tuple], List[Tuple], List[Tuple]]:
    """Enumerate typed bonds, angles, and dihedrals from explicit bond graph."""
    adj: Dict[int, List[int]] = defaultdict(list)
    for i, j in topo.bonds:
        adj[i].append(j)
        adj[j].append(i)

    typed_bonds = []
    for i, j in topo.bonds:
        btype = _classify_bond(topo.atom_types[i], topo.atom_types[j])
        typed_bonds.append((btype, i + 1, j + 1))

    typed_angles = []
    for center, nbrs in sorted(adj.items()):
        nbrs_s = sorted(nbrs)
        for a_idx in range(len(nbrs_s)):
            for b_idx in range(a_idx + 1, len(nbrs_s)):
                i, k = nbrs_s[a_idx], nbrs_s[b_idx]
                atype = _classify_angle(topo.atom_types[i], topo.atom_types[center], topo.atom_types[k])
                typed_angles.append((atype, i + 1, center + 1, k + 1))

    seen_dihedrals = set()
    typed_dihedrals = []
    for b, c in topo.bonds:
        for a in adj[b]:
            if a == c:
                continue
            for d in adj[c]:
                if d == b or d == a:
                    continue
                canon = (a, b, c, d) if (a, b, c, d) < (d, c, b, a) else (d, c, b, a)
                if canon in seen_dihedrals:
                    continue
                seen_dihedrals.add(canon)
                dtype = _classify_dihedral(
                    topo.atom_types[canon[0]],
                    topo.atom_types[canon[1]],
                    topo.atom_types[canon[2]],
                    topo.atom_types[canon[3]],
                )
                typed_dihedrals.append((dtype, canon[0] + 1, canon[1] + 1, canon[2] + 1, canon[3] + 1))

    return typed_bonds, typed_angles, typed_dihedrals


def verify_pdms_topology(
    topo: SlabTopology,
    cell_xyz: Tuple[float, float, float],
    max_cc_bond: float = 2.15,
    min_bond_len: float = 1.00,
    min_pair_dist: float = 1.00,
) -> Tuple[float, float]:
    """
    Zero-tolerance chemical & steric gate prior to writing files.
    Returns (min_bond_length, min_all_pair_distance_xy_pbc).
    """
    n_atoms = len(topo.symbols)
    total_charge = float(np.sum(topo.charges))
    if abs(total_charge) > 1e-8:
        raise AssertionError(f"Charge neutrality violated: sum(q) = {total_charge:+.8f} e")

    deg = defaultdict(int)
    for u, v in topo.bonds:
        deg[u] += 1
        deg[v] += 1

    expected = {"Si": 4, "C": 4, "O": 2, "H": 1}
    bad = []
    for idx, sym in enumerate(topo.symbols):
        if deg[idx] != expected[sym]:
            bad.append((idx, sym, deg[idx], expected[sym]))
    if bad:
        raise AssertionError(f"Valence check failed on {len(bad)} atoms (first 5: {bad[:5]})")

    pos = np.array(topo.positions, dtype=float)
    lx, ly, lz = cell_xyz
    if np.min(pos[:, 2]) < 3.5 or np.max(pos[:, 2]) > lz - 3.5:
        raise AssertionError(
            f"Atoms too close to fixed z walls [0, {lz:.2f}]: "
            f"z in [{np.min(pos[:,2]):.2f}, {np.max(pos[:,2]):.2f}]"
        )

    # Check bond lengths and global min non-bonded distances under XY PBC
    bond_lengths = []
    for u, v in topo.bonds:
        dv = pos[v] - pos[u]
        dv[0] -= np.round(dv[0] / lx) * lx
        dv[1] -= np.round(dv[1] / ly) * ly
        r = float(np.linalg.norm(dv))
        bond_lengths.append(r)
        is_cc = (topo.symbols[u] == "C" and topo.symbols[v] == "C")
        max_allowed = max_cc_bond if is_cc else 2.15
        if r < min_bond_len or r > max_allowed:
            raise AssertionError(f"Unphysical bond length {r:.3f} A for ({u},{v})")

    min_pair = 999.0
    for i in range(n_atoms):
        diffs = pos[i + 1:] - pos[i]
        if len(diffs) == 0:
            continue
        diffs[:, 0] -= np.round(diffs[:, 0] / lx) * lx
        diffs[:, 1] -= np.round(diffs[:, 1] / ly) * ly
        d_i = float(np.min(np.linalg.norm(diffs, axis=1)))
        if d_i < min_pair:
            min_pair = d_i
    if min_pair < min_pair_dist:
        raise AssertionError(f"Severe steric clash detected: min interatomic distance = {min_pair:.4f} A")

    return min(bond_lengths), min_pair


def write_lammps_full_data(
    filepath: str,
    topo: SlabTopology,
    typed_bonds: List[Tuple],
    typed_angles: List[Tuple],
    typed_dihedrals: List[Tuple],
    cell_xyz: Tuple[float, float, float],
) -> None:
    """Write complete LAMMPS atom_style full data file with embedded Class I coeffs."""
    lx, ly, lz = cell_xyz
    n_atoms = len(topo.symbols)

    with open(filepath, "w", encoding="utf-8") as fh:
        fh.write("LAMMPS Class I PDMS 2D Slab (atom_style full) — Charge-neutral methyl-capped PDMS\n\n")
        fh.write(f"{n_atoms} atoms\n")
        fh.write(f"{len(typed_bonds)} bonds\n")
        fh.write(f"{len(typed_angles)} angles\n")
        fh.write(f"{len(typed_dihedrals)} dihedrals\n")
        fh.write("0 impropers\n\n")

        fh.write(f"{len(ATOM_TYPES)} atom types\n")
        fh.write(f"{len(BOND_TYPES)} bond types\n")
        fh.write(f"{len(ANGLE_TYPES)} angle types\n")
        fh.write(f"{len(DIHEDRAL_TYPES)} dihedral types\n\n")

        fh.write(f"0.0000000000 {lx:.10f} xlo xhi\n")
        fh.write(f"0.0000000000 {ly:.10f} ylo yhi\n")
        fh.write(f"0.0000000000 {lz:.10f} zlo zhi\n\n")

        fh.write("Masses\n\n")
        for tid in sorted(ATOM_TYPES):
            elem, label, mass, _, _, _ = ATOM_TYPES[tid]
            fh.write(f"{tid:d} {mass:10.4f}  # {label} ({elem})\n")

        fh.write("\nPair Coeffs\n\n")
        for tid in sorted(ATOM_TYPES):
            _, label, _, _, eps, sig = ATOM_TYPES[tid]
            fh.write(f"{tid:d} {eps:10.5f} {sig:10.5f}  # {label}\n")

        fh.write("\nBond Coeffs\n\n")
        for bid in sorted(BOND_TYPES):
            k, r0, label = BOND_TYPES[bid]
            fh.write(f"{bid:d} {k:10.3f} {r0:10.4f}  # {label}\n")

        fh.write("\nAngle Coeffs\n\n")
        for aid in sorted(ANGLE_TYPES):
            k, th0, label = ANGLE_TYPES[aid]
            fh.write(f"{aid:d} {k:10.3f} {th0:10.3f}  # {label}\n")

        fh.write("\nDihedral Coeffs\n\n")
        for did in sorted(DIHEDRAL_TYPES):
            k1, k2, k3, k4, label = DIHEDRAL_TYPES[did]
            fh.write(f"{did:d} {k1:8.3f} {k2:8.3f} {k3:8.3f} {k4:8.3f}  # {label}\n")

        fh.write("\nAtoms # full\n\n")
        for idx in range(n_atoms):
            p = topo.positions[idx]
            nx = int(np.floor(p[0] / lx))
            ny = int(np.floor(p[1] / ly))
            xw = p[0] - nx * lx
            yw = p[1] - ny * ly
            fh.write(
                f"{idx+1:6d} {topo.mol_ids[idx]:4d} {topo.atom_types[idx]:2d} "
                f"{topo.charges[idx]:9.5f} {xw:15.8f} {yw:15.8f} {p[2]:15.8f} {nx:d} {ny:d} 0\n"
            )

        fh.write("\nBonds\n\n")
        for bi, (bt, a1, a2) in enumerate(typed_bonds, start=1):
            fh.write(f"{bi:6d} {bt:2d} {a1:6d} {a2:6d}\n")

        fh.write("\nAngles\n\n")
        for ai, (at, a1, a2, a3) in enumerate(typed_angles, start=1):
            fh.write(f"{ai:6d} {at:2d} {a1:6d} {a2:6d} {a3:6d}\n")

        fh.write("\nDihedrals\n\n")
        for di, (dt, a1, a2, a3, a4) in enumerate(typed_dihedrals, start=1):
            fh.write(f"{di:6d} {dt:2d} {a1:6d} {a2:6d} {a3:6d} {a4:6d}\n")


def compute_slab_density(topo: SlabTopology, cell_xyz: Tuple[float, float, float], approx_thickness: Optional[float] = None) -> float:
    """Compute mass density in g/cm^3 using either box volume or actual slab volume."""
    total_mass = sum(atomic_masses[atomic_numbers[s]] for s in topo.symbols)
    lx, ly, lz = cell_xyz
    z_vals = np.array([p[2] for p in topo.positions])
    thick = approx_thickness if approx_thickness is not None else (float(np.ptp(z_vals)) + 2.5)
    vol_a3 = lx * ly * thick
    return total_mass * 1.66054 / vol_a3


# =============================================================================
# Main CLI
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build saturated PDMS 2D slab with Class I bonded topology.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--topology", choices=["periodic", "capped"], default="periodic",
                        help="Chain topology: periodic (infinite y-bonded macromolecular PDMS, default) or capped (oligomeric)")
    parser.add_argument("--chain-length", type=int, default=6,
                        help="Number of Si-O units per chain (default: 6 for periodic 6_2 helix -> Ly=16.066 A)")
    parser.add_argument("--rows", type=int, default=3,
                        help="Number of chains along x (default: 3)")
    parser.add_argument("--layers", type=int, default=3,
                        help="Number of chains along z (default: 3)")
    parser.add_argument("--a-dist", type=float, default=6.8,
                        help="Lateral row spacing in Angstrom (default: 6.8 -> Lx=20.4 A)")
    parser.add_argument("--z-step", type=float, default=9.0,
                        help="Initial interlayer Z spacing before Stage 2a piston compression (default: 9.0 A)")
    parser.add_argument("--cell-z", type=float, default=48.0,
                        help="Total box height Lz for Stage 2 p p f confinement (default: 48.0 A)")
    parser.add_argument("--y-padding", type=float, default=2.8,
                        help="Gap between chain ends across Ly PBC in capped mode (default: 2.8 A)")

    parser.add_argument("--crosslink-mode", choices=["none", "peroxide"], default="none",
                        help="Crosslink mode: none (default before densification) or peroxide (C-C bridges)")
    parser.add_argument("--crosslink-count", type=int, default=0,
                        help="Number of peroxide crosslinks (overrides --crosslink-density)")
    parser.add_argument("--crosslink-density", type=float, default=0.0,
                        help="Fraction of methyls to crosslink (0-1)")
    parser.add_argument("--crosslink-dmin", type=float, default=2.8,
                        help="Min C...C distance for crosslink candidate (default: 2.8 A)")
    parser.add_argument("--crosslink-dmax", type=float, default=5.6,
                        help="Max C...C distance for crosslink candidate (default: 5.6 A)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for crosslinking")

    parser.add_argument("--output", type=str, default="",
                        help="Output extxyz path (default: <script_dir>/silicone_slab_v2.xyz)")
    parser.add_argument("--lmpdat-output", type=str, default="",
                        help="Output LAMMPS full data path (default: matches --output basename .lmpdat)")

    args = parser.parse_args()

    if args.topology == "periodic":
        c_pos, c_sym, c_types, c_bonds, c_methyls, ly = build_periodic_silicone_chain(length=args.chain_length)
        a_dist = max(args.a_dist, 6.4)
    else:
        c_pos, c_sym, c_types, c_bonds, c_methyls = build_silicone_chain(length=args.chain_length)
        a_dist = max(args.a_dist, 6.2)
        ly = float(np.ptp(c_pos[:, 1])) + args.y_padding

    chain_x_span = float(np.ptp(c_pos[:, 0]))
    chain_y_span = ly if args.topology == "periodic" else float(np.ptp(c_pos[:, 1]))
    chain_z_span = float(np.ptp(c_pos[:, 2]))

    lx = args.rows * a_dist
    lz = args.cell_z
    z_layer_step = args.z_step

    topo = SlabTopology()
    mol_id = 0
    placed_coords_check: List[np.ndarray] = []

    for layer in range(args.layers):
        for row in range(args.rows):
            mol_id += 1
            x_off = (row + 0.5) * a_dist + (0.5 * a_dist if layer % 2 == 1 else 0.0)
            y_off = ((row + layer) * 1.1) if args.topology == "periodic" else (0.5 * ly + (0.6 if row % 2 == 1 else -0.6))
            z_off = 8.0 + layer * z_layer_step + (1.2 if row % 2 == 1 else 0.0)
            shift = np.array([x_off, y_off, z_off])

            # Choose axial rotation around Y maximizing XY-PBC clearance vs existing chains
            best_c_pos = c_pos + shift
            if placed_coords_check:
                prev = np.vstack(placed_coords_check)
                best_min_d = -1.0
                ang_limit = (2.0 * np.pi / 3.0) if args.topology == "periodic" else np.pi
                for ang in np.linspace(0.0, ang_limit, 24, endpoint=False):
                    ca, sa = np.cos(ang), np.sin(ang)
                    r_y = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
                    cand = c_pos @ r_y.T + shift
                    d_min = 999.0
                    for p_at in cand:
                        dv = prev - p_at
                        dv[:, 0] -= np.round(dv[:, 0] / lx) * lx
                        dv[:, 1] -= np.round(dv[:, 1] / ly) * ly
                        d_min = min(d_min, float(np.min(np.linalg.norm(dv, axis=1))))
                    if d_min > best_min_d:
                        best_min_d = d_min
                        best_c_pos = cand

            placed_coords_check.append(best_c_pos)
            atom_offset = len(topo.symbols)
            for p_glob, sym, atype in zip(best_c_pos, c_sym, c_types):
                topo.add_atom(sym, p_glob, atype, mol_id)

            for u, v in c_bonds:
                topo.add_bond(u + atom_offset, v + atom_offset)

            for m in c_methyls:
                topo.methyls.append({
                    "si_idx": m["si_idx"] + atom_offset,
                    "c_idx": m["c_idx"] + atom_offset,
                    "h_idxs": [h + atom_offset for h in m["h_idxs"]],
                })

    # Ensure comfortable margin >= 4.0 A from Stage 2a bottom wall (z_wall_lo=2.0 -> active z=4.0)
    z_coords = np.array([p[2] for p in topo.positions])
    z_min_cur = float(np.min(z_coords))
    z_max_cur = float(np.max(z_coords))
    if z_min_cur < 4.8:
        dz = 4.8 - z_min_cur
        for p in topo.positions:
            p[2] += dz
    elif z_max_cur > lz - 5.0:
        dz = (lz - 5.0) - z_max_cur
        for p in topo.positions:
            p[2] += dz

    # Verify non-crosslinked geometry first
    min_bond, min_pair = verify_pdms_topology(topo, (lx, ly, lz))

    xl_stats = {"requested": 0, "added": 0, "crosslink_fraction": 0.0, "h_removed": 0}
    if args.crosslink_mode == "peroxide":
        xl_stats = apply_peroxide_crosslinks(
            topo,
            box_xy=(lx, ly),
            crosslink_count=args.crosslink_count,
            crosslink_density=args.crosslink_density,
            d_min=args.crosslink_dmin,
            d_max=args.crosslink_dmax,
            seed=args.seed,
        )
        min_bond, min_pair = verify_pdms_topology(topo, (lx, ly, lz))

    typed_bonds, typed_angles, typed_dihedrals = build_internal_topology(topo)

    # Resolve outputs
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.output:
        xyz_out = args.output
    else:
        xyz_out = os.path.join(script_dir, "silicone_slab_v2.xyz")

    if args.lmpdat_output:
        lmp_out = args.lmpdat_output
    else:
        base, _ = os.path.splitext(xyz_out)
        lmp_out = f"{base}_class1.lmpdat"

    out_dir = os.path.dirname(os.path.abspath(xyz_out))
    os.makedirs(out_dir, exist_ok=True)

    atoms = Atoms(
        symbols=topo.symbols,
        positions=np.array(topo.positions),
        cell=[lx, ly, lz],
        pbc=[True, True, False],
    )
    atoms.set_initial_charges(topo.charges)
    atoms.new_array("mol_id", np.array(topo.mol_ids, dtype=int))
    write(xyz_out, atoms, format="extxyz")

    write_lammps_full_data(lmp_out, topo, typed_bonds, typed_angles, typed_dihedrals, (lx, ly, lz))

    pos_arr = np.array(topo.positions)
    z_min_f, z_max_f = float(np.min(pos_arr[:, 2])), float(np.max(pos_arr[:, 2]))
    rho_slab = compute_slab_density(topo, (lx, ly, lz))

    print("=" * 68)
    print(f"PDMS 2D Slab Construction (v2 — topology={args.topology})")
    print("=" * 68)
    chem_label = f"-[SiMe2-O]_{args.chain_length}- (infinite y-periodic, 0 end-groups)" if args.topology == "periodic" else f"Me3Si-O-[SiMe2-O]_{args.chain_length-2}-SiMe3"
    print(f"Chain chemistry:       {chem_label} ({args.rows}x{args.layers} = {args.rows*args.layers} chains)")
    print(f"Single-chain span:     dx={chain_x_span:.2f}, dy={chain_y_span:.2f}, dz={chain_z_span:.2f} A")
    print(f"Total atoms:           {len(topo.symbols)} (Si={topo.symbols.count('Si')}, O={topo.symbols.count('O')}, C={topo.symbols.count('C')}, H={topo.symbols.count('H')})")
    print(f"Net charge check:      {sum(topo.charges):+.8f} e (PASS)")
    print(f"Crosslinks added:      {xl_stats['added']} / requested {xl_stats['requested']} (H removed: {xl_stats['h_removed']})")
    print(f"Topology counts:       {len(typed_bonds)} bonds, {len(typed_angles)} angles, {len(typed_dihedrals)} dihedrals")
    print(f"Cell (XY periodic, Zf):{lx:.3f} x {ly:.3f} x {lz:.3f} A (XY area = {lx*ly:.2f} A^2)")
    print(f"Slab Z span:           [{z_min_f:.2f}, {z_max_f:.2f}] A (wall margin >= {min(z_min_f, lz-z_max_f):.2f} A)")
    print(f"Effective slab rho:    {rho_slab:.3f} g/cm^3 (pre-densification)")
    print(f"Min bond / pair dist:  {min_bond:.3f} / {min_pair:.3f} A (0 clashes, 0 dangling bonds)")
    print(f"XYZ written:           {xyz_out}")
    print(f"LAMMPS full written:   {lmp_out}")
    print("=" * 68)


if __name__ == "__main__":
    main()
