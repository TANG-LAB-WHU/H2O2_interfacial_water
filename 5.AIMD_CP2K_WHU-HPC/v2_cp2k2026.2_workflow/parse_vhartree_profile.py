#!/usr/bin/env python3
"""
Parse CP2K `V_HARTREE_CUBE` files to extract planar-averaged electrostatic
potential phi(z), perpendicular electric field E_z(z), and macroscopic local
perpendicular permittivity eps_perp(z) = (D_z / eps0) / E_z(z).

CRITICAL SIGN CONVENTION:
  CP2K prints Hartree potential energy of an electron: V_CP2K = (-e) * phi(r) in Ha.
  Therefore physical electrostatic potential is:
      phi(r) [V] = - V_CP2K [Ha] * 27.211386245988
"""

from __future__ import annotations

import argparse
from typing import Tuple

import numpy as np

BOHR_TO_ANG = 0.529177210903
HA_TO_EV = 27.211386245988


def read_cube_xy_planar(cube_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read Gaussian .cube and return (z_ang, v_cp2k_ha_xy_mean)."""
    with open(cube_path, "r", encoding="utf-8") as fh:
        _ = fh.readline()
        _ = fh.readline()
        nat_parts = fh.readline().split()
        n_atoms = abs(int(nat_parts[0]))
        ox, oy, oz = float(nat_parts[1]), float(nat_parts[2]), float(nat_parts[3])
        nx, *vx = [float(x) for x in fh.readline().split()]
        ny, *vy = [float(x) for x in fh.readline().split()]
        nz, *vz = [float(x) for x in fh.readline().split()]
        nx, ny, nz = int(nx), int(ny), int(nz)
        for _ in range(n_atoms):
            fh.readline()
        vals = np.fromstring(fh.read(), sep=" ", dtype=float)

    grid = vals[: nx * ny * nz].reshape((nx, ny, nz))
    dz_bohr = vz[2]
    z_ang = (oz + np.arange(nz) * dz_bohr) * BOHR_TO_ANG
    v_xy = grid.mean(axis=(0, 1))
    return z_ang, v_xy


def macro_average(arr: np.ndarray, dz_ang: float, window_ang: float = 3.0) -> np.ndarray:
    """Apply periodic boxcar macro-averaging to smooth atomic-core oscillations."""
    n_win = max(1, int(round(window_ang / dz_ang)))
    kernel = np.ones(n_win, dtype=float) / n_win
    pad = n_win
    padded = np.concatenate([arr[-pad:], arr, arr[:pad]])
    conv = np.convolve(padded, kernel, mode="same")
    return conv[pad: pad + len(arr)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract E_z(z) and eps_perp(z) from CP2K V_HARTREE_CUBE.")
    parser.add_argument("--cube", required=True, help="Path to CP2K V_HARTREE_CUBE file")
    parser.add_argument("--d-vnm", type=float, default=0.0, help="Applied displacement field D/eps0 in V/nm")
    parser.add_argument("--window-ang", type=float, default=3.2, help="Macroscopic averaging window in Angstrom (default: 3.2 A)")
    parser.add_argument("--out-csv", default="vhartree_profile.csv", help="Output CSV path")
    args = parser.parse_args()

    z_ang, v_cp2k_ha = read_cube_xy_planar(args.cube)
    dz_ang = float(z_ang[1] - z_ang[0])

    # Negate CP2K electron-energy sign to obtain physical electrostatic potential phi [V]
    phi_raw_v = -v_cp2k_ha * HA_TO_EV
    phi_macro_v = macro_average(phi_raw_v, dz_ang, window_ang=args.window_ang)
    phi_macro_v = macro_average(phi_macro_v, dz_ang, window_ang=args.window_ang)  # double window removes bilayer ripples cleanly

    # E_z = -d(phi)/dz in V/A -> multiply by 10 for V/nm (periodic central gradient)
    dz_nm = dz_ang / 10.0
    ez_vnm = -(np.roll(phi_macro_v, -1) - np.roll(phi_macro_v, 1)) / (2.0 * dz_nm)

    with np.errstate(divide="ignore", invalid="ignore"):
        eps_perp = np.where(np.abs(ez_vnm) > 0.05, args.d_vnm / ez_vnm, np.nan) if args.d_vnm > 0.0 else np.full_like(ez_vnm, np.nan)

    data = np.column_stack([z_ang, phi_raw_v, phi_macro_v, ez_vnm, eps_perp])
    np.savetxt(
        args.out_csv,
        data,
        delimiter=",",
        header="z_A,phi_raw_V,phi_macro_V,Ez_V_per_nm,eps_perp",
        comments="",
        fmt="%.6f",
    )
    print(f"Wrote {len(z_ang)} Z-slices to {args.out_csv} (dz={dz_ang:.4f} A, window={args.window_ang:.2f} A)")


if __name__ == "__main__":
    main()

