#!/usr/bin/env python3
"""
Analyze CP2K Stage 5.0 4-Way Benchmark (`allTZVP` vs `mixedDZVP` x `600 vs 800 Ry`).

Reads:
  - `*-1.ener` column 7 (`UsedTime[s]`) for MD step wall times (skips Step 0/1 warmup)
  - `*.out` for `SCF run converged in N steps`
  - Frame 0 of `*-frc-1.xyz` (raw XYZ reader supporting `Op`/`Hp` species labels)
    to compare Frame 0 atomic forces at the shared initial geometry against `02_allTZVP_800Ry`.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from typing import Optional, Tuple

import numpy as np

HA_BOHR_TO_MEV_ANG = 51422.0674763


def _parse_timing_and_scf(bench_subdir: str) -> Tuple[float, float]:
    mean_t = float("nan")
    eners = sorted(glob.glob(os.path.join(bench_subdir, "*-1.ener")))
    if eners:
        times = []
        with open(eners[0], "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                if len(parts) >= 7:
                    step = int(float(parts[0]))
                    used_t = float(parts[6])
                    if step >= 1:
                        times.append((step, used_t))
        # Skip Step 1 ATOMIC initial-guess SCF if subsequent extrapolated steps exist
        steady = [t for st, t in times if st >= 2]
        if steady:
            mean_t = float(np.mean(steady))
        elif times:
            mean_t = float(np.mean([t for _, t in times]))

    mean_scf = float("nan")
    outs = sorted(glob.glob(os.path.join(bench_subdir, "*.out")))
    if outs:
        with open(outs[0], "r", encoding="utf-8", errors="replace") as fh:
            txt = fh.read()
        scf_counts = [int(m.group(1)) for m in re.finditer(r"SCF run converged in\s+(\d+)\s+steps", txt)]
        if len(scf_counts) > 2:
            # Skip step 0 and step 1 initial guess
            mean_scf = float(np.mean(scf_counts[2:]))
        elif scf_counts:
            mean_scf = float(np.mean(scf_counts))

    return mean_t, mean_scf


def _read_force_frame0(frc_xyz_path: str) -> np.ndarray:
    """Read Frame 0 atomic forces (N, 3) in Ha/bohr directly without ASE symbol lookup."""
    with open(frc_xyz_path, "r", encoding="utf-8") as fh:
        n_atoms = int(fh.readline().strip())
        _ = fh.readline()
        forces = np.zeros((n_atoms, 3), dtype=float)
        for i in range(n_atoms):
            parts = fh.readline().split()
            forces[i, 0] = float(parts[1])
            forces[i, 1] = float(parts[2])
            forces[i, 2] = float(parts[3])
    return forces


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze 00_benchmark CP2K runs.")
    parser.add_argument("--bench-dir", required=True, help="Path to 00_benchmark directory")
    args = parser.parse_args()

    subdirs = ["01_allTZVP_600Ry", "02_allTZVP_800Ry", "03_mixedDZVP_600Ry", "04_mixedDZVP_800Ry"]
    ref_frc_glob = sorted(glob.glob(os.path.join(args.bench_dir, "02_allTZVP_800Ry", "*-frc-1.xyz")))
    ref_f0: Optional[np.ndarray] = _read_force_frame0(ref_frc_glob[0]) if ref_frc_glob else None

    print("=" * 78)
    print(f"{'Benchmark':<22} {'s/step':>8} {'SCF/step':>9} {'Force RMSE (meV/A)':>20} {'Max |dF| (meV/A)':>16}")
    print("-" * 78)

    for sd in subdirs:
        d = os.path.join(args.bench_dir, sd)
        frcs = sorted(glob.glob(os.path.join(d, "*-frc-1.xyz")))
        mean_t, mean_scf = _parse_timing_and_scf(d) if os.path.isdir(d) else (float("nan"), float("nan"))
        rmse_mev = max_mev = float("nan")
        if ref_f0 is not None and frcs:
            f0 = _read_force_frame0(frcs[0])
            if f0.shape == ref_f0.shape:
                diff = (f0 - ref_f0) * HA_BOHR_TO_MEV_ANG
                rmse_mev = float(np.sqrt(np.mean(diff ** 2)))
                max_mev = float(np.max(np.abs(diff)))
        print(f"{sd:<22} {mean_t:8.2f} {mean_scf:9.1f} {rmse_mev:20.2f} {max_mev:16.2f}")

    print("=" * 78)
    print("Criterion: Accept Mixed-DZVP / 600 Ry if Frame-0 Force RMSE < 25 meV/A vs all-TZVP/800 Ry.")


if __name__ == "__main__":
    main()
