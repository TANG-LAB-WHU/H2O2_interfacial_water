#!/usr/bin/env python3
"""
Extract every N-th frame from a Stage 5 production trajectory and generate
ready-to-submit offline `RUN_TYPE ENERGY` jobs with V_HARTREE_CUBE and
WANNIER_CENTERS enabled (`05_post_vhartree_mlwf`).

Handles CP2K mixed-basis species labels (`Op`, `Hp`) cleanly via direct XYZ I/O
without passing non-periodic-table kind labels through ASE `Atoms`.
"""

from __future__ import annotations

import argparse
import os
import re
from typing import List, Tuple


def _read_xyz_frames_raw(path: str) -> List[Tuple[str, List[Tuple[str, float, float, float]]]]:
    """Read multi-frame XYZ/extxyz preserving arbitrary species labels (e.g. Op, Hp)."""
    frames = []
    with open(path, "r", encoding="utf-8") as fh:
        while True:
            n_line = fh.readline()
            if not n_line:
                break
            n_line = n_line.strip()
            if not n_line:
                continue
            n_atoms = int(n_line)
            comment = fh.readline().rstrip("\n")
            atoms = []
            for _ in range(n_atoms):
                parts = fh.readline().split()
                atoms.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
            frames.append((comment, atoms))
    return frames


def _write_xyz_raw(path: str, comment: str, atoms: List[Tuple[str, float, float, float]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"{len(atoms)}\n")
        fh.write(f"{comment}\n")
        for sym, x, y, z in atoms:
            fh.write(f"{sym:4s} {x:16.8f} {y:16.8f} {z:16.8f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create offline V_HARTREE_CUBE + MLWF CP2K frame jobs.")
    parser.add_argument("--traj", required=True, help="Production trajectory (-pos-1.xyz)")
    parser.add_argument("--template-inp", required=True, help="Template post_frame.inp")
    parser.add_argument("--template-slurm", required=True, help="Template run_cp2k_v2026.slurm")
    parser.add_argument("--out-dir", required=True, help="Directory to create per-frame job folders")
    parser.add_argument("--stride", type=int, default=100, help="Frame stride (default: 100 = 50 fs at 0.5 fs dt)")
    parser.add_argument("--start", type=int, default=0, help="Start frame index (default: 0)")
    args = parser.parse_args()

    with open(args.template_inp, "r", encoding="utf-8") as fh:
        tpl_inp = fh.read()
    with open(args.template_slurm, "r", encoding="utf-8") as fh:
        tpl_slurm = fh.read()

    use_mixed = ("&KIND Op" in tpl_inp)
    all_frames = _read_xyz_frames_raw(args.traj)
    selected = all_frames[args.start::args.stride]

    # Load reference species sequence from template coordinate file if mixed basis is active
    ref_syms = None
    if use_mixed:
        m_coord = re.search(r"^\s*COORD_FILE_NAME\s+(\S+)", tpl_inp, re.M)
        if m_coord:
            ref_path = os.path.join(os.path.dirname(os.path.abspath(args.template_inp)), m_coord.group(1))
            if os.path.exists(ref_path):
                ref_frames = _read_xyz_frames_raw(ref_path)
                if ref_frames:
                    ref_syms = [a[0] for a in ref_frames[0][1]]

    os.makedirs(args.out_dir, exist_ok=True)
    for k, (comment, atoms) in enumerate(selected):
        frame_idx = args.start + k * args.stride
        jdir = os.path.join(args.out_dir, f"frame_{frame_idx:06d}")
        os.makedirs(jdir, exist_ok=True)

        if ref_syms is not None and len(ref_syms) == len(atoms):
            out_atoms = [(ref_syms[i], atoms[i][1], atoms[i][2], atoms[i][3]) for i in range(len(atoms))]
        else:
            out_atoms = atoms

        xyz_name = f"frame_{frame_idx:06d}.xyz"
        _write_xyz_raw(os.path.join(jdir, xyz_name), comment or f"Frame {frame_idx}", out_atoms)

        inp_txt = re.sub(r"COORD_FILE_NAME\s+\S+", f"COORD_FILE_NAME {xyz_name}", tpl_inp)
        inp_txt = re.sub(r"PROJECT\s+\S+", f"PROJECT post_{frame_idx:06d}", inp_txt)
        with open(os.path.join(jdir, "post_frame.inp"), "w", encoding="utf-8") as fh:
            fh.write(inp_txt)

        slurm_txt = (
            tpl_slurm
            .replace("__JOB_NAME__", f"post_{frame_idx:06d}")
            .replace("__INPUT_FILE__", "post_frame.inp")
            .replace("__PROJECT_NAME__", f"post_{frame_idx:06d}")
        )
        with open(os.path.join(jdir, "run_cp2k_v2026.slurm"), "w", encoding="utf-8") as fh:
            fh.write(slurm_txt)

    print(f"Generated {len(selected)} V_HARTREE_CUBE + MLWF frame jobs in {args.out_dir}")


if __name__ == "__main__":
    main()
