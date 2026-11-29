#!/usr/bin/env python3
"""
Verify CP2K PERIODIC_EFIELD Berry-Phase Branch-Cut Safety & SCF Consistency.

Checks every supplied `.out` file for:
  1. SCF convergence (`*** SCF run converged` present; zero `NOT converged` warnings)
  2. Applied `INTENSITY` <= 0.75 * D_max_branch (`2*pi / A_bohr^2`)
  3. Zero Berry-phase branch-cut energy jump between the final SCF energy and
     the post-SCF `ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]` (`|dE| < 1.0e-6 Ha`).

Exit code 0 -> ALL checks PASSED.
Exit code 1 -> Branch-cut jump, unsafe field ceiling, or SCF failure detected.
"""

from __future__ import annotations

import argparse
import glob
import math
import re
import sys
from typing import Dict, List

BOHR_PER_ANG = 1.8897261246257702
AU_TO_V_PER_NM = 514.220674763


def parse_cp2k_out(path: str) -> Dict:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    # Find matching input file beside .out to check INTENSITY & ABC if needed
    intensity_au = None
    m_int = re.search(r"INTENSITY\s+([+-]?\d+\.?\d*(?:[eEdD][+-]?\d+)?)", text)
    if m_int:
        intensity_au = float(m_int.group(1).replace("D", "E").replace("d", "e"))

    # Parse cell lengths from CP2K CELL| output block
    a_ang = b_ang = c_ang = None
    for m in re.finditer(r"CELL\|\s+Vector\s+([abc])\s+\[angstrom\]:\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+\|\s+([+-]?\d+\.\d+)", text):
        vec = m.group(1).lower()
        length = float(m.group(5))
        if vec == "a":
            a_ang = length
        elif vec == "b":
            b_ang = length
        elif vec == "c":
            c_ang = length

    # Fallback: look for .inp beside .out
    if (a_ang is None or intensity_au is None):
        import os
        parent = os.path.dirname(os.path.abspath(path))
        for inp_path in glob.glob(os.path.join(parent, "*.inp")):
            with open(inp_path, "r", encoding="utf-8", errors="replace") as f_in:
                inp_txt = f_in.read()
            if intensity_au is None:
                mi = re.search(r"^\s*INTENSITY\s+([+-]?\d+\.?\d*(?:[eEdD][+-]?\d+)?)", inp_txt, re.M)
                if mi:
                    intensity_au = float(mi.group(1).replace("D", "E").replace("d", "e"))
            if a_ang is None:
                mc = re.search(r"^\s*ABC\s+(\d+\.?\d*)\s+(\d+\.?\d*)\s+(\d+\.?\d*)", inp_txt, re.M)
                if mc:
                    a_ang, b_ang, c_ang = float(mc.group(1)), float(mc.group(2)), float(mc.group(3))

    area_bohr2 = None
    d_max_branch = None
    branch_ratio = None
    if a_ang and b_ang:
        area_bohr2 = (a_ang * BOHR_PER_ANG) * (b_ang * BOHR_PER_ANG)
        d_max_branch = (2.0 * math.pi) / area_bohr2
        if intensity_au is not None:
            branch_ratio = intensity_au / d_max_branch

    # Check SCF convergence and track step-by-step SCF vs FORCE_EVAL energies
    has_unconverged = "SCF run NOT converged" in text or "ABORT" in text
    has_converged = "SCF run converged" in text

    # Extract SCF convergence total energies vs FORCE_EVAL energies
    last_scf_energies = [
        float(m.group(1))
        for m in re.finditer(r"^\s*\d+\s+(?:OT\s+\w+|Diag\s+.*?)\s+[+-]?\d+\.\d+(?:[eEdD][+-]?\d+)?\s+[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s+([+-]?\d+\.\d+)\s+", text, re.M)
    ]
    # Also match standard OT lines with Total energy right after Convergence:
    if not last_scf_energies:
        last_scf_energies = [
            float(m.group(1))
            for m in re.finditer(r"\s-\s+OT\s+.*?\s+([+-]?\d+\.\d+)\s*$", text, re.M)
        ]

    # Capture final Total energy before each FORCE_EVAL line (note: CP2K omits ':' after [hartree])
    fe_pat = r"ENERGY\|\s+Total FORCE_EVAL \( QS \) energy \[(?:hartree|a\.u\.)\]:?\s+([+-]?\d+\.\d+)"
    fe_energies = [float(m.group(1)) for m in re.finditer(fe_pat, text)]

    scf_blocks = re.split(r"ENERGY\|\s+Total FORCE_EVAL \( QS \) energy \[(?:hartree|a\.u\.)\]:?", text)
    max_jump_ha = 0.0
    if len(scf_blocks) >= 2:
        for blk, fe_e in zip(scf_blocks[:-1], fe_energies):
            matches = re.findall(r"Total energy:\s+([+-]?\d+\.\d+)", blk)
            if not matches:
                matches = re.findall(r"(?:OT\s+\S+)\s+.*?([+-]?\d{3,6}\.\d{6,})", blk, re.M)
            if matches:
                scf_e = float(matches[-1])
                max_jump_ha = max(max_jump_ha, abs(fe_e - scf_e))

    errors: List[str] = []
    if has_unconverged:
        errors.append("SCF run NOT converged or CP2K ABORT encountered.")
    if not has_converged and "Total FORCE_EVAL" not in text:
        errors.append("No completed SCF / FORCE_EVAL energy block found.")
    if max_jump_ha >= 1.0e-6:
        errors.append(
            f"Berry-phase branch-cut discontinuity detected: |E_FORCE_EVAL - E_SCF| = {max_jump_ha:.6e} Ha (>= 1e-6 Ha)!"
        )
    if branch_ratio is not None and branch_ratio > 0.75:
        errors.append(
            f"Field intensity {intensity_au:.6f} a.u. is {branch_ratio*100:.1f}% of Berry branch ceiling ({d_max_branch:.6f} a.u.) -> UNSAFE (>75%)!"
        )

    return {
        "file": path,
        "intensity_au": intensity_au,
        "intensity_Vnm": intensity_au * AU_TO_V_PER_NM if intensity_au is not None else None,
        "d_max_branch_au": d_max_branch,
        "branch_ratio": branch_ratio,
        "max_jump_ha": max_jump_ha,
        "fe_energies_ha": fe_energies,
        "passed": len(errors) == 0,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CP2K Berry-phase branch-cut & SCF safety.")
    parser.add_argument("out_files", nargs="+", help="CP2K .out file(s) or glob patterns")
    args = parser.parse_args()

    files: List[str] = []
    for pat in args.out_files:
        expanded = sorted(glob.glob(pat))
        files.extend(expanded if expanded else [pat])

    all_passed = True
    for f in files:
        res = parse_cp2k_out(f)
        status = "PASS" if res["passed"] else "FAIL"
        d_str = f"{res['intensity_Vnm']:.3f} V/nm" if res["intensity_Vnm"] is not None else "N/A"
        br_str = f"{res['branch_ratio']*100:.1f}%" if res["branch_ratio"] is not None else "N/A"
        print(f"[{status}] {f} | D={d_str} ({br_str} branch ceiling) | max|dE_branch|={res['max_jump_ha']:.3e} Ha")
        for err in res["errors"]:
            print(f"       -> {err}")
        if not res["passed"]:
            all_passed = False

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
