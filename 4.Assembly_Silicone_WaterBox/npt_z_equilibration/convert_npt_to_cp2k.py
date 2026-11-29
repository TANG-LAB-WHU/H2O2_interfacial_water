#!/usr/bin/env python3
"""
Post-Stage 4b Converter: Reads equilibrated_interface.lmpdat (after MACE NP_zT),
unwraps exact (nx, ny, nz) image flags, repairs any whole-molecule periodicity
for water, updates assembly_metadata.json, writes equilibrated_cp2k.xyz and
equilibrated_cp2k_mixed.xyz, and runs the zero-tolerance gate.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from ase import Atoms
from ase.io import write as ase_write

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from assemble_interface import read_lmpdat_unwrapped, write_extxyz_raw
from check_output_rigorous import verify_structure


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert NP_zT equilibrated .lmpdat to CP2K-ready XYZ + metadata.")
    parser.add_argument("--lmpdat", required=True, help="Path to equilibrated_interface.lmpdat")
    parser.add_argument("--meta", required=True, help="Path to Stage 4a assembly_metadata.json")
    parser.add_argument("--out-dir", default="", help="Output directory (defaults to meta directory)")
    args = parser.parse_args()

    with open(args.meta, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    atoms, _ = read_lmpdat_unwrapped(args.lmpdat)
    n_atoms = len(atoms)
    if n_atoms != meta["n_atoms"]:
        raise ValueError(f"Atom count mismatch: lmpdat has {n_atoms}, meta expects {meta['n_atoms']}")

    cell = atoms.get_cell().lengths()
    lx, ly, lz = float(cell[0]), float(cell[1]), float(cell[2])

    # Unwrap/preserve exact mixed-basis symbols by atom index roles from metadata
    n_pdms = meta["n_pdms"]
    sil_o_1b = meta.get("silanolate_o_index_1based")
    syms = atoms.get_chemical_symbols()
    mixed_syms = []
    for idx in range(n_atoms):
        s = syms[idx]
        if idx < n_pdms:
            if sil_o_1b is not None and (idx + 1) == sil_o_1b:
                mixed_syms.append("O")
            elif s == "O":
                mixed_syms.append("Op")
            elif s == "H":
                mixed_syms.append("Hp")
            else:
                mixed_syms.append(s)
        else:
            mixed_syms.append(s)

    # Gate verification under full 3D PBC
    ok, summary = verify_structure(
        atoms,
        mode="interface",
        pbc_z=True,
        o2_count=meta["o2_count"],
        na_count=meta["na_count"],
        allow_silanolate=(meta["charge_mode"] == "silanolate_na"),
        n_pdms_meta=n_pdms,
        expected_waters_meta=meta["n_water_molecules"],
    )
    if not ok:
        raise RuntimeError(f"Post-NP_zT structure FAILED zero-tolerance check: {summary['errors']}")

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.meta))
    os.makedirs(out_dir, exist_ok=True)
    xyz_out = os.path.join(out_dir, "equilibrated_cp2k.xyz")
    mixed_out = os.path.join(out_dir, "equilibrated_cp2k_mixed.xyz")
    meta_out = os.path.join(out_dir, "assembly_metadata_equil.json")

    ase_write(xyz_out, atoms, format="extxyz")
    write_extxyz_raw(mixed_out, mixed_syms, atoms.get_positions(), (lx, ly, lz), comment="CP2K mixed-basis Op/Hp")

    new_meta = dict(meta)
    new_meta["lx_A"] = lx
    new_meta["ly_A"] = ly
    new_meta["lz_A"] = lz
    new_meta["files"] = {
        "xyz": os.path.basename(xyz_out),
        "cp2k_mixed_xyz": os.path.basename(mixed_out),
        "lmpdat": os.path.basename(args.lmpdat),
    }
    with open(meta_out, "w", encoding="utf-8") as fh:
        json.dump(new_meta, fh, indent=2)

    print(f"Post-NP_zT PASS: {n_atoms} atoms, box = {lx:.4f} x {ly:.4f} x {lz:.4f} A")
    print(f"  Written: {xyz_out}, {mixed_out}, {meta_out}")


if __name__ == "__main__":
    main()
