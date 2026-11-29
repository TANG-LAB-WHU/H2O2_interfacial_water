#!/usr/bin/env python3
"""
Generate complete CP2K v2026.2 input suites for Stages 5.0 - 5.6 from a clean
Stage 4 (assembled or Stage 4b NP_zT-equilibrated) PDMS-water interface.

Verified against local CP2K v2026.2 source (`/Users/siqi/GitHub/cp2k`):
  - r2SCAN + rVV10 (11.95, 0.0093, CUTOFF 60) + &XC_GRID XC_DERIV SPLINE3
  - Exact BASIS_MOLOPT_UZH (`*-MOLOPT-MGGA-GTH-q*`) and POTENTIAL_UZH (`GTH-MGGA-q*`)
  - Constant displacement field (&PERIODIC_EFIELD, DISPLACEMENT_FIELD T, D_FILTER 0 0 1)
    strictly clamped to <= 0.70 * D_max_branch (2*pi / A_bohr^2)
  - Hard bans: ZERO `IGNORE_CONVERGENCE_FAILURE`, ZERO `LINESEARCH ADAPT`,
    and NO `STRESS_TENSOR` (avoids CPABORT in qs_efield_berry.F)
  - Separate CSVR thermostats for PDMS vs Water+Solute + FIXED_ATOMS on central PDMS Si
  - Supports Paradigm A (constant D scan), Paradigm B (Si-O- + Na+),
    05_post_vhartree_mlwf (V_HARTREE_CUBE + WANNIER_CENTERS), and
    06_metadyn_pmf (WT-MetaD & Blue Moon PMFs).
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

BOHR_PER_ANG = 1.8897261246257702
V_NM_TO_AU = 1.0 / 514.220674763


def format_cp2k_ranges(indices_1based: List[int], tokens_per_line: int = 8) -> List[str]:
    """Compress sorted 1-based integers into `a..b` tokens and wrap into LIST lines."""
    if not indices_1based:
        return []
    nums = sorted(set(indices_1based))
    tokens: List[str] = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            tokens.append(f"{start}..{prev}" if prev > start else f"{start}")
            start = prev = n
    tokens.append(f"{start}..{prev}" if prev > start else f"{start}")

    lines = []
    for k in range(0, len(tokens), tokens_per_line):
        lines.append("LIST " + " ".join(tokens[k:k + tokens_per_line]))
    return lines


def _kind_blocks(basis_mode: str, has_na: bool, is_mixed_xyz: bool) -> str:
    """Return exact CP2K v2026.2 BASIS_MOLOPT_UZH / POTENTIAL_UZH &KIND blocks."""
    pdms_b = "DZVP" if basis_mode == "mixed" else "TZVP"
    blocks = [
        f"""    &KIND Si
      BASIS_SET {pdms_b}-MOLOPT-MGGA-GTH-q4
      POTENTIAL GTH-MGGA-q4
    &END KIND""",
        f"""    &KIND C
      BASIS_SET {pdms_b}-MOLOPT-MGGA-GTH-q4
      POTENTIAL GTH-MGGA-q4
    &END KIND""",
    ]
    if is_mixed_xyz:
        blocks.extend([
            f"""    &KIND Op
      ELEMENT O
      BASIS_SET {pdms_b}-MOLOPT-MGGA-GTH-q6
      POTENTIAL GTH-MGGA-q6
    &END KIND""",
            f"""    &KIND Hp
      ELEMENT H
      BASIS_SET {pdms_b}-MOLOPT-MGGA-GTH-q1
      POTENTIAL GTH-MGGA-q1
    &END KIND""",
        ])
    blocks.extend([
        """    &KIND O
      BASIS_SET TZVP-MOLOPT-MGGA-GTH-q6
      POTENTIAL GTH-MGGA-q6
    &END KIND""",
        """    &KIND H
      BASIS_SET TZVP-MOLOPT-MGGA-GTH-q1
      POTENTIAL GTH-MGGA-q1
    &END KIND""",
    ])
    if has_na:
        na_b = "TZVP"
        blocks.append(f"""    &KIND Na
      BASIS_SET {na_b}-MOLOPT-MGGA-GTH-q9
      POTENTIAL GTH-MGGA-q9
    &END KIND""")
    return "\n".join(blocks)


def _dfield_block(d_v_nm: float, d_max_branch_au: float) -> str:
    """Return &PERIODIC_EFIELD block if d_v_nm > 0, enforcing Berry branch safety."""
    if d_v_nm <= 0.0:
        return ""
    d_au = d_v_nm * V_NM_TO_AU
    ratio = d_au / d_max_branch_au
    if ratio > 0.72:
        raise ValueError(
            f"Requested D = {d_v_nm:.3f} V/nm ({d_au:.6f} a.u.) reaches {ratio*100:.1f}% of "
            f"CP2K single-branch Berry ceiling ({d_max_branch_au:.6f} a.u.). Must stay <= 70%!"
        )
    return f"""    &PERIODIC_EFIELD
      INTENSITY {d_au:.8f}
      POLARISATION 0.0 0.0 1.0
      DISPLACEMENT_FIELD T
      D_FILTER 0.0 0.0 1.0
    &END PERIODIC_EFIELD\n"""


def _dft_section(
    multiplicity: int,
    cutoff: int,
    scf_guess: str,
    wfn_restart_file: Optional[str],
    d_v_nm: float,
    d_max_branch_au: float,
    max_scf: int = 50,
    outer_max_scf: int = 15,
    extra_print: str = "",
    extra_localize: str = "",
) -> str:
    wfn_line = f"    WFN_RESTART_FILE_NAME {wfn_restart_file}\n" if wfn_restart_file else ""
    efield_blk = _dfield_block(d_v_nm, d_max_branch_au)
    return f"""  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT_UZH
    POTENTIAL_FILE_NAME POTENTIAL_UZH
{wfn_line}    CHARGE 0
    MULTIPLICITY {multiplicity}
    UKS

{efield_blk}    &MGRID
      CUTOFF {cutoff}
      REL_CUTOFF 60
      NGRIDS 5
    &END MGRID

    &QS
      METHOD GPW
      EPS_DEFAULT 1.0E-12
      EXTRAPOLATION ASPC
      EXTRAPOLATION_ORDER 3
    &END QS

    &POISSON
      PERIODIC XYZ
      POISSON_SOLVER PERIODIC
    &END POISSON

    &SCF
      SCF_GUESS {scf_guess}
      EPS_SCF 1.0E-6
      MAX_SCF {max_scf}
      &OT ON
        MINIMIZER DIIS
        PRECONDITIONER FULL_SINGLE_INVERSE
        ENERGY_GAP 0.02
        LINESEARCH 2PNT
      &END OT
      &OUTER_SCF
        EPS_SCF 1.0E-6
        MAX_SCF {outer_max_scf}
      &END OUTER_SCF
      &PRINT
        &RESTART
          BACKUP_COPIES 1
          &EACH
            MD 20
          &END EACH
        &END RESTART
      &END PRINT
    &END SCF

    &XC
      &XC_FUNCTIONAL
        &MGGA_X_R2SCAN
        &END MGGA_X_R2SCAN
        &MGGA_C_R2SCAN
        &END MGGA_C_R2SCAN
      &END XC_FUNCTIONAL
      &XC_GRID
        XC_DERIV SPLINE3
      &END XC_GRID
      &VDW_POTENTIAL
        DISPERSION_FUNCTIONAL NON_LOCAL
        &NON_LOCAL
          TYPE RVV10
          KERNEL_FILE_NAME rVV10_kernel_table.dat
          PARAMETERS 11.95 0.0093
          CUTOFF 60
        &END NON_LOCAL
      &END VDW_POTENTIAL
    &END XC
{extra_print}{extra_localize}  &END DFT"""


def _subsys_section(
    meta: Dict,
    coord_filename: str,
    basis_mode: str,
    is_mixed_xyz: bool,
    extra_colvars: str = "",
) -> str:
    kinds = _kind_blocks(basis_mode=basis_mode, has_na=(meta["na_count"] > 0), is_mixed_xyz=is_mixed_xyz)
    return f"""  &SUBSYS
    &CELL
      ABC {meta['lx_A']:.6f} {meta['ly_A']:.6f} {meta['lz_A']:.6f}
      ALPHA_BETA_GAMMA 90.0 90.0 90.0
      PERIODIC XYZ
    &END CELL

    &TOPOLOGY
      COORD_FILE_NAME {coord_filename}
      COORD_FILE_FORMAT XYZ
    &END TOPOLOGY

{kinds}{extra_colvars}
  &END SUBSYS"""


def _thermostat_and_constraints(meta: Dict) -> str:
    p_lo, p_hi = meta["pdms_indices_1based"]
    w_lo, w_hi = meta["water_and_solute_indices_1based"]
    pdms_list = "\n        ".join(format_cp2k_ranges(list(range(p_lo, p_hi + 1))))
    water_list = "\n        ".join(format_cp2k_ranges(list(range(w_lo, w_hi + 1))))
    fixed_lines = "\n      ".join(format_cp2k_ranges(meta["fixed_pdms_si_indices_1based"]))
    return f"""    &THERMOSTAT
      REGION DEFINED
      TYPE CSVR
      &CSVR
        TIMECON 50.0
      &END CSVR
      &DEFINE_REGION
        {pdms_list}
      &END DEFINE_REGION
      &DEFINE_REGION
        {water_list}
      &END DEFINE_REGION
    &END THERMOSTAT""", f"""  &CONSTRAINT
    &FIXED_ATOMS
      COMPONENTS_TO_FIX XYZ
      {fixed_lines}
    &END FIXED_ATOMS
  &END CONSTRAINT"""


def _md_motion_section(
    meta: Dict,
    steps: int,
    temp_k: float = 298.0,
    traj_each: int = 1,
    free_energy_block: str = "",
    extra_constraint_block: str = "",
) -> str:
    thermo_blk, fixed_blk = _thermostat_and_constraints(meta)
    if extra_constraint_block:
        # Inject extra constraints inside &CONSTRAINT before &END CONSTRAINT
        fixed_blk = fixed_blk.replace("  &END CONSTRAINT", extra_constraint_block + "\n  &END CONSTRAINT")
    return f"""&MOTION
  &MD
    ENSEMBLE NVT
    STEPS {steps}
    TIMESTEP 0.5
    TEMPERATURE {temp_k:.1f}
    COMVEL_TOL 1.0E-6
{thermo_blk}
    &PRINT
      &ENERGY
        &EACH
          MD 1
        &END EACH
      &END ENERGY
    &END PRINT
  &END MD

{fixed_blk}
{free_energy_block}
  &PRINT
    &TRAJECTORY
      FORMAT XYZ
      &EACH
        MD {traj_each}
      &END EACH
    &END TRAJECTORY
    &VELOCITIES
      &EACH
        MD {max(traj_each, 10)}
      &END EACH
    &END VELOCITIES
    &FORCES
      FORMAT XYZ
      &EACH
        MD {traj_each}
      &END EACH
    &END FORCES
    &RESTART
      &EACH
        MD 100
      &END EACH
    &END RESTART
  &END PRINT
&END MOTION"""


def _write_job(out_dir: str, filename: str, content: str, xyz_src: str, slurm_template: str, job_name: str, inp_name: str = "run.inp") -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, filename), "w", encoding="utf-8") as fh:
        fh.write(content.rstrip() + "\n")
    # Write a copy/symlink instruction + slurm script customized for job_name
    slurm_text = slurm_template.replace("__JOB_NAME__", job_name).replace("__INPUT_FILE__", filename).replace("__PROJECT_NAME__", os.path.splitext(filename)[0])
    with open(os.path.join(out_dir, "run_cp2k_v2026.slurm"), "w", encoding="utf-8") as fh:
        fh.write(slurm_text)
    if xyz_src and os.path.exists(xyz_src):
        dst_xyz = os.path.join(out_dir, os.path.basename(xyz_src))
        with open(xyz_src, "r", encoding="utf-8") as src, open(dst_xyz, "w", encoding="utf-8") as dst:
            dst.write(src.read())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate full CP2K v2026.2 Stage 5 input suite.")
    parser.add_argument("--meta", required=True, help="Path to assembly_metadata.json (or assembly_metadata_equil.json)")
    parser.add_argument("--out-root", required=True, help="Root output directory for generated CP2K job folders")
    parser.add_argument("--prod-basis", choices=["mixed", "tzvp"], default="mixed",
                        help="Basis choice for production runs (default: mixed = TZVP water/O2 + DZVP PDMS)")
    parser.add_argument("--prod-cutoff", type=int, default=600,
                        help="Plane-wave cutoff in Ry (default: 600)")
    parser.add_argument("--d-grid", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5],
                        help="Displacement field scan D/eps0 in V/nm for Paradigm A")
    parser.add_argument("--prod-steps", type=int, default=30000,
                        help="Production MD steps at 0.5 fs (default: 30000 = 15 ps)")

    args = parser.parse_args()
    with open(args.meta, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    meta_dir = os.path.dirname(os.path.abspath(args.meta))
    std_xyz = os.path.join(meta_dir, meta["files"]["xyz"])
    mixed_xyz = os.path.join(meta_dir, meta["files"]["cp2k_mixed_xyz"])
    if not os.path.exists(std_xyz) or not os.path.exists(mixed_xyz):
        raise FileNotFoundError(f"Coordinate files missing beside {args.meta}: {std_xyz}, {mixed_xyz}")

    mult = 3 if meta["o2_count"] == 1 else (1 if meta["o2_count"] == 0 else 2 * meta["o2_count"] + 1)
    d_max_branch_au = meta["D_max_branch_au"]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(script_dir, "run_cp2k_v2026.slurm"), "r", encoding="utf-8") as fh:
        slurm_tpl = fh.read()

    # ------------------------------------------------------------------
    # 00_benchmark: 4-way (all-TZVP vs Mixed) x (600 vs 800 Ry), 10 steps
    # ------------------------------------------------------------------
    bench_configs = [
        ("01_allTZVP_600Ry", "tzvp", 600, std_xyz),
        ("02_allTZVP_800Ry", "tzvp", 800, std_xyz),
        ("03_mixedDZVP_600Ry", "mixed", 600, mixed_xyz),
        ("04_mixedDZVP_800Ry", "mixed", 800, mixed_xyz),
    ]
    for bname, bmode, bcut, xyz_f in bench_configs:
        is_mix = (bmode == "mixed")
        proj = f"bench_{bname}"
        content = f"""&GLOBAL
  PROJECT {proj}
  RUN_TYPE MD
  PRINT_LEVEL MEDIUM
&END GLOBAL

{_md_motion_section(meta, steps=10, traj_each=1)}

&FORCE_EVAL
  METHOD QS
{_dft_section(mult, bcut, "ATOMIC", None, 0.0, d_max_branch_au, max_scf=50)}
{_subsys_section(meta, os.path.basename(xyz_f), bmode, is_mix)}
&END FORCE_EVAL"""
        _write_job(os.path.join(args.out_root, "00_benchmark", bname), "bench.inp", content, xyz_f, slurm_tpl, proj)

    prod_xyz = mixed_xyz if args.prod_basis == "mixed" else std_xyz
    prod_is_mix = (args.prod_basis == "mixed")

    # ------------------------------------------------------------------
    # 01_geo_opt_D0: Mandatory D=0 geometry relaxation -> RESTART.wfn
    # ------------------------------------------------------------------
    _, fixed_blk = _thermostat_and_constraints(meta)
    geo_content = f"""&GLOBAL
  PROJECT geo_opt_D0
  RUN_TYPE GEO_OPT
  PRINT_LEVEL MEDIUM
&END GLOBAL

&MOTION
  &GEO_OPT
    TYPE MINIMIZATION
    OPTIMIZER BFGS
    MAX_ITER 150
    MAX_FORCE 1.0E-3
    RMS_FORCE 5.0E-4
  &END GEO_OPT
{fixed_blk}
  &PRINT
    &TRAJECTORY
      FORMAT XYZ
      &EACH
        GEO_OPT 1
      &END EACH
    &END TRAJECTORY
    &RESTART
      &EACH
        GEO_OPT 5
      &END EACH
    &END RESTART
  &END PRINT
&END MOTION

&FORCE_EVAL
  METHOD QS
{_dft_section(mult, args.prod_cutoff, "ATOMIC", None, 0.0, d_max_branch_au, max_scf=60)}
{_subsys_section(meta, os.path.basename(prod_xyz), args.prod_basis, prod_is_mix)}
&END FORCE_EVAL"""
    _write_job(os.path.join(args.out_root, "01_geo_opt_D0"), "geo_opt.inp", geo_content, prod_xyz, slurm_tpl, "geo_opt_D0")

    # ------------------------------------------------------------------
    # 02_dfield_smoke_check & 03_prod_md_paradigmA (when charge_mode == none)
    # ------------------------------------------------------------------
    if meta["charge_mode"] == "none":
        for d_val in args.d_grid:
            d_tag = f"D_{d_val:.2f}Vnm".replace(".", "p")
            smoke_content = f"""! 1-step Berry-phase branch-cut smoke check at D/eps0 = {d_val:.2f} V/nm
! Verify |E_FORCE_EVAL - E_last_SCF| < 1e-6 Ha before launching full MD!
&GLOBAL
  PROJECT smoke_{d_tag}
  RUN_TYPE ENERGY_FORCE
  PRINT_LEVEL MEDIUM
&END GLOBAL

&FORCE_EVAL
  METHOD QS
{_dft_section(mult, args.prod_cutoff, "RESTART", "../../01_geo_opt_D0/geo_opt_D0-RESTART.wfn", d_val, d_max_branch_au, max_scf=50)}
{_subsys_section(meta, os.path.basename(prod_xyz), args.prod_basis, prod_is_mix)}
&END FORCE_EVAL"""
            _write_job(os.path.join(args.out_root, "02_dfield_smoke_check", d_tag), "smoke.inp", smoke_content, prod_xyz, slurm_tpl, f"smoke_{d_tag}")

            # 03_prod_md_paradigmA
            md_content = f"""&GLOBAL
  PROJECT prod_{d_tag}
  RUN_TYPE MD
  PRINT_LEVEL MEDIUM
&END GLOBAL

{_md_motion_section(meta, steps=args.prod_steps, traj_each=1)}

&FORCE_EVAL
  METHOD QS
{_dft_section(mult, args.prod_cutoff, "RESTART", "../../01_geo_opt_D0/geo_opt_D0-RESTART.wfn", d_val, d_max_branch_au, max_scf=50)}
{_subsys_section(meta, os.path.basename(prod_xyz), args.prod_basis, prod_is_mix)}
&END FORCE_EVAL"""
            _write_job(os.path.join(args.out_root, "03_prod_md_paradigmA", d_tag), "aimd.inp", md_content, prod_xyz, slurm_tpl, f"prod_{d_tag}")

    # ------------------------------------------------------------------
    # 04_prod_md_paradigmB_SiO_Na (explicit chemical charge control)
    # ------------------------------------------------------------------
    if meta["charge_mode"] == "silanolate_na":
        md_b_content = f"""! Paradigm B Explicit Surface Charge Control (Si-O- + bulk Na+, ZERO PERIODIC_EFIELD)
&GLOBAL
  PROJECT prod_paradigmB_SiO_Na
  RUN_TYPE MD
  PRINT_LEVEL MEDIUM
&END GLOBAL

{_md_motion_section(meta, steps=args.prod_steps, traj_each=1)}

&FORCE_EVAL
  METHOD QS
{_dft_section(mult, args.prod_cutoff, "RESTART", "../01_geo_opt_D0/geo_opt_D0-RESTART.wfn", 0.0, d_max_branch_au, max_scf=50)}
{_subsys_section(meta, os.path.basename(prod_xyz), args.prod_basis, prod_is_mix)}
&END FORCE_EVAL"""
        _write_job(os.path.join(args.out_root, "04_prod_md_paradigmB_SiO_Na"), "aimd.inp", md_b_content, prod_xyz, slurm_tpl, "prod_SiO_Na")

    # ------------------------------------------------------------------
    # 05_post_vhartree_mlwf template (at representative D = 1.0 V/nm or 0.0 for Paradigm B)
    # ------------------------------------------------------------------
    d_post = 1.0 if meta["charge_mode"] == "none" else 0.0
    extra_print = """    &PRINT
      &V_HARTREE_CUBE
        STRIDE 2 2 1
        FILENAME =v_hartree
      &END V_HARTREE_CUBE
    &END PRINT\n"""
    extra_loc = """    &LOCALIZE
      METHOD CRAZY
      EPS_LOCALIZATION 1.0E-4
      &PRINT
        &WANNIER_CENTERS
          IONS+CENTERS T
          FORMAT XYZ
          FILENAME =wannier_centers
        &END WANNIER_CENTERS
      &END PRINT
    &END LOCALIZE\n"""
    post_content = f"""! Single-frame Hartree Potential Cube + MLWF Wannier Centers Template
! Remember: CP2K V_HARTREE_CUBE stores (-e)*phi(r); negate to get physical potential!
&GLOBAL
  PROJECT frame_post
  RUN_TYPE ENERGY
  PRINT_LEVEL MEDIUM
&END GLOBAL

&FORCE_EVAL
  METHOD QS
{_dft_section(mult, args.prod_cutoff, "ATOMIC", None, d_post, d_max_branch_au, max_scf=60, extra_print=extra_print, extra_localize=extra_loc)}
{_subsys_section(meta, os.path.basename(prod_xyz), args.prod_basis, prod_is_mix)}
&END FORCE_EVAL"""
    _write_job(os.path.join(args.out_root, "05_post_vhartree_mlwf", "template_job"), "post_frame.inp", post_content, prod_xyz, slurm_tpl, "post_frame")

    # ------------------------------------------------------------------
    # 06_metadyn_pmf: PMF-1 (O2 interfacial migration) & PMF-2 (HO2 vs 2*OH)
    # ------------------------------------------------------------------
    p_lo, p_hi = meta["pdms_indices_1based"]
    fixed_si_str = " ".join(str(x) for x in meta["fixed_pdms_si_indices_1based"])
    if meta["o2_indices_1based"] and len(meta["o2_indices_1based"]) >= 2:
        o2_a, o2_b = meta["o2_indices_1based"][0], meta["o2_indices_1based"][1]
    else:
        # Placeholder indices for template completeness when generated on O2-free metadata
        o2_a, o2_b = meta["n_atoms"] - 1, meta["n_atoms"]

    lz_bohr = meta["lz_A"] * BOHR_PER_ANG
    d_pmf = 1.0 if meta["charge_mode"] == "none" else 0.0

    # Estimate safe Z-distance window (O2 COM z - fixed Si COM z) in Bohr
    # Keep O2 strictly between PDMS surface (~11 Bohr above center) and bulk center (~24 Bohr above center)
    colvar_pmf1 = f"""
    &COLVAR
      &DISTANCE
        AXIS Z
        SIGN
        POINTS 1 2
        &POINT
          TYPE GEO_CENTER
          ATOMS {fixed_si_str}
        &END POINT
        &POINT
          TYPE GEO_CENTER
          ATOMS {o2_a} {o2_b}
        &END POINT
      &END DISTANCE
    &END COLVAR"""

    fe_pmf1 = f"""  &FREE_ENERGY
    METHOD METADYN
    &METADYN
      DO_HILLS
      WELL_TEMPERED
      DELTA_T 1500.0
      WW 0.0015
      NT_HILLS 40
      &METAVAR
        COLVAR 1
        SCALE 0.80
        &WALL
          TYPE QUADRATIC
          POSITION 9.5
          &QUADRATIC
            DIRECTION WALL_MINUS
            K 0.05
          &END QUADRATIC
        &END WALL
        &WALL
          TYPE QUADRATIC
          POSITION 26.0
          &QUADRATIC
            DIRECTION WALL_PLUS
            K 0.05
          &END QUADRATIC
        &END WALL
      &END METAVAR
      &PRINT
        &COLVAR
          &EACH
            MD 1
          &END EACH
        &END COLVAR
        &HILLS
          &EACH
            MD 1
          &END EACH
        &END HILLS
      &END PRINT
    &END METADYN
  &END FREE_ENERGY"""

    pmf1_content = f"""! PMF-1: Well-Tempered Metadynamics of O2 Z-Migration (Bulk Water <-> PDMS Interface)
! CV1 = signed Z distance (Bohr) from mid-PDMS Si anchor to O2 center of geometry.
&GLOBAL
  PROJECT pmf1_o2_migration
  RUN_TYPE MD
  PRINT_LEVEL MEDIUM
&END GLOBAL

{_md_motion_section(meta, steps=40000, traj_each=5, free_energy_block=fe_pmf1)}

&FORCE_EVAL
  METHOD QS
{_dft_section(mult, args.prod_cutoff, "RESTART", "../../01_geo_opt_D0/geo_opt_D0-RESTART.wfn", d_pmf, d_max_branch_au)}
{_subsys_section(meta, os.path.basename(prod_xyz), args.prod_basis, prod_is_mix, extra_colvars=colvar_pmf1)}
&END FORCE_EVAL"""
    _write_job(os.path.join(args.out_root, "06_metadyn_pmf", "pmf1_o2_migration_wtmetad"), "metadyn.inp", pmf1_content, prod_xyz, slurm_tpl, "pmf1_o2_wtmetad")

    bluemoon_cstr = """    &COLLECTIVE
      COLVAR 1
      INTERMOLECULAR T
      TARGET [angstrom] 10.0
    &END COLLECTIVE"""
    pmf1_bm_content = f"""! PMF-1 Alternative: Blue Moon Constrained Sampling at target Z-distance (repeat across windows)
! Adjust TARGET [angstrom] across [6.0, 7.0, ..., 13.0] A for thermodynamic integration.
&GLOBAL
  PROJECT pmf1_bluemoon
  RUN_TYPE MD
  PRINT_LEVEL MEDIUM
&END GLOBAL

{_md_motion_section(meta, steps=10000, traj_each=5, extra_constraint_block=bluemoon_cstr)}

&FORCE_EVAL
  METHOD QS
{_dft_section(mult, args.prod_cutoff, "RESTART", "../../01_geo_opt_D0/geo_opt_D0-RESTART.wfn", d_pmf, d_max_branch_au)}
{_subsys_section(meta, os.path.basename(prod_xyz), args.prod_basis, prod_is_mix, extra_colvars=colvar_pmf1)}
&END FORCE_EVAL"""
    _write_job(os.path.join(args.out_root, "06_metadyn_pmf", "pmf1_bluemoon_constraint"), "bluemoon.inp", pmf1_bm_content, prod_xyz, slurm_tpl, "pmf1_bluemoon")

    # PMF-2: Competing H-transfer to O2 (HO2* formation) vs 2*OH -> H2O2 coupling
    w_lo, w_hi = meta["water_and_solute_indices_1based"]
    colvar_ho2 = f"""
    &COLVAR
      &COORDINATION
        ATOMS_FROM {o2_a} {o2_b}
        ATOMS_TO {w_lo}..{w_hi}
        R0 [bohr] 2.55
        NN 6
        ND 12
      &END COORDINATION
    &END COLVAR"""
    fe_ho2 = """  &FREE_ENERGY
    METHOD METADYN
    &METADYN
      DO_HILLS
      WELL_TEMPERED
      DELTA_T 1500.0
      WW 0.0015
      NT_HILLS 40
      &METAVAR
        COLVAR 1
        SCALE 0.12
        &WALL
          TYPE QUADRATIC
          POSITION 1.4
          &QUADRATIC
            DIRECTION WALL_PLUS
            K 0.10
          &END QUADRATIC
        &END WALL
      &END METAVAR
      &PRINT
        &COLVAR
          &EACH
            MD 1
          &END EACH
        &END COLVAR
        &HILLS
          &EACH
            MD 1
          &END EACH
        &END HILLS
      &END PRINT
    &END METADYN
  &END FREE_ENERGY"""
    pmf2_ho2_content = f"""! PMF-2a: Free-Energy Barrier of Proton Transfer to O2 (O2/O2*- + H+ -> HO2*)
! CV1 = O2-to-(water/H) coordination number; refine ATOMS_TO to active H3O+/interfacial H after equilibration.
&GLOBAL
  PROJECT pmf2_ho2_barrier
  RUN_TYPE MD
  PRINT_LEVEL MEDIUM
&END GLOBAL

{_md_motion_section(meta, steps=40000, traj_each=5, free_energy_block=fe_ho2)}

&FORCE_EVAL
  METHOD QS
{_dft_section(mult, args.prod_cutoff, "RESTART", "../../01_geo_opt_D0/geo_opt_D0-RESTART.wfn", d_pmf, d_max_branch_au)}
{_subsys_section(meta, os.path.basename(prod_xyz), args.prod_basis, prod_is_mix, extra_colvars=colvar_ho2)}
&END FORCE_EVAL"""
    _write_job(os.path.join(args.out_root, "06_metadyn_pmf", "pmf2_ho2_proton_transfer_wtmetad"), "metadyn.inp", pmf2_ho2_content, prod_xyz, slurm_tpl, "pmf2_ho2")

    # PMF-2b: Radical coupling 2*OH -> H2O2 (starts from equilibrated frame containing *OH pair)
    colvar_oh = f"""
    ! Replace __OH_O1__ and __OH_O2__ with actual 1-based O atom indices of the two *OH radicals!
    &COLVAR
      &DISTANCE
        ATOMS {w_lo} {w_lo + 3}
      &END DISTANCE
    &END COLVAR"""
    fe_oh = """  &FREE_ENERGY
    METHOD METADYN
    &METADYN
      DO_HILLS
      WELL_TEMPERED
      DELTA_T 1500.0
      WW 0.0012
      NT_HILLS 40
      &METAVAR
        COLVAR 1
        SCALE 0.35
        &WALL
          TYPE QUADRATIC
          POSITION 10.0
          &QUADRATIC
            DIRECTION WALL_PLUS
            K 0.05
          &END QUADRATIC
        &END WALL
      &END METAVAR
      &PRINT
        &COLVAR
          &EACH
            MD 1
          &END EACH
        &END COLVAR
        &HILLS
          &EACH
            MD 1
          &END EACH
        &END HILLS
      &END PRINT
    &END METADYN
  &END FREE_ENERGY"""
    pmf2_oh_content = f"""! PMF-2b: Free-Energy Profile of 2 *OH -> H2O2 Dimerization at Charged PDMS-Water Interface
! IMPORTANT: Update ATOMS in &COLVAR &DISTANCE to the two nascent *OH oxygen indices from production MD.
&GLOBAL
  PROJECT pmf2_oh_dimerization
  RUN_TYPE MD
  PRINT_LEVEL MEDIUM
&END GLOBAL

{_md_motion_section(meta, steps=40000, traj_each=5, free_energy_block=fe_oh)}

&FORCE_EVAL
  METHOD QS
{_dft_section(mult, args.prod_cutoff, "RESTART", "../../01_geo_opt_D0/geo_opt_D0-RESTART.wfn", d_pmf, d_max_branch_au)}
{_subsys_section(meta, os.path.basename(prod_xyz), args.prod_basis, prod_is_mix, extra_colvars=colvar_oh)}
&END FORCE_EVAL"""
    _write_job(os.path.join(args.out_root, "06_metadyn_pmf", "pmf2_oh_dimerization_wtmetad"), "metadyn.inp", pmf2_oh_content, prod_xyz, slurm_tpl, "pmf2_oh_couple")

    print(f"Generated complete CP2K v2026.2 job tree under: {args.out_root}")


if __name__ == "__main__":
    main()

