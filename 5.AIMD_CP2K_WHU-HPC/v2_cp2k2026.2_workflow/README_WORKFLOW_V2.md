# Complete v2 Rebuilt Modeling & CP2K v2026.2 Workflow (Stages 1–5)

This directory contains the rebuilt **CP2K v2026.2** input generator, Berry-phase branch-cut safety verifier, benchmark analyzer, offline `V_HARTREE_CUBE` / MLWF post-processing drivers, and WHU-HPC Slurm scripts.

## Physical & Numerical Fixes Over Deprecated v1
1. **Rigorous Solid Silicone Elastomer Model**: Stage 1 generates infinite $y$-periodic `-[SiMe2-O]6-` chains (0 end-groups, `Ly = 16.066 A`), and Stage 2b crosslinks all 9 chains into a single spanning 3D `Si-CH2-CH2-Si` elastomer network (`n_components: 9 -> 1`, verified by `--min-crosslinks 8`).
2. **Non-Reactive 2D Slab Densification + Polymatic Curing (Stage 2)**: Class I OPLS-AA / siloxane FF under `boundary p p f` + `pppm slab 3.0`, 3-stage Polymatic post-cure relaxation, followed by gentle `300 K` `MACE-MH-1` (`5 ps`). Zero dehydrogenation (`det_H == 0, H2 == 0`) and zero bonds crossing `z`.
3. **Bulk-Decoupled Water + Zero-Vacuum Capacitor Stack (Stages 3–4)**: `~16.4 A` water layer (`180 H2O`), mandatory `.lmpdat` image-flag unwrapping, symmetric `z_gap = 2.0 A` with `vacuum_gap = 0.0`, followed by Stage 4b `MACE-MH-1 NP_zT` (`1 bar`, `300 K`) to converge liquid density before DFT.
4. **CP2K v2026.2 Constant-Displacement Field & Branch Safety**:
   - Strictly `D_FILTER 0.0 0.0 1.0`, `D/eps0 in [0.0, 1.5] V/nm` (`<= 70%` of $D_{\max,\text{branch}} = 2\pi / A_{\text{bohr}^2}$).
   - Mandatory `D=0` `GEO_OPT` -> `SCF_GUESS RESTART` -> 1-step `02_dfield_smoke_check` verified by `verify_berry_branch_safety.py`.
   - Zero `STRESS_TENSOR` (avoids Berry-phase `CPABORT`), zero `IGNORE_CONVERGENCE_FAILURE`, zero `LINESEARCH ADAPT`, using `DIIS` + `FULL_SINGLE_INVERSE` + `&XC_GRID XC_DERIV SPLINE3`.

---

## Step-by-Step SOP

### Stage 1 -> Stage 2 (RTX 5090 Workstation)
```bash
cd ../../2.Prerelax_Silicone_slab/v2_2d_slab_densification
bash run_stage2_v2.sh
```

### Stage 3 (Build & MACE Relax Water Box inside Docker)
```bash
cd ../../3.Prerelax_MatchingWater_Box
bash run_stage3_v2.sh
```

### Stage 4a + 4b (Assemble + MACE NP_zT)
```bash
cd ../../4.Assembly_Silicone_WaterBox
python assemble_interface.py \
  --pdms ../2.Prerelax_Silicone_slab/v2_2d_slab_densification/densified_pdms_v2.lmpdat \
  --water ../3.Prerelax_MatchingWater_Box/water_box_prerelaxation/water_box_relaxed_v2.lmpdat \
  --o2-mode interface --charge-mode none --output-dir prod_paradigmA_o2_interface

# Run Stage 4b NP_zT in npt_z_equilibration/ then convert back:
python npt_z_equilibration/convert_npt_to_cp2k.py \
  --lmpdat prod_paradigmA_o2_interface/equilibrated_interface.lmpdat \
  --meta prod_paradigmA_o2_interface/assembly_metadata.json
```

### Stage 5 (WHU-HPC CP2K v2026.2)
```bash
python generate_cp2k_v2026_inputs.py \
  --meta ../../4.Assembly_Silicone_WaterBox/prod_paradigmA_o2_interface/assembly_metadata_equil.json \
  --out-root jobs_paradigmA_o2_interface
```
On WHU-HPC:
1. Run `00_benchmark/*` (`10` steps each) -> `python analyze_benchmark.py --bench-dir jobs_paradigmA_o2_interface/00_benchmark`.
2. Run `01_geo_opt_D0`.
3. Run `02_dfield_smoke_check/*` -> **MUST pass** `python verify_berry_branch_safety.py jobs_paradigmA_o2_interface/02_dfield_smoke_check/*/*.out`.
4. Submit `03_prod_md_paradigmA/*` (`0.0, 0.5, 1.0, 1.5 V/nm`), `04_prod_md_paradigmB_SiO_Na`, `05_post_vhartree_mlwf`, and `06_metadyn_pmf`.

