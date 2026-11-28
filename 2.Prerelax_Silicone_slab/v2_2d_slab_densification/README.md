# Stage 2 (v2): 3D-Crosslinked Solid Silicone Elastomer Densification & MACE Refinement

## Rigorous Solid Silicone Elastomer Architecture
To rigorously model a **solid crosslinked silicone elastomer reactor** (rather than low-molecular-weight silicone oil or un-crosslinked chains), v2 builds:
1. **Stage 1 (`--topology periodic`)**: Infinite $y$-periodic `-[Si(CH3)2-O]6-` polymer chains (0 chain ends / 0 terminal end-caps; exact helical periodicity `Ly = 16.066 A`).
2. **Stage 2a (`lammps_pdms_class1_2d_melt_quench.inp`)**: Non-reactive Class I FF (`boundary p p f`, `pppm slab 3.0`, `ZTOP_TARGET = 26.5 A`) compresses the 9-chain slab to liquid PDMS density (`~0.99 g/cm^3`) with zero dehydrogenation and zero bonds crossing `z`.
3. **Stage 2b (`crosslink_densified_pdms.py` + `lammps_pdms_class1_post_cure_relax.inp`)**:
   - Kruskal spanning-tree bridge selector forms `8` inter-chain/inter-layer `Si-CH2-CH2-Si` bridges (`9` independent chains coalesce into `1` single covalently connected 3D elastomer network).
   - 3-stage Polymatic smooth bond contraction (`K=10/r0=2.80` -> `K=50/r0=2.00` -> `K=268/r0=1.529`) followed by `300 K` equilibration eliminates force spikes and steric clashes.
4. **Stage 2c (`lammps_pdms_mace_300k_refine.inp`)**: Gentle `300 K` `MACE-MH-1` (`5 ps`, `dt = 0.5 fs`) DFT-grade conformational polish.
5. **Zero-Tolerance Elastomer Gate**: Validated via `../../4.Assembly_Silicone_WaterBox/check_output_rigorous.py --mode pdms --min-crosslinks 8`.

## Run on RTX 5090 Workstation
```bash
bash run_stage2_v2.sh
```

All 7 steps (both Python preprocessing/validation and GPU LAMMPS steps) execute inside the Docker container, so no host Python or Conda packages are required (only Docker with NVIDIA GPU support). Both `mace_pretained_models/mace-mh-1.model` (raw checkpoint) and `mace_pretained_models/mace-mh-1.model_omol.pt` (LAMMPS MLIAP `--head omol` checkpoint) are bundled locally. If `mace-mh-1.model_omol.pt` is missing or deleted, `run_stage2_v2.sh` automatically regenerates it before Step `[6/7]` via `docker compose run --rm mace_model_conversion` (or you can invoke `docker compose run --rm mace_model_conversion` manually).
