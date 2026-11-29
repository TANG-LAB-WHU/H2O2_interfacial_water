# Stage 3 (v2): PDMS-Matched Bulk-Decoupled Water Box Generation & MACE Pre-Relaxation

## Role in the 5-Stage Pipeline
This directory generates a 3D-periodic liquid water box whose lateral dimensions ($L_x, L_y$) match the Stage 2 cured PDMS elastomer slab ([`densified_pdms_v2.lmpdat`](../2.Prerelax_Silicone_slab/v2_2d_slab_densification/densified_pdms_v2.lmpdat)) and pre-relaxation equilibrates its hydrogen-bond network at `298 K` with `MACE-MH-1 (omol)`.

- **Bulk-decoupled slab thickness**: Defaults to `180 H2O` (`540` atoms, `1.0 g/cm^3`), producing $L_z \approx 16.4\text{ \AA}$ on a `20.400 x 16.066 A^2` PDMS cross-section so opposite PDMS–water interfaces are separated by a bulk water core.
- **Zero-host-dependency container execution**: All Python generation/validation steps and GPU LAMMPS relaxation execute inside `mylammps_rtx5090:full_features_mlip_aimd_cuequ_imp`; only Docker with NVIDIA GPU support is required on the WSL2 workstation.
- **Exact image-flag preservation**: `water_box_relaxed_v2.lmpdat` preserves `(nx, ny, nz)` image flags so Stage 4 (`assemble_interface.py`) unwraps whole molecules with zero sheared bonds.

---

## Automated Pipeline Steps (`run_stage3_v2.sh`)
1. **`[1/4]` Water box builder (`water_box_building/build_water_box.py`)**: Reads `Lx, Ly` from `densified_pdms_v2.lmpdat` and places `180` randomly oriented TIP4P/2005-geometry `H2O` molecules with 3D-PBC clash rejection (`O...O >= 2.0 A`, target minimum pair `>= 1.50 A`) into `water_box_prerelaxation/water_box_v2.{lmpdat,xyz}`.
2. **`[2/4]` Pre-relaxation gate**: Validates stoichiometry, bond lengths, and steric clearance via `check_output_rigorous.py --mode water`.
3. **`[3/4]` MACE-MH-1 NVT pre-relaxation (`water_box_prerelaxation/lammps_water_mace_prerelax_v2.inp`)**: Conjugant-gradient minimization followed by `50,000` steps (`25 ps`, `dt = 0.5 fs`) of `298 K` NVT with `fix momentum` COM drift suppression (`-log log_stage3_water_mace.lammps`), writing `water_box_relaxed_v2.lmpdat` and `water_box_relaxed_v2.xyz`.
   - If `water_box_prerelaxation/mace_pretained_models/mace-mh-1.model_omol.pt` is missing, `run_stage3_v2.sh` automatically regenerates it from `mace-mh-1.model` via `docker compose ... run --rm mace_model_conversion` before starting LAMMPS.
4. **`[4/4]` Post-relaxation gate**: Validates the equilibrated `water_box_relaxed_v2.lmpdat` (`180` intact `H2O`, zero radicals/clashes).

---

## Run on RTX 5090 Workstation (WSL2 Ubuntu)
After completing Stage 2 (`densified_pdms_v2.lmpdat` exists):
```bash
bash run_stage3_v2.sh
```

Optional environment overrides:
```bash
N_WATER=190 DENSITY=0.997 bash run_stage3_v2.sh
PDMS_LMPDAT=2.Prerelax_Silicone_slab/v2_2d_slab_densification/densified_pdms_v2.lmpdat bash run_stage3_v2.sh
```

---

## File Registry
| File | Status | Role |
| :--- | :--- | :--- |
| `run_stage3_v2.sh` | **v2 Active** | 4-step containerized Stage 3 pipeline + `.pt` auto-recovery |
| `water_box_building/build_water_box.py` | **v2 Active** | XY-matched water box generator (`180 H2O`, 3D-PBC clash rejection) |
| `water_box_prerelaxation/docker-compose.yml` | **v2 Active** | GPU compose config mounting `../..:/repo` (`base`, `mace_model_conversion`, `mace_water_prerelax_v2`) |
| `water_box_prerelaxation/lammps_water_mace_prerelax_v2.inp` | **v2 Active** | `298 K` MACE-MH-1 (`25 ps`) NVT deck writing `water_box_relaxed_v2.lmpdat` |
| `water_box_prerelaxation/convert_mace_to_mliap.py` | **v2 Active** | Converts `mace-mh-1.model` -> `mace-mh-1.model_omol.pt` (`--head omol`) |
| `water_box_prerelaxation/mace_pretained_models/` | **v2 Active** | Local raw + converted MACE checkpoints |
| `water_box_prerelaxation/water_box_relaxed_v2.lmpdat` | **v2 Output** | Equilibrated water box input for Stage 4 `assemble_interface.py` |
