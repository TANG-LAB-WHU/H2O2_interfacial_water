#!/usr/bin/env bash
set -euo pipefail

# Stage 2 (v2) Solid Silicone Elastomer Pipeline (run on RTX 5090 workstation)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_IN_CONTAINER="/repo"
STAGE2_IN_CONTAINER="${REPO_IN_CONTAINER}/2.Prerelax_Silicone_slab/v2_2d_slab_densification"
RUN_PY=(docker compose run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp base python3 -B)
cd "${SCRIPT_DIR}"

echo "[1/7] Generating Stage 1 infinite y-periodic macromolecular PDMS chains..."
"${RUN_PY[@]}" "${REPO_IN_CONTAINER}/1.ModelBuilding/silicone_slab/silicone_slab.py" \
  --topology periodic --chain-length 6 --rows 3 --layers 3 --a-dist 6.8 --z-step 9.0 --cell-z 48.0 \
  --output "${STAGE2_IN_CONTAINER}/silicone_slab_v2.xyz" \
  --lmpdat-output "${STAGE2_IN_CONTAINER}/silicone_slab_v2_class1.lmpdat"

echo "[2/7] Running Stage 2a: Non-reactive Class I 2D slab melt-quench (p p f)..."
docker compose run --rm class1_2d_densify

echo "[3/7] Running Stage 2b-1: Kruskal spanning-tree 3D peroxide curing (9 chains -> 1 elastomer network)..."
"${RUN_PY[@]}" "${STAGE2_IN_CONTAINER}/crosslink_densified_pdms.py" \
  --input "${STAGE2_IN_CONTAINER}/pdms_class1_2d.lmpdat" \
  --output "${STAGE2_IN_CONTAINER}/pdms_pre_cure_2d.lmpdat" \
  --crosslink-count 8 --dmin 2.5 --dmax 6.0

echo "[4/7] Running Stage 2b-2: 3-stage Polymatic post-cure relaxation (p p f)..."
docker compose run --rm class1_post_cure_relax

echo "[5/7] Converting cured 3D elastomer to MACE atomic .lmpdat..."
"${RUN_PY[@]}" "${STAGE2_IN_CONTAINER}/convert_full_to_atomic_lmpdat.py" \
  --input "${STAGE2_IN_CONTAINER}/pdms_cured_2d.lmpdat" \
  --output "${STAGE2_IN_CONTAINER}/pdms_cured_2d_atomic.lmpdat"

MODEL_RAW="${SCRIPT_DIR}/mace_pretained_models/mace-mh-1.model"
MODEL_PT="${SCRIPT_DIR}/mace_pretained_models/mace-mh-1.model_omol.pt"
if [[ ! -f "${MODEL_PT}" ]]; then
  echo "Pre-converted MLIAP model not found at ${MODEL_PT}; regenerating from raw model..."
  if [[ ! -f "${MODEL_RAW}" ]]; then
    echo "ERROR: Raw MACE model missing at ${MODEL_RAW}; cannot regenerate ${MODEL_PT}." >&2
    exit 1
  fi
  docker compose run --rm mace_model_conversion
  if [[ ! -f "${MODEL_PT}" ]]; then
    echo "ERROR: Model conversion finished without producing ${MODEL_PT}." >&2
    exit 1
  fi
fi

echo "[6/7] Running Stage 2c: Gentle 300 K MACE-MH-1 refinement (5 ps)..."
docker compose run --rm mace_300k_refine

echo "[7/7] Running zero-tolerance elastomer gate (requires >= 8 C-C crosslinks)..."
"${RUN_PY[@]}" "${REPO_IN_CONTAINER}/4.Assembly_Silicone_WaterBox/check_output_rigorous.py" \
  --input "${STAGE2_IN_CONTAINER}/densified_pdms_v2.lmpdat" \
  --mode pdms --min-crosslinks 8

echo "Stage 2 (v2) CURED ELASTOMER COMPLETE: ${SCRIPT_DIR}/densified_pdms_v2.lmpdat"
