#!/usr/bin/env bash
set -euo pipefail

# Stage 3 (v2): PDMS-Matched Water Box Generation & MACE Pre-Relaxation (WSL2 / RTX 5090)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/water_box_prerelaxation/docker-compose.yml"
COMPOSE=(docker compose -f "${COMPOSE_FILE}")
REPO_IN_CONTAINER="/repo"
STAGE3_IN_CONTAINER="${REPO_IN_CONTAINER}/3.Prerelax_MatchingWater_Box"
RUN_PY=("${COMPOSE[@]}" run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp base python3 -B)

PDMS_DEFAULT_REL="2.Prerelax_Silicone_slab/v2_2d_slab_densification/densified_pdms_v2.lmpdat"
PDMS_REL="${PDMS_LMPDAT:-${PDMS_DEFAULT_REL}}"
if [[ "${PDMS_REL}" == /* ]]; then
  if [[ "${PDMS_REL}" == "${REPO_ROOT}/"* ]]; then
    PDMS_REL="${PDMS_REL#${REPO_ROOT}/}"
  elif [[ "${PDMS_REL}" == "/repo/"* ]]; then
    PDMS_REL="${PDMS_REL#/repo/}"
  else
    echo "ERROR: PDMS_LMPDAT must reside inside ${REPO_ROOT} so it is visible at /repo inside Docker: ${PDMS_REL}" >&2
    exit 1
  fi
fi

PDMS_HOST="${REPO_ROOT}/${PDMS_REL}"
PDMS_CONTAINER="${REPO_IN_CONTAINER}/${PDMS_REL}"
if [[ ! -f "${PDMS_HOST}" ]]; then
  echo "ERROR: Input equilibrated PDMS slab not found at ${PDMS_HOST}." >&2
  echo "Run Stage 2 first (2.Prerelax_Silicone_slab/v2_2d_slab_densification/run_stage2_v2.sh) or set PDMS_LMPDAT." >&2
  exit 1
fi

N_WATER="${N_WATER:-180}"
DENSITY="${DENSITY:-1.0}"
WATER_BASE_CONTAINER="${STAGE3_IN_CONTAINER}/water_box_prerelaxation/water_box_v2"
WATER_PRE_CONTAINER="${WATER_BASE_CONTAINER}.lmpdat"
WATER_RELAXED_CONTAINER="${STAGE3_IN_CONTAINER}/water_box_prerelaxation/water_box_relaxed_v2.lmpdat"

cd "${SCRIPT_DIR}"

echo "[1/4] Generating XY-matched bulk-decoupled water box (N_H2O=${N_WATER}, rho=${DENSITY} g/cm^3)..."
"${RUN_PY[@]}" "${STAGE3_IN_CONTAINER}/water_box_building/build_water_box.py" \
  --pdms "${PDMS_CONTAINER}" \
  --n_water "${N_WATER}" \
  --density "${DENSITY}" \
  --output "${WATER_BASE_CONTAINER}"

echo "[2/4] Running pre-relaxation zero-tolerance water gate..."
"${RUN_PY[@]}" "${REPO_IN_CONTAINER}/4.Assembly_Silicone_WaterBox/check_output_rigorous.py" \
  --input "${WATER_PRE_CONTAINER}" \
  --mode water

MODEL_RAW="${SCRIPT_DIR}/water_box_prerelaxation/mace_pretained_models/mace-mh-1.model"
MODEL_PT="${SCRIPT_DIR}/water_box_prerelaxation/mace_pretained_models/mace-mh-1.model_omol.pt"
if [[ ! -f "${MODEL_PT}" ]]; then
  echo "Pre-converted MLIAP model not found at ${MODEL_PT}; regenerating from raw model..."
  if [[ ! -f "${MODEL_RAW}" ]]; then
    echo "ERROR: Raw MACE model missing at ${MODEL_RAW}; cannot regenerate ${MODEL_PT}." >&2
    exit 1
  fi
  "${COMPOSE[@]}" run --rm mace_model_conversion
  if [[ ! -f "${MODEL_PT}" ]]; then
    echo "ERROR: Model conversion finished without producing ${MODEL_PT}." >&2
    exit 1
  fi
fi

echo "[3/4] Running Stage 3 MACE-MH-1 298 K NVT relaxation (25 ps)..."
"${COMPOSE[@]}" run --rm mace_water_prerelax_v2

echo "[4/4] Running post-relaxation zero-tolerance water gate..."
"${RUN_PY[@]}" "${REPO_IN_CONTAINER}/4.Assembly_Silicone_WaterBox/check_output_rigorous.py" \
  --input "${WATER_RELAXED_CONTAINER}" \
  --mode water

echo "Stage 3 (v2) EQUILIBRATED WATER BOX COMPLETE: ${SCRIPT_DIR}/water_box_prerelaxation/water_box_relaxed_v2.lmpdat"

