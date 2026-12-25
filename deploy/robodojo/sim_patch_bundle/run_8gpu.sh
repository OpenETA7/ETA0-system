#!/usr/bin/env bash
# Reproducible 8-GPU RoboDojo Sim_Patch + ETA0-system dual-system launcher.
#
# Required environment variables:
#   ROBODOJO_ROOT          Path to RoboDojo checkout pinned at d419d61
#   ROBODOJO_SIM_PATCH_DIR Path to YangW796/Sim_Patch/robodojo_patch pinned at cb96c88
#   DOJO_PYTHON            Path to RoboDojo IsaacSim Python 3.11 interpreter
#   ETA0_LOWER_URL         OpenAI-compatible vLLM endpoint (e.g. http://127.0.0.1:8000/v1)
#   INF_API_KEY            API key for remote Serving endpoint (or unset for localhost)
# Optional environment variables:
#   OUT_ROOT               Output directory (default: ./runs/robodojo_$(date +%Y%m%d_%H%M%S))
#   GPUS                   Comma-separated GPU IDs (default: 0,1,2,3,4,5,6,7)
#   ETA0_UPPER_URL         Upper VLM bridge URL (default: http://127.0.0.1:18830/v1)
#   ETA0_UPPER_MODEL       Upper VLM model name (default: gpt-6.3-astra)
#   DOJO_BOOTSTRAP_SCRIPT  Optional cluster bootstrap-runtime.sh to source before launch
#   GUARD_IK_CONTINUITY    Set to 1 to enable experimental v36 joint continuity guard (>1.5 rad)
set -euo pipefail
umask 077

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$BUNDLE_DIR/../../.." && pwd)"

if [[ -n "${DOJO_BOOTSTRAP_SCRIPT:-}" ]]; then
  # shellcheck disable=SC1090
  source "$DOJO_BOOTSTRAP_SCRIPT"
fi

: "${ROBODOJO_ROOT:?Set ROBODOJO_ROOT to RoboDojo@d419d61 checkout}"
: "${ROBODOJO_SIM_PATCH_DIR:?Set ROBODOJO_SIM_PATCH_DIR to Sim_Patch@cb96c88/robodojo_patch}"
: "${DOJO_PYTHON:?Set DOJO_PYTHON to RoboDojo Python 3.11 executable}"

OUT_ROOT="${OUT_ROOT:-$PWD/runs/robodojo_$(date +%Y%m%d_%H%M%S)}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
mkdir -p "$OUT_ROOT"

export PYTHONDONTWRITEBYTECODE=1
export ENABLE_CAMERAS=0
export DOJO_RENDERER=custom_warp
export RECORD_ROLLOUT="${RECORD_ROLLOUT:-1}"

EXTRA_ARGS=()
if [[ "${GUARD_IK_CONTINUITY:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--guard_ik_continuity)
fi

exec python3 -u "$BUNDLE_DIR/dispatch.py" \
  --gpus "$GPUS" \
  --seeds "${SEEDS:-0}" \
  --max_actions "${MAX_ACTIONS:-200}" \
  --max_lower_calls "${MAX_LOWER_CALLS:-300}" \
  --max_upper_calls "${MAX_UPPER_CALLS:-16}" \
  --max_wall_seconds "${MAX_WALL_SECONDS:-5400}" \
  --hard_timeout_seconds "${HARD_TIMEOUT_SECONDS:-5700}" \
  --out_root "$OUT_ROOT" \
  --base_dir "$BUNDLE_DIR" \
  --eta0_dir "$REPO_ROOT" \
  --robodojo_root "$ROBODOJO_ROOT" \
  --sim_patch_dir "$ROBODOJO_SIM_PATCH_DIR" \
  "${EXTRA_ARGS[@]}" \
  "$@"
