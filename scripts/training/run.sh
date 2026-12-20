#!/usr/bin/env bash
# Run from the shared SAE project, or via the DLC python profile.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source configs/data_env.sh
export NAVSIM_DEVKIT_ROOT="$PWD/navsim-v1"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
PYTHON_BIN="${PYTHON_BIN:-/root/miniforge3/envs/gacsim/bin/python}"
"$PYTHON_BIN" -c 'import sys, torch
print(sys.executable, sys.version, torch.__version__, flush=True)
if sys.version_info[:2] != (3,12) or not torch.cuda.is_available():
    raise RuntimeError("Expected Python 3.12 with PPU support")'
wheels="$NAVSIM_EXP_ROOT/setup/wheels"
checksums="$PWD/configs/ppu-wheels.sha256"
(cd "$wheels" && sha256sum --check --quiet "$checksums")
# Only the process-local install lives on this node. Artifacts always use CPFS.
stage=$(mktemp -d "${TMPDIR:-/tmp}/sae-ppu.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
"$PYTHON_BIN" -m pip install --disable-pip-version-check --no-cache-dir --no-index --no-deps \
    --no-compile -q --target "$stage" --find-links "$wheels" -r configs/requirements-ppu.txt
export PYTHONPATH="$stage:$NAVSIM_DEVKIT_ROOT:$NUPLAN_DEVKIT_ROOT:$PWD"
if [[ -n "${DLC_OUTPUT_DIR:-}" ]]; then
    set -- "$@" --output "$DLC_OUTPUT_DIR"
fi
"$PYTHON_BIN" -u -m scripts.training.transfuser "$@"
