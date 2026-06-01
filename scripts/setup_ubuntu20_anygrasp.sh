#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ENV_NAME="${ENV_NAME:-anygrasp}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu118}"
PYTHON_TAG="${PYTHON_TAG:-310}"
MINKOWSKI_REPO="${MINKOWSKI_REPO:-https://github.com/chenxi-wang/MinkowskiEngine.git}"
MINKOWSKI_DIR="${MINKOWSKI_DIR:-dependencies/MinkowskiEngine}"
INSTALL_SYSTEM_PACKAGES="${INSTALL_SYSTEM_PACKAGES:-0}"
SKIP_TORCH="${SKIP_TORCH:-0}"
SKIP_MINKOWSKI="${SKIP_MINKOWSKI:-0}"
SKIP_POINTNET2="${SKIP_POINTNET2:-0}"
SKIP_LICENSE_PREP="${SKIP_LICENSE_PREP:-0}"
SKIP_BRINGUP="${SKIP_BRINGUP:-0}"
RUN_BRINGUP_EXAMPLE="${RUN_BRINGUP_EXAMPLE:-0}"
REQUIRE_TCP="${REQUIRE_TCP:-0}"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This setup script is intended for Ubuntu/Linux." >&2
  exit 2
fi

if [[ "$INSTALL_SYSTEM_PACKAGES" == "1" ]]; then
  sudo apt-get update
  sudo apt-get install -y build-essential git wget curl libopenblas-dev python3-dev
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found. Install Miniconda/Anaconda first, then re-run this script." >&2
  exit 2
fi

set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
set -u

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION" pip
fi
conda activate "$ENV_NAME"

python -m pip install --upgrade pip setuptools wheel

if [[ "$SKIP_TORCH" != "1" ]]; then
  python -m pip install --index-url "$PYTORCH_INDEX_URL" torch torchvision torchaudio
fi

conda install -y -c anaconda openblas-devel
python -m pip install -r requirements-ubuntu20-anygrasp.txt
python -m pip install -e third_party/graspnetAPI --no-deps

export CUDA_HOME

if [[ "$SKIP_MINKOWSKI" != "1" ]]; then
  mkdir -p "$(dirname "$MINKOWSKI_DIR")"
  if [[ ! -d "$MINKOWSKI_DIR/.git" ]]; then
    git clone "$MINKOWSKI_REPO" "$MINKOWSKI_DIR"
  fi
  pushd "$MINKOWSKI_DIR" >/dev/null
  python setup.py install \
    --blas_include_dirs="${CONDA_PREFIX}/include" \
    --blas_library_dirs="${CONDA_PREFIX}/lib" \
    --blas=openblas
  popd >/dev/null
fi

if [[ "$SKIP_POINTNET2" != "1" ]]; then
  python -m pip install -v third_party/anygrasp_sdk/pointnet2
fi

if [[ "$SKIP_LICENSE_PREP" != "1" ]]; then
  python scripts/prepare_anygrasp_sdk_demo.py --python-tag "$PYTHON_TAG" --apply
  chmod +x third_party/anygrasp_sdk/license_registration/license_checker || true
fi

PREFLIGHT_ARGS=(--check-license)
if [[ "$REQUIRE_TCP" == "1" ]]; then
  PREFLIGHT_ARGS+=(--require-tcp)
fi
set +e
python grasp/linux_preflight.py "${PREFLIGHT_ARGS[@]}"
PREFLIGHT_STATUS=$?
set -e

BRINGUP_STATUS=0
if [[ "$SKIP_BRINGUP" != "1" ]]; then
  BRINGUP_ARGS=(--check-license)
  if [[ "$REQUIRE_TCP" == "1" ]]; then
    BRINGUP_ARGS+=(--require-tcp)
  fi
  if [[ "$SKIP_LICENSE_PREP" != "1" ]]; then
    BRINGUP_ARGS+=(--prepare-demo)
  fi
  if [[ "$RUN_BRINGUP_EXAMPLE" == "1" ]]; then
    BRINGUP_ARGS+=(--run-official-demo --run-example)
  fi
  set +e
  python scripts/run_ubuntu_bringup_sequence.py "${BRINGUP_ARGS[@]}"
  BRINGUP_STATUS=$?
  set -e
fi

if [[ "$PREFLIGHT_STATUS" -ne 0 ]]; then
  echo "Ubuntu preflight reported blockers. Review the output above and output/bringup/ if generated." >&2
  exit "$PREFLIGHT_STATUS"
fi
if [[ "$BRINGUP_STATUS" -ne 0 ]]; then
  echo "Ubuntu bringup sequence reported blockers. Review output/bringup/ubuntu_bringup_*/manifest.json." >&2
  exit "$BRINGUP_STATUS"
fi
