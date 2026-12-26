#!/usr/bin/env bash
# Linux x86_64: bash scripts/setup_env.sh [auto|cu124|cu126|cu130]
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CUDA_WHEEL="${1:-auto}"

if [[ $# -gt 1 || ! "$CUDA_WHEEL" =~ ^(auto|cu124|cu126|cu130)$ ]]; then
  echo "Usage: bash scripts/setup_env.sh [auto|cu124|cu126|cu130]" >&2
  exit 2
fi
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo "This setup targets Linux/WSL x86_64 with NVIDIA GPUs." >&2
  exit 1
fi
"$PYTHON_BIN" -c 'import sys; assert (3, 10) <= sys.version_info[:2] < (3, 13), "Use Python 3.10, 3.11 or 3.12"'
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is missing. Install/enable the NVIDIA driver before running setup." >&2
  exit 1
fi
DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p' | tr -d '\r ')"
DRIVER_MAJOR="${DRIVER_VERSION%%.*}"
if [[ ! "$DRIVER_VERSION" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]]; then
  echo "Cannot determine the NVIDIA driver version: $DRIVER_VERSION" >&2
  exit 1
fi
if [[ "$CUDA_WHEEL" == auto ]]; then
  if (( DRIVER_MAJOR >= 580 )); then
    CUDA_WHEEL=cu130
  elif (( DRIVER_MAJOR >= 560 )); then
    CUDA_WHEEL=cu126
  else
    CUDA_WHEEL=cu124
  fi
fi
# Use the full CUDA 12.4 Update 1 Linux driver baseline for the Triton JIT.
REQUIREMENTS="$PROJECT_DIR/requirements-cu126-cu130.txt"
case "$CUDA_WHEEL" in
  cu124) MIN_DRIVER=550.54.15; CUDA_RUNTIME=12.4; REQUIREMENTS="$PROJECT_DIR/requirements.txt" ;;
  cu126) MIN_DRIVER=560; CUDA_RUNTIME=12.6 ;;
  cu130) MIN_DRIVER=580; CUDA_RUNTIME=13.0 ;;
esac
if [[ "$(printf '%s\n' "$MIN_DRIVER" "$DRIVER_VERSION" | sort -V | sed -n '1p')" != "$MIN_DRIVER" ]]; then
  echo "Driver $DRIVER_VERSION is below this setup's minimum $MIN_DRIVER for $CUDA_WHEEL." >&2
  exit 1
fi
TORCH_VERSION="$(sed -n 's/^torch==\([0-9.]*\)[[:space:]]*$/\1/p' "$REQUIREMENTS")"
if [[ ! "$TORCH_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "Missing or invalid torch pin in $REQUIREMENTS" >&2
  exit 1
fi
TORCH_BUILD="$TORCH_VERSION+$CUDA_WHEEL"

echo "[setup] Driver=$DRIVER_VERSION; torch=$TORCH_BUILD; venv=$VENV_DIR"
if [[ -e "$VENV_DIR" && ! -f "$VENV_DIR/pyvenv.cfg" ]]; then
  echo "Refusing to overwrite a non-venv directory: $VENV_DIR" >&2
  exit 1
fi
if [[ ! -f "$VENV_DIR/pyvenv.cfg" ]]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/python" - "$VENV_DIR" "$CUDA_WHEEL" <<'PY'
import importlib.metadata as metadata
import os
import pathlib
import shutil
import sys
import sysconfig
root = pathlib.Path(sys.argv[1]).resolve()
assert sys.prefix != sys.base_prefix, "Python is not running inside a venv"
assert pathlib.Path(sys.prefix).resolve() == root, "Unexpected virtual environment"
assert (3, 10) <= sys.version_info[:2] < (3, 13), "Venv Python must be 3.10-3.12"
config = (root / "pyvenv.cfg").read_text().lower()
assert "include-system-site-packages = false" in config, "Use an isolated venv, without system-site-packages"
if not (os.getenv("CC") or shutil.which("gcc") or shutil.which("clang")):
    sys.exit("Triton needs a C compiler. Install gcc/clang or set CC.")
if not (pathlib.Path(sysconfig.get_path("include")) / "Python.h").is_file():
    sys.exit("Triton needs Python.h. Install development headers matching the venv Python.")
try:
    installed = metadata.version("torch")
except metadata.PackageNotFoundError:
    pass
else:
    build = installed.partition("+")[2]
    if build.startswith("cu") and build != sys.argv[2]:
        sys.exit(f"Existing venv contains torch {installed}. Keep it and install into a fresh venv:\n"
                 f"  VENV_DIR=\"$PWD/.venv.{sys.argv[2]}\" bash scripts/setup_env.sh {sys.argv[2]}")
PY

export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
"$VENV_DIR/bin/python" -m pip install --upgrade pip
# A local version suffix prevents silently retaining a CPU/different-CUDA wheel.
# Fetch only torch from its CUDA index. The requirements step then resolves ALL
# dependencies from PyPI (including NVIDIA libraries), avoiding duplicated index
# downloads. Do not import torch between these two installation steps.
"$VENV_DIR/bin/python" -m pip install --no-deps "torch==$TORCH_BUILD" \
  --index-url "https://download.pytorch.org/whl/$CUDA_WHEEL"
"$VENV_DIR/bin/python" -m pip install "torch==$TORCH_BUILD" -r "$REQUIREMENTS"
"$VENV_DIR/bin/python" -m pip check
"$VENV_DIR/bin/python" "$PROJECT_DIR/scripts/check_env.py" --min-gpus 1 --expected-cuda "$CUDA_RUNTIME"
mkdir -p "$PROJECT_DIR/artifacts"
"$VENV_DIR/bin/python" -m pip freeze --all > "$PROJECT_DIR/artifacts/environment.freeze.txt"
printf '\nEnvironment ready. Activate with:\n  source "%s/bin/activate"\n' "$VENV_DIR"
