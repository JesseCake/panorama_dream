#!/usr/bin/env bash
# panorama-dream setup: virtual environment, PyTorch for your GPU backend,
# the other requirements, and the Stable Diffusion 1.5 weights.
#
#   ./setup.sh                      detect the backend and set everything up
#   ./setup.sh --backend vulkan     choose it yourself
#   ./setup.sh --help               all options
#
# Linux and macOS. Safe to re-run: existing pieces are reused or updated.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VULKAN_GUIDE="https://github.com/JesseCake/bc250_mesa_pytorch_acceleration"
TORCHVULKAN_PIN="torchvulkan==0.3.3"
TORCH_FOR_VULKAN="torch>=2.16,<2.17"   # torchvulkan 0.3.3 is built against torch 2.16

backend="auto"
venv="$HERE/.venv"
python_cmd="${PYTHON:-python3}"
torch_index=""
fetch_models=1

usage() {
    cat <<EOF
Usage: ./setup.sh [options]

  --backend NAME     auto (default), cuda, rocm, xpu, mps, vulkan or cpu
  --venv DIR         virtual environment to create or reuse (default: .venv here)
  --python CMD       Python 3.11+ interpreter to build it with (default: python3)
  --torch-index URL  install PyTorch from this package index instead of the default
                     for the backend (e.g. a different CUDA or ROCm version)
  --no-models        skip downloading Stable Diffusion 1.5 (~2 GB)
  -h, --help         this help

Only the vulkan (AMD BC-250) and cpu backends have been tested.
Vulkan setup guide: $VULKAN_GUIDE
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --backend) backend="${2:?--backend needs a value}"; shift 2 ;;
        --venv) venv="${2:?--venv needs a value}"; shift 2 ;;
        --python) python_cmd="${2:?--python needs a value}"; shift 2 ;;
        --torch-index) torch_index="${2:?--torch-index needs a value}"; shift 2 ;;
        --no-models) fetch_models=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

say() { printf '\n== %s\n' "$*"; }
quit() { printf '\nsetup stopped: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# ---------------------------------------------------------------- backend
detect_backend() {
    if [ "$(uname -s)" = "Darwin" ]; then
        [ "$(uname -m)" = "arm64" ] && { echo mps; return; }
        echo cpu; return
    fi
    if have nvidia-smi && nvidia-smi -L 2>/dev/null | grep -q '^GPU'; then
        echo cuda; return
    fi
    if have rocminfo && rocminfo 2>/dev/null | grep -qE 'Name:\s+gfx'; then
        echo rocm; return
    fi
    if have xpu-smi && xpu-smi discovery 2>/dev/null | grep -qi 'device'; then
        echo xpu; return
    fi
    if have vulkaninfo && vulkaninfo --summary 2>/dev/null \
            | grep -qE 'deviceType\s*=\s*PHYSICAL_DEVICE_TYPE_(DISCRETE|INTEGRATED)_GPU'; then
        echo vulkan; return
    fi
    echo cpu
}

if [ "$backend" = "auto" ]; then
    backend="$(detect_backend)"
    say "detected backend: $backend   (override with --backend NAME)"
else
    say "backend: $backend"
fi
case "$backend" in
    cuda|rocm|xpu|mps|vulkan|cpu) ;;
    *) quit "unknown backend '$backend' (choose cuda, rocm, xpu, mps, vulkan or cpu)" ;;
esac
case "$backend" in
    cuda|rocm|xpu|mps) echo "note: the $backend backend has not been tested with panorama-dream yet" ;;
esac

# ---------------------------------------------------------------- python
have "$python_cmd" || quit "'$python_cmd' not found; install Python 3.11+ or pass --python"
"$python_cmd" -c 'import sys; sys.exit(sys.version_info < (3, 11))' \
    || quit "Python 3.11+ is needed (found $("$python_cmd" -V 2>&1))"
"$python_cmd" -c 'import venv, ensurepip' 2>/dev/null \
    || quit "this Python can't create virtual environments; on Debian/Ubuntu install the python3-venv package"

say "virtual environment: $venv"
[ -x "$venv/bin/python" ] || "$python_cmd" -m venv "$venv"
py="$venv/bin/python"
"$py" -m pip install --quiet --upgrade pip

# ---------------------------------------------------------------- pytorch
torch_args=(torch)
case "$backend" in
    cuda)
        # on Linux the standard torch wheels already include CUDA
        [ "$(uname -s)" = "Linux" ] || quit "the cuda backend is set up by this script on Linux only" ;;
    rocm)
        if [ -z "$torch_index" ]; then
            rocm_version="$(sed -nE 's/^([0-9]+\.[0-9]+).*/\1/p' /opt/rocm/.info/version 2>/dev/null | head -1)"
            [ -n "$rocm_version" ] || quit "couldn't read the ROCm version from /opt/rocm/.info/version; pass --torch-index https://download.pytorch.org/whl/rocmX.Y"
            torch_index="https://download.pytorch.org/whl/rocm$rocm_version"
        fi ;;
    xpu)
        [ -n "$torch_index" ] || torch_index="https://download.pytorch.org/whl/xpu" ;;
    mps) ;;
    vulkan)
        torch_args=("$TORCH_FOR_VULKAN")
        [ -n "$torch_index" ] || torch_index="https://download.pytorch.org/whl/cpu" ;;
    cpu)
        [ -n "$torch_index" ] || torch_index="https://download.pytorch.org/whl/cpu" ;;
esac

say "installing PyTorch for $backend${torch_index:+ from $torch_index}"
if [ -n "$torch_index" ]; then
    "$py" -m pip install --quiet "${torch_args[@]}" --index-url "$torch_index" \
        || quit "PyTorch install failed; check the index URL at https://pytorch.org/get-started/locally/ and pass it with --torch-index"
else
    "$py" -m pip install --quiet "${torch_args[@]}" || quit "PyTorch install failed"
fi

if [ "$backend" = "vulkan" ]; then
    say "installing $TORCHVULKAN_PIN  (setup guide: $VULKAN_GUIDE)"
    "$py" -m pip install --quiet "$TORCHVULKAN_PIN" \
        || quit "torchvulkan install failed; its wheels need Python 3.11-3.15 on Linux. See $VULKAN_GUIDE"
    if have vulkaninfo; then
        vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverInfo' | sed 's/^/   /' || true
    else
        echo "   (vulkaninfo not found; install your distro's vulkan-tools package to check the driver)"
    fi
fi

# ---------------------------------------------------------------- the rest
say "installing the other requirements"
"$py" -m pip install --quiet -r "$HERE/requirements.txt"

say "checking the backend"
cd "$HERE"
"$py" -m panorama_dream devices 2>/dev/null | sed 's/^/   /'
if ! "$py" - "$backend" <<'EOF' 2>/dev/null
import sys
import torch
from panorama_dream import device
sys.exit(0 if device._usable(sys.argv[1], torch) else 1)
EOF
then
    echo
    echo "   PyTorch installed, but the $backend backend isn't usable yet."
    case "$backend" in
        cuda) echo "   Check the NVIDIA driver with nvidia-smi." ;;
        rocm) echo "   Check rocminfo lists your GPU and that the ROCm version matches the PyTorch build." ;;
        xpu) echo "   Check Intel's GPU driver is installed." ;;
        vulkan) echo "   Check the Vulkan driver (vulkaninfo --summary) and VK_DRIVER_FILES; see $VULKAN_GUIDE" ;;
    esac
    quit "backend check failed"
fi

# ---------------------------------------------------------------- weights
if [ "$fetch_models" = 1 ]; then
    say "Stable Diffusion 1.5 weights"
    "$py" -m panorama_dream download
else
    say "skipping the SD 1.5 download (run later: $py -m panorama_dream download)"
fi

say "done"
cat <<EOF
Run panorama-dream with:

    source "$venv/bin/activate"
    python -m panorama_dream --help

or set up the shortcut the README uses:

    alias pd="$py -m panorama_dream"
EOF
