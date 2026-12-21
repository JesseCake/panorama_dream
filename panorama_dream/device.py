"""Compute backend selection.

Every command takes --device; the rest of the code only ever sees the torch
device string and the reduced precision that suits it, so nothing elsewhere
depends on which GPU (if any) is doing the work.

  cuda    NVIDIA, through a CUDA build of PyTorch
  rocm    AMD, through a ROCm build of PyTorch (torch calls it "cuda" too)
  xpu     Intel Arc / Data Center GPUs, through an XPU build of PyTorch
  mps     Apple silicon, through the macOS build of PyTorch
  vulkan  any GPU with a working Vulkan driver, through torchvulkan
  cpu     no GPU: works everywhere, very slowly
  auto    the first of the above that is usable here (cpu last)
"""

import os
from dataclasses import dataclass

CHOICES = ["auto", "cuda", "rocm", "xpu", "mps", "vulkan", "cpu"]

# Mesa's AMD Vulkan driver, under the names distros give it. Pointing the
# Vulkan loader straight at it stops torchvulkan landing on llvmpipe (Mesa's
# software rasteriser) on machines that have both.
RADV_MANIFESTS = ["/usr/share/vulkan/icd.d/radeon_icd.json",
                  "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json"]


@dataclass
class Backend:
    name: str          # which of CHOICES was settled on
    target: str        # what torch's .to() expects
    half: object       # dtype for frozen weights: float16 on GPUs, float32 on cpu

    def __str__(self):
        return self.name


def _gpu_build_kind(torch):
    """'rocm' or 'cuda' for a torch that can see a GPU through its CUDA API, else None."""
    if not torch.cuda.is_available():
        return None
    return "rocm" if getattr(torch.version, "hip", None) else "cuda"


def _vulkan_ready():
    if not os.environ.get("VK_DRIVER_FILES") and not os.environ.get("VK_ICD_FILENAMES"):
        for manifest in RADV_MANIFESTS:
            if os.path.exists(manifest):
                os.environ["VK_DRIVER_FILES"] = manifest
                break
    try:
        import torchvulkan  # registers the "vulkan" device as a side effect  # noqa: F401
    except ImportError:
        return False
    return True


def _usable(choice, torch):
    if choice in ("cuda", "rocm"):
        return _gpu_build_kind(torch) == choice
    if choice == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    if choice == "mps":
        return torch.backends.mps.is_available()
    if choice == "vulkan":
        return _vulkan_ready()
    return choice == "cpu"


def _why_not(choice, torch):
    seen = _gpu_build_kind(torch)
    if choice in ("cuda", "rocm") and seen:
        return f"this PyTorch is a {seen.upper()} build; use --device {seen}"
    hints = {
        "cuda": "needs a CUDA build of PyTorch and an NVIDIA driver (check nvidia-smi)",
        "rocm": "needs a ROCm build of PyTorch and a GPU ROCm supports (check rocminfo)",
        "xpu": "needs an XPU build of PyTorch and Intel's GPU driver",
        "mps": "needs Apple silicon and the macOS build of PyTorch",
        "vulkan": "needs torchvulkan installed in this environment and a working Vulkan driver",
    }
    return hints[choice] + " (see the README, 'Choosing a backend')"


def activate(choice: str = "auto") -> Backend:
    import torch
    if choice == "auto":
        choice = next(option for option in CHOICES[1:] if _usable(option, torch))
    elif not _usable(choice, torch):
        raise SystemExit(f"--device {choice} is not available: {_why_not(choice, torch)}")
    target = {"rocm": "cuda"}.get(choice, choice)
    # cpu matrix maths in float16 is slow or unsupported for several layers
    half = torch.float32 if choice == "cpu" else torch.float16
    print(f"backend: {choice}" + ("  (float32: expect this to be very slow)" if choice == "cpu" else ""))
    return Backend(choice, target, half)


def survey():
    """Print every backend with whether it works here, for `devices`."""
    import torch
    print(f"PyTorch {torch.__version__}")
    first = None
    for choice in CHOICES[1:]:
        usable = _usable(choice, torch)
        if usable and first is None:
            first = choice
        detail = ""
        if usable and choice in ("cuda", "rocm"):
            detail = torch.cuda.get_device_name(0)
        elif usable and choice == "vulkan":
            import torchvulkan
            detail = f"torchvulkan {getattr(torchvulkan, '__version__', '?')}"
        line = f"  {choice:7s} {'yes' if usable else 'no '}  "
        line += detail if usable else _why_not(choice, torch).split(" (see")[0]
        print(line)
    print(f"--device auto would use: {first}")


def noise_source(number: int):
    """A CPU-side random source: valid for every backend, and it gives the
    same starting noise on all of them (GPUs still differ in the last digits
    of their maths, so renders match closely, not bit for bit)."""
    import torch
    return torch.Generator("cpu").manual_seed(number)
