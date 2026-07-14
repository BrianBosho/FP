"""Platform-free device resolution helpers."""

from __future__ import annotations

import torch


def cuda_usable() -> bool:
    """Return true only when CUDA is available and a tensor can be allocated."""
    if not torch.cuda.is_available():
        return False
    try:
        torch.zeros(1, device="cuda")
        return True
    except RuntimeError:
        return False


def resolve_torch_device(device, *, fallback_to_cpu: bool = True) -> torch.device:
    """Resolve ``auto``/``gpu`` aliases without importing the experiment platform."""
    if isinstance(device, torch.device):
        requested = device
    else:
        value = str(device).strip().lower()
        if value == "auto":
            return torch.device("cuda" if cuda_usable() else "cpu")
        if value == "gpu":
            value = "cuda"
        elif value.startswith("gpu:"):
            value = "cuda:" + value.split(":", 1)[1]
        requested = torch.device(value)
    if requested.type == "cuda" and fallback_to_cpu and not cuda_usable():
        return torch.device("cpu")
    return requested


__all__ = ["cuda_usable", "resolve_torch_device"]
