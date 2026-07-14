"""Scoped, restorable global-RNG seeding.

A handful of real code paths only draw from the *global* Python/NumPy/Torch
RNGs and have no local-generator escape hatch: ``torch.nn.init`` (used by
every ``nn.Module.reset_parameters``), ``torch.nn.functional.dropout``, and
third-party neighbor-sampling internals do not accept a ``torch.Generator``.

For those cases, the safest available substitute for a local generator is to
save the global RNG state, seed deterministically, run the one operation that
needs to be reproducible, and then restore the saved state. This gives the
seeded operation a value that depends only on the seed -- never on how many
unrelated random draws happened earlier in the process -- while guaranteeing
it does not leak forward and perturb whatever runs next.

Where a true local generator *is* available (``torch.Generator`` accepted by
an API directly, e.g. ``torch.randn(..., generator=...)`` or PyTorch's
``DataLoader(generator=...)``), prefer that instead of this module.
"""

from __future__ import annotations

from contextlib import contextmanager
import random

import numpy as np
import torch


@contextmanager
def fork_global_rng():
    """Save Python/NumPy/Torch (CPU + CUDA) RNG state; restore on exit.

    Any global reseeding done inside the ``with`` block (directly, or via
    library code that reseeds globally) is undone when the block exits, so
    code outside the block never observes it.
    """
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def seed_all(seed: int) -> None:
    """Seed Python/NumPy/Torch (CPU + CUDA) global RNGs to ``seed``."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)


__all__ = ["fork_global_rng", "seed_all"]
