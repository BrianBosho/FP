"""Federated-learning package with lazy platform imports.

The Ray-backed client/server runner remains available through the historical
exports, but importing the platform-free reference loop must not import Ray or
W&B as a side effect.
"""

from __future__ import annotations

from importlib import import_module


_EXPORTS = {
    "FLClient": (".client", "FLClient"),
    "LARGE_DATASET_THRESHOLD": (".client", "LARGE_DATASET_THRESHOLD"),
    "DEFAULT_BATCH_SIZE": (".client", "DEFAULT_BATCH_SIZE"),
    "DEFAULT_NUM_NEIGHBORS": (".client", "DEFAULT_NUM_NEIGHBORS"),
    "OGBN_ARXIV_BATCH_SIZE": (".client", "OGBN_ARXIV_BATCH_SIZE"),
    "OGBN_ARXIV_NUM_NEIGHBORS": (".client", "OGBN_ARXIV_NUM_NEIGHBORS"),
    "Server": (".server", "Server"),
    "train": (".train", "train"),
    "evaluate": (".train", "evaluate"),
    "test": (".train", "test"),
    "train_with_minibatch": (".train", "train_with_minibatch"),
    "evaluate_with_minibatch": (".train", "evaluate_with_minibatch"),
    "test_with_minibatch": (".train", "test_with_minibatch"),
    "set_seed": (".train", "set_seed"),
    "load_configuration": (".run", "load_configuration"),
    "instantiate_model": (".run", "instantiate_model"),
    "initialize_clients": (".run", "initialize_clients"),
    "load_data": (".run", "load_data"),
    "run_with_server": (".run", "run_with_server"),
    "main_experiment": (".run", "main_experiment"),
    "verify_test_masks": (".run", "verify_test_masks"),
}

_MODULE_EXPORTS = {name: f".{name}" for name in ("client", "server", "train", "run", "reference")}

__all__ = sorted(set(_EXPORTS) | set(_MODULE_EXPORTS))


def __getattr__(name: str):
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        value = getattr(import_module(module_name, __name__), attribute)
        globals()[name] = value
        return value
    if name in _MODULE_EXPORTS:
        value = import_module(_MODULE_EXPORTS[name], __name__)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
