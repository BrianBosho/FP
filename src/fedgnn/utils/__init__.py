"""Shared utilities with lazy imports for the platform-free core."""

from __future__ import annotations

from importlib import import_module


_EXPORTS = {
    "load_config": (".config", "load_config"),
    "validate_config_keys": (".config", "validate_config_keys"),
    "DurabilityBundle": (".durability", "DurabilityBundle"),
    "JsonlWriter": (".durability", "JsonlWriter"),
    "clear_cuda_cache": (".memory", "clear_cuda_cache"),
    "clear_memory_basic": (".memory", "clear_memory_basic"),
    "clear_memory_aggressive": (".memory", "clear_memory_aggressive"),
    "clear_memory_with_model": (".memory", "clear_memory_with_model"),
    "clear_memory_for_diffusion": (".memory", "clear_memory_for_diffusion"),
    "clear_memory_for_adjacency": (".memory", "clear_memory_for_adjacency"),
    "log_memory_usage": (".memory", "log_memory_usage"),
    "clear_memory_between_batches": (".memory", "clear_memory_between_batches"),
    "clear_memory_on_error": (".memory", "clear_memory_on_error"),
    "memory_guard": (".memory", "memory_guard"),
    "get_memory_info": (".memory", "get_memory_info"),
    "ResolvedResultsPaths": (".project_paths", "ResolvedResultsPaths"),
    "find_repo_root": (".project_paths", "find_repo_root"),
    "resolve_results_and_summary_dirs": (".project_paths", "resolve_results_and_summary_dirs"),
    "fork_global_rng": (".rng", "fork_global_rng"),
    "seed_all": (".rng", "seed_all"),
    "setup_logging": (".run", "setup_logging"),
    "log_training_results": (".run", "log_training_results"),
    "log_evaluation_results": (".run", "log_evaluation_results"),
    "save_results_to_csv": (".run", "save_results_to_csv"),
    "compare_model_parameters": (".run", "compare_model_parameters"),
    "prepare_results_data": (".run", "prepare_results_data"),
    "compute_experiment_statistics": (".run", "compute_experiment_statistics"),
    "generate_experiment_output": (".run", "generate_experiment_output"),
    "verify_model_inference_mode": (".run", "verify_model_inference_mode"),
    "compare_model_predictions": (".run", "compare_model_predictions"),
    "verify_test_mask": (".run", "verify_test_mask"),
    "initialize_wandb": (".wandb", "initialize_wandb"),
    "log_client_training_metrics": (".wandb", "log_client_training_metrics"),
    "log_client_validation_metrics": (".wandb", "log_client_validation_metrics"),
    "log_final_validation_metrics": (".wandb", "log_final_validation_metrics"),
    "log_test_metrics": (".wandb", "log_test_metrics"),
    "to_cpu_scalar": (".wandb", "to_cpu_scalar"),
}

_MODULE_EXPORTS = {
    name: f".{name}"
    for name in ("config", "durability", "memory", "project_paths", "rng", "run", "wandb")
}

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
