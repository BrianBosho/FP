import torch
import ray
import time
from src.fedgnn.fl.client import FLClient
from src.fedgnn.models import GCN, GAT, GCN_arxiv, GraphSAGEProducts, PubmedGAT, GAT_Arxiv
from src.fedgnn.fl.server import Server
from src.fedgnn.data.shard_cache import is_shard_ref
from src.fedgnn.utils.telemetry import TelemetryCollector, config_hash as telemetry_config_hash
import pandas as pd
from src.fedgnn.utils.config import load_config
from src.fedgnn.utils.rng import fork_global_rng, seed_all
from src.fedgnn.utils.wandb import initialize_wandb, log_client_training_metrics, log_test_metrics
from dotenv import load_dotenv
load_dotenv()
import wandb


from src.fedgnn.data.loaders import (
    load_dataset,
    load_and_split,
    load_and_split_with_khop,
    load_and_split_with_feature_prop
)
from src.fedgnn.methods import LEGACY_PROPAGATION_MODES, METHOD_REGISTRY, PRIMARY_METHODS, method_spec
import numpy as np
from src.fedgnn.utils.run import (
    setup_logging,
    log_training_results,
    log_evaluation_results,
    save_results_to_csv,
    compare_model_parameters,
    prepare_results_data,
    compute_experiment_statistics,
    generate_experiment_output,
    cuda_usable,
    resolve_torch_device,
)
import gc
from pathlib import Path


try:
    # Preferred when `src/` is importable as a package
    from src.fedgnn.utils.project_paths import find_repo_root as _find_repo_root
except ImportError:
    def _find_repo_root(start: Path) -> Path:
        """
        Backward compatibility: if running from within `src/` and `src.*` imports fail,
        find repo root by searching for `conf/base.yaml` up the directory tree.
        """
        start = start.resolve()
        for p in [start, *start.parents]:
            if (p / "conf" / "base.yaml").exists():
                return p
        return start.parents[1]

# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"DEVICE: {DEVICE}")

def load_configuration(config_path=None):
    if config_path is None:
        repo_root = _find_repo_root(Path(__file__).resolve())
        config_path = str(repo_root / "conf" / "base.yaml")
    cfg = load_config(config_path)
    return cfg["num_clients"], cfg["beta"], cfg


def ensure_ray_initialized(cfg, using_cuda_device: bool) -> bool:
    """Initialize Ray once for the current process.

    Returns True when this call created the Ray runtime, False when Ray was
    already initialized and reused.
    """
    if ray.is_initialized():
        return False

    ray_num_gpus = cfg.get("ray_num_gpus", None)
    if ray_num_gpus is None:
        # Default to the visible CUDA device count when the run targets CUDA.
        # This lets Ray propagate GPU visibility correctly to worker actors.
        ray_num_gpus = torch.cuda.device_count() if using_cuda_device and torch.cuda.is_available() else 0

    object_store_memory = cfg.get(
        "ray_object_store_memory_bytes",
        2 * 1024 * 1024 * 1024,
    )
    include_dashboard = bool(cfg.get("ray_include_dashboard", False))

    system_config = {
        "object_spilling_threshold": float(cfg.get("ray_object_spilling_threshold", 0.8)),
        "max_io_workers": int(cfg.get("ray_max_io_workers", 4)),
    }

    init_kwargs = {
        "num_gpus": int(ray_num_gpus),
        "ignore_reinit_error": True,
        "include_dashboard": include_dashboard,
        "_system_config": system_config,
    }
    if object_store_memory:
        init_kwargs["object_store_memory"] = int(object_store_memory)

    ray.init(**init_kwargs)
    return True


def _resolve_data_loading_device(device, cfg):
    """Choose a preprocessing device that avoids transient driver-side OOMs."""
    requested_device = cfg.get("data_loading_device")
    if requested_device is not None:
        return resolve_torch_device(requested_device)

    resolved_device = resolve_torch_device(device)
    if resolved_device.type != "cuda":
        return resolved_device

    keep_data_on_gpu = bool(cfg.get("keep_data_on_gpu", False))
    feature_prop_device = resolve_torch_device(cfg.get("feature_prop_device", "cpu"))

    # Unless the run explicitly keeps client data on GPU and also requested GPU
    # preprocessing, build partitions on CPU. The actors can still move their
    # local graph to CUDA on demand during training.
    if keep_data_on_gpu and feature_prop_device.type == "cuda":
        return resolved_device
    return torch.device("cpu")

def instantiate_model(model_type, num_features, num_classes, device, dataset_name="Cora", cfg=None):
    """
    Instantiate a model with hyperparameters from config.

    Args:
        model_type: Type of model ('GCN', 'GAT', etc.)
        num_features: Number of input features
        num_classes: Number of output classes
        device: Device to place model on
        dataset_name: Name of dataset
        cfg: Configuration dictionary

    Returns:
        Model instance on specified device
    """
    from src.fedgnn.models import get_model_config

    DEVICE = device

    # Get model configuration from config file
    model_config = get_model_config(cfg, model_type, dataset_name)

    if model_type == "GCN":
        if dataset_name == "ogbn-arxiv":
            # Use standard GCN with arxiv-specific configuration
            # This makes GCN_arxiv optional - we can use GCN for everything!
            use_unified_gcn = model_config.get('use_unified_model', True)

            if use_unified_gcn:
                model = GCN(
                    num_features,
                    model_config.get('hidden_dim', 256),
                    num_classes,
                    num_layers=model_config.get('num_layers', 3),
                    dropout=model_config.get('dropout', 0.5),
                    normalization=model_config.get('normalization', 'batch')
                )
                print(f"Model: GCN (unified, ogbn-arxiv config: hidden_dim={model_config.get('hidden_dim', 256)}, "
                      f"num_layers={model_config.get('num_layers', 3)}, "
                      f"dropout={model_config.get('dropout', 0.5)}, "
                      f"normalization={model_config.get('normalization', 'batch')})")
            else:
                # Fallback to GCN_arxiv if explicitly requested
                model = GCN_arxiv(
                    input_dim=num_features,
                    hidden_dim=model_config.get('hidden_dim', 256),
                    output_dim=num_classes,
                    dropout=model_config.get('dropout', 0.5),
                    num_layers=model_config.get('num_layers', 3),
                    normalization=model_config.get('normalization', 'batch')
                )
                print(f"Model: GCN_arxiv (separate class: hidden_dim={model_config.get('hidden_dim', 256)}, "
                      f"num_layers={model_config.get('num_layers', 3)})")
            return model.to(DEVICE)
        elif dataset_name == "ogbn-products":
            model = GraphSAGEProducts(
                input_dim=num_features,
                hidden_dim=model_config.get('hidden_dim', 256),
                output_dim=num_classes,
                dropout=model_config.get('dropout', 0.5),
                num_layers=model_config.get('num_layers', 3)
            )
            print(f"Model: GraphSAGEProducts(hidden_dim={model_config.get('hidden_dim', 256)}, "
                  f"num_layers={model_config.get('num_layers', 3)})")
            return model.to(DEVICE)
        else:
            # Standard GCN for smaller datasets
            model = GCN(
                num_features,
                model_config.get('hidden_dim', 16),
                num_classes,
                num_layers=model_config.get('num_layers', 2),
                dropout=model_config.get('dropout', 0.5),
                normalization=model_config.get('normalization', 'none')
            )
            print(f"Model: GCN(hidden_dim={model_config.get('hidden_dim', 16)}, "
                  f"num_layers={model_config.get('num_layers', 2)}, "
                  f"dropout={model_config.get('dropout', 0.5)}, "
                  f"normalization={model_config.get('normalization', 'none')})")
            return model.to(DEVICE)

    elif model_type == "GCN_arxiv":
        model = GCN_arxiv(
            input_dim=num_features,
            hidden_dim=model_config.get('hidden_dim', 256),
            output_dim=num_classes,
            dropout=model_config.get('dropout', 0.5),
            num_layers=model_config.get('num_layers', 3),
            normalization=model_config.get('normalization', 'batch')
        )
        print(f"Model: GCN_arxiv(hidden_dim={model_config.get('hidden_dim', 256)}, "
              f"num_layers={model_config.get('num_layers', 3)}, "
              f"dropout={model_config.get('dropout', 0.5)}, "
              f"normalization={model_config.get('normalization', 'batch')})")
        return model.to(DEVICE)

    elif model_type == "GAT":
        if dataset_name == "ogbn-arxiv":
            # Use GAT_Arxiv with arxiv-specific configuration (similar to GCN_arxiv)
            # Default to False to use GAT_Arxiv (not unified GAT)
            use_unified_gat = model_config.get('use_unified_model', False)

            if use_unified_gat:
                model = GAT(
                    num_features,
                    model_config.get('hidden_dim', 256),
                    num_classes,
                    heads=model_config.get('num_heads', 8),
                    dropout=model_config.get('dropout', 0.5),
                    num_layers=model_config.get('num_layers', 3),
                    normalization=model_config.get('normalization', 'batch')
                )
                print(f"Model: GAT (unified, ogbn-arxiv config: hidden_dim={model_config.get('hidden_dim', 256)}, "
                      f"num_layers={model_config.get('num_layers', 3)}, "
                      f"dropout={model_config.get('dropout', 0.5)}, "
                      f"normalization={model_config.get('normalization', 'batch')})")
            else:
                # Fallback to GAT_Arxiv if explicitly requested
                model = GAT_Arxiv(
                    input_dim=num_features,
                    hidden_dim=model_config.get('hidden_dim', 256),
                    output_dim=num_classes,
                    dropout=model_config.get('dropout', 0.5),
                    num_layers=model_config.get('num_layers', 3),
                    normalization=model_config.get('normalization', 'batch'),
                    heads_hidden=model_config.get('heads_hidden', 4),
                    heads_out=model_config.get('heads_out', 6)
                )
                print(f"Model: GAT_Arxiv (separate class: hidden_dim={model_config.get('hidden_dim', 256)}, "
                      f"num_layers={model_config.get('num_layers', 3)})")
            return model.to(DEVICE)
        elif dataset_name == "Pubmed":
            model = PubmedGAT(
                num_features,
                model_config.get('hidden_dim', 8),
                num_classes,
                heads=model_config.get('num_heads', 8),
                dropout=model_config.get('dropout', 0.6),
                num_layers=model_config.get('num_layers', 2),
                normalization=model_config.get('normalization', 'none')
            )
            print(f"Model: PubmedGAT(hidden_dim={model_config.get('hidden_dim', 8)}, "
                  f"num_heads={model_config.get('num_heads', 8)}, "
                  f"num_layers={model_config.get('num_layers', 2)})")
            return model.to(DEVICE)
        else:
            model = GAT(
                num_features,
                model_config.get('hidden_dim', 8),
                num_classes,
                heads=model_config.get('num_heads', 8),
                dropout=model_config.get('dropout', 0.6),
                num_layers=model_config.get('num_layers', 2),
                normalization=model_config.get('normalization', 'none')
            )
            print(f"Model: GAT(hidden_dim={model_config.get('hidden_dim', 8)}, "
                  f"num_heads={model_config.get('num_heads', 8)}, "
                  f"num_layers={model_config.get('num_layers', 2)})")
            return model.to(DEVICE)

    else:
        raise ValueError(f"Unsupported model type: {model_type}")

def initialize_clients(full_data, dataset, clients_data, model_type, cfg, device):
    """
    Initialize FL clients with their respective subgraphs.

    Args:
        full_data: Full graph (used for global evaluation, stays on CPU)
        dataset: Dataset object
        clients_data: List of subgraphs, one per client
        model_type: Type of model to use
        cfg: Configuration
        device: Device to use
    """
    DEVICE = device

    # Log what we're actually passing to clients (only in debug mode)
    debug = cfg.get("debug", False) if cfg else False
    if debug:
        print(f"\n=== CLIENT DATA LOADING ===")
        print(f"Full graph size: {full_data.num_nodes} nodes")
        print(f"Number of clients: {len(clients_data)}")
        for i, client_subgraph in enumerate(clients_data):
            if is_shard_ref(client_subgraph):
                print(
                    f"Client {i} shard: {client_subgraph.num_nodes} nodes, "
                    f"{client_subgraph.num_features} features, {client_subgraph.path}"
                )
            else:
                print(f"Client {i} subgraph: {client_subgraph.num_nodes} nodes, {client_subgraph.x.shape[1]} features")
        print(f"===========================\n")

    def _client_num_gpus():
        explicit = cfg.get("client_num_gpus", None) if hasattr(cfg, "get") else None
        if explicit is not None:
            return float(explicit)

        resolved_device = resolve_torch_device(DEVICE)
        if resolved_device.type != "cuda":
            return 0

        # Reserve GPU per actor based on total clients so all actors can be
        # created upfront. Training concurrency is controlled separately by the
        # server's max_concurrent_clients batching — using max_concurrent here
        # causes deadlock when max_concurrent < num_clients (actors hold resources
        # they can't all get simultaneously).
        return 1.0 / max(1, len(clients_data))

    client_num_gpus = _client_num_gpus()
    if debug:
        print(f"Client Ray num_gpus reservation: {client_num_gpus}")

    # IMPORTANT: Pass the SUBGRAPH to each client, not the full graph
    client_actor = FLClient.options(num_gpus=client_num_gpus)
    return [client_actor.remote(client_subgraph, dataset, i, cfg, device, model_type)
            for i, client_subgraph in enumerate(clients_data)]


def _client_data_num_features(client_data) -> int:
    if is_shard_ref(client_data):
        return int(client_data.num_features)
    return int(client_data.x.size(1))


def _client_data_test_count(client_data) -> int:
    if is_shard_ref(client_data):
        return int(client_data.test_count)
    try:
        return int(client_data.test_mask.sum())
    except Exception:
        return 0


def _load_client_data_if_ref(client_data):
    return client_data.load() if is_shard_ref(client_data) else client_data

def load_data(
    data_loading_option,
    num_clients,
    beta,
    dataset_name,
    device,
    hop=1,
    fulltraining_flag=False,
    config=None,
    timing_sink=None,
    materialized_inputs=None,
):
    """
    Args:
        dat_loading_option: full_dataset, split_dataset, split_dataset_with_khop, split_dataset_with_feature_prop
        num_clients: number of clients
        beta: beta for dirichlet distribution
        dataset_name: name of the dataset
        hop: number of hops for k-hop subgraph
        imputation_method: zero, propagation, full
        fulltraining_flag: if True, use full training
        config: Configuration dictionary from YAML file (optional)
    """

    # Canonical method IDs -> internal loader keys, via src.fedgnn.methods.
    if data_loading_option in PRIMARY_METHODS:
        data_loading_option = method_spec(data_loading_option).loader_key
    kh_options = ({s.loader_key for s in METHOD_REGISTRY.values()} | LEGACY_PROPAGATION_MODES) - {"zero_hop"}

    if data_loading_option == "full_dataset":
        t0 = time.time()
        out = load_dataset(
            dataset_name, device, config=config, materialized_inputs=materialized_inputs
        )
        if timing_sink is not None:
            timing_sink["dataset_load_s"] = timing_sink.get("dataset_load_s", 0.0) + time.time() - t0
        return out
    elif data_loading_option == "zero_hop":
        return load_and_split(
            dataset_name,
            device,
            num_clients,
            beta,
            config=config,
            timing_sink=timing_sink,
            materialized_inputs=materialized_inputs,
        )

    elif data_loading_option in kh_options:
        return load_and_split_with_khop(
            dataset_name,
            device,
            num_clients,
            beta,
            hop=hop,
            imputation_method=data_loading_option,
            fulltraining_flag=fulltraining_flag,
            config=config,
            timing_sink=timing_sink,
            materialized_inputs=materialized_inputs,
        )
    else:
        raise ValueError(
            f"Unknown data loading option: {data_loading_option!r}. Known: {sorted(PRIMARY_METHODS | kh_options)}."
        )


def _test_server_on_test_data(server, test_data):
    """Evaluate the aggregated server model on preprocessed client test graphs.

    Federated methods train on client-local graph objects whose features may be
    zeroed, imputed, propagated, or augmented. Testing the aggregated model on
    those same objects keeps evaluation on the same input distribution as
    training. Return macro, micro, and per-client accuracies.
    """
    values = []
    total_correct = 0.0
    total_test_nodes = 0

    for test_graph in test_data:
        loaded_graph = None
        try:
            loaded_graph = _load_client_data_if_ref(test_graph)
            acc = server.test_global_model(loaded_graph)
            if hasattr(acc, "detach") and hasattr(acc, "cpu"):
                acc = acc.detach().cpu().item()
            acc = float(acc)
        except Exception as exc:
            print(f"Warning: server test on client graph failed: {exc}")
            acc = float("nan")
        values.append(acc)

        try:
            n_test = _client_data_test_count(test_graph)
        except Exception:
            n_test = 0
        if n_test > 0 and not np.isnan(acc):
            total_test_nodes += n_test
            total_correct += acc * n_test
        del loaded_graph

    macro = float(np.nanmean(values)) if values else float("nan")
    micro = total_correct / total_test_nodes if total_test_nodes > 0 else float("nan")
    return macro, micro, values


def run_with_server(
    dataset_name,
    num_clients,
    beta,
    data_loading_option,
    model_type,
    cfg,
    device,
    hop=1,
    fulltraining_flag=False,
    telemetry: TelemetryCollector | None = None,
    durability_bundle=None,
    materialized_inputs=None,
):
    DEVICE = device
    clients = []
    server = None
    clients_data = None
    test_data = None
    data = None
    model = None

    # Get debug flag from config
    debug = cfg.get("debug", False)

    if debug:
        print(f"data_loading_option: {data_loading_option}")

    import time

    timing_sink: dict = {}
    _t_partition_start = time.time()
    data_loading_device = _resolve_data_loading_device(DEVICE, cfg)
    data, dataset, clients_data, test_data = load_data(
        data_loading_option,
        num_clients,
        beta,
        dataset_name,
        device=data_loading_device,
        hop=hop,
        fulltraining_flag=fulltraining_flag,
        config=cfg,
        timing_sink=timing_sink,
        materialized_inputs=materialized_inputs,
    )
    _partition_secs = time.time() - _t_partition_start
    if telemetry is not None:
        telemetry.merge_loader_timings(timing_sink)
        telemetry.note_peaks()

    # Move full graph to CPU only when not keeping data on GPU
    if not cfg.get("keep_data_on_gpu", False):
        data = data.to(torch.device("cpu"))

    # Clear GPU memory after all data preprocessing is complete
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    if debug:
        print(f"partition_time_s: {round(_partition_secs, 2)}")
        print(f"GPU memory freed after preprocessing")
        # Debug: device and feature dims to ensure tensors are on the expected device
        try:
            if is_shard_ref(clients_data[0]):
                print("client[0] shard:", clients_data[0].path)
                print("client[0] feature_dim:", clients_data[0].num_features)
            else:
                print("client[0] device:", clients_data[0].x.device, clients_data[0].edge_index.device)
                print("client[0] feature_dim:", clients_data[0].x.size(1))
            print("config.use_pe:", cfg.get("use_pe"), "num_iterations:", cfg.get("num_iterations"), "feature_prop_device:", cfg.get("feature_prop_device"))
            print("data_loading_option:", data_loading_option, "hop:", hop, "num_clients:", num_clients)
        except Exception as _dbg_e:
            print("debug_print_error:", _dbg_e)
    test_data = clients_data

    if debug:
        print("\n=== DATA LOADING SUMMARY ===")
        print(f"Full graph: {data.num_nodes} nodes, {data.edge_index.shape[1]} edges")
        print(f"Number of client subgraphs: {len(clients_data)}")
        if is_shard_ref(clients_data[0]):
            print(f"First client shard: nodes={clients_data[0].num_nodes}, features={clients_data[0].num_features}")
        else:
            print(f"First client subgraph shape: {clients_data[0].x.shape}")
        print(f"Dataset: {dataset}")
        print(f"Device: {DEVICE}")

        # IMPORTANT: Keep full graph on CPU for now - only used for global testing
        # Each client already receives their subgraph
        print(f"\nFull graph device (before): {data.x.device}")
        # NOTE: Commenting this out to save GPU memory - full graph only needed for global testing
        # data = data.to(DEVICE)
        print(f"Full graph staying on CPU to save GPU memory")
        print("===========================\n")
    input_dim = _client_data_num_features(clients_data[0])

    rounds = cfg['num_rounds']

    # C5: if a model_init seed is set, seed the global RNGs right before the
    # server-side model is instantiated so that the initial weights (which
    # get broadcast to every client at round -1 via Server.__init__) are
    # deterministic. `model_init_seed` is the explicit stream this run's
    # materialized `model_init_hash` was computed from
    # (see experiments/materialization.py::model_init_hash); `experiment_seed`
    # remains a fallback for legacy, non-canonical configs. The reseed is
    # scoped with fork_global_rng() so model construction depends only on
    # this seed -- never on how many other RNG draws happened first -- and so
    # it cannot leak forward into client training / dataloader draws.
    # No-op when no seed is configured (default / legacy).
    _model_init_seed = cfg.get("model_init_seed") if hasattr(cfg, "get") else None
    if _model_init_seed is None:
        _model_init_seed = cfg.get("experiment_seed") if hasattr(cfg, "get") else None

    # Server model stays on CPU: it only aggregates weights and tests on CPU data.
    # All CUDA compute happens inside Ray worker actors (FLClient). Keeping the
    # server on CPU avoids the CUDA driver fork-safety issue (driver process
    # cannot use CUDA after Ray has spawned CUDA-enabled workers).
    _t_actor = time.time()
    _model_init_rng_scope = fork_global_rng() if _model_init_seed is not None else None
    if _model_init_rng_scope is not None:
        _model_init_rng_scope.__enter__()
        try:
            seed_all(int(_model_init_seed))
        except Exception as _e:
            print(f"[run] Warning: failed to apply model_init_seed={_model_init_seed!r}: {_e}")
    try:
        model = instantiate_model(model_type, input_dim, dataset.num_classes, "cpu", dataset_name, cfg)
    finally:
        if _model_init_rng_scope is not None:
            _model_init_rng_scope.__exit__(None, None, None)
    observed_scientific_hashes = None
    if materialized_inputs is not None:
        from src.fedgnn.experiments.materialization import (
            effective_method_hash,
            graph_hash,
            hash_model_state,
            topology_hash,
        )

        observed_scientific_hashes = dict(materialized_inputs.scientific_hashes)
        observed_scientific_hashes["graph_hash"] = graph_hash(
            full_topology_hash=topology_hash(data),
            partition_digest=observed_scientific_hashes["partition_hash"],
            method=data_loading_option,
            hop=hop,
        )
        observed_scientific_hashes["effective_method_hash"] = effective_method_hash(
            data_loading_option, cfg
        )
        observed_scientific_hashes["model_init_hash"] = hash_model_state(model)
        if observed_scientific_hashes != materialized_inputs.scientific_hashes:
            mismatches = {
                key: {
                    "expected": materialized_inputs.scientific_hashes.get(key),
                    "observed": observed_scientific_hashes.get(key),
                }
                for key in sorted(set(observed_scientific_hashes) | set(materialized_inputs.scientific_hashes))
                if observed_scientific_hashes.get(key) != materialized_inputs.scientific_hashes.get(key)
            }
            raise RuntimeError(f"materialized scientific hash mismatch before training: {mismatches}")
    clients = initialize_clients(data, dataset, clients_data, model_type, cfg, DEVICE)
    server = Server(clients, model, "cpu", cfg)
    _actor_init_secs = time.time() - _t_actor
    if telemetry is not None:
        telemetry.add_phase("actor_init", _actor_init_secs)
        telemetry.set_model_and_comm(server.model, len(clients), int(cfg.get("num_rounds", 0) or 0))
        telemetry.note_peaks()

    # Partition + memory statistics (logged once per experiment, before training)
    from src.fedgnn.utils.partition_stats import compute_partition_stats, print_partition_stats
    _partition_stats = compute_partition_stats(data, clients_data)
    try:
        _mem_stats = ray.get([c.get_memory_stats.remote() for c in clients], timeout=15)
    except Exception:
        _mem_stats = None
    print_partition_stats(_partition_stats, data, _mem_stats)

    try:
        train_results = []
        best_eval_acc = 0
        patience = 0
        patience_threshold = cfg.get("early_stopping_patience", 10)
        best_eval_loss = float('inf')

        import copy
        # The strict-config check validates that this key is *known*, but not
        # that its value is. A typo such as "best_val" used to fall through the
        # `== "best_validation"` test below and silently report terminal-round
        # weights instead of the best-validation checkpoint.
        evaluation_checkpoint = cfg.get("evaluation_checkpoint", "best_validation")
        if evaluation_checkpoint not in ("best_validation", "terminal"):
            raise ValueError(
                f"Unknown evaluation_checkpoint={evaluation_checkpoint!r}; "
                "expected 'best_validation' or 'terminal'."
            )
        best_state_dict = copy.deepcopy(server.model.state_dict())
        best_round = 0

        # Per-FL-round convergence history (backward-compatible opt-in).  The
        # metrics recorded here are already computed by Server.train_clients,
        # so `log_per_round: true` is free.  `log_global_test_per_round: true`
        # adds one extra full-graph test pass per round -- off by default.
        log_per_round = bool(cfg.get("log_per_round", False))
        log_global_test_per_round = bool(cfg.get("log_global_test_per_round", False))
        round_history = []
        early_stopped_at = None

        _t_train_start = time.time()
        for i in range(rounds):
            _t_round_start = time.time()
            results = server.train_clients(i)
            train_results.append(results[0])
            avg_eval_acc = results[1]
            avg_eval_loss = results[2]

            improved = False
            if avg_eval_acc > best_eval_acc:
                best_eval_acc = avg_eval_acc
                improved = True
            if avg_eval_loss < best_eval_loss:
                best_eval_loss = avg_eval_loss
                improved = True
            patience = 0 if improved else patience + 1

            if improved:
                best_state_dict = copy.deepcopy(server.model.state_dict())
                best_round = i

            if log_per_round:
                def _to_float(x):
                    if hasattr(x, "detach") and hasattr(x, "cpu"):
                        try:
                            return float(x.detach().cpu().item())
                        except Exception:
                            return float("nan")
                    try:
                        return float(x)
                    except Exception:
                        return float("nan")

                import math as _math
                _best_loss = float(best_eval_loss)
                if _math.isinf(_best_loss) or _math.isnan(_best_loss):
                    _best_loss = None  # keep JSON standards-compliant
                rec = {
                    "fl_round": int(i),
                    "avg_client_val_acc": _to_float(avg_eval_acc),
                    "avg_client_val_loss": _to_float(avg_eval_loss),
                    "best_eval_acc_so_far": float(best_eval_acc),
                    "best_eval_loss_so_far": _best_loss,
                    "patience": int(patience),
                    "round_time_s": round(time.time() - _t_round_start, 3),
                }
                if log_global_test_per_round:
                    try:
                        if len(server.clients) == 1:
                            _global_acc = server.test_global_model(data)
                            rec["global_test_acc"] = _to_float(_global_acc)
                            rec["global_test_surface"] = "full_graph"
                        else:
                            _macro, _micro, _ = _test_server_on_test_data(server, test_data)
                            rec["global_test_acc"] = float(_micro)
                            rec["global_test_acc_macro"] = float(_macro)
                            rec["global_test_surface"] = "client_test_graphs"
                    except Exception as _gt_e:
                        rec["global_test_acc"] = None
                        rec["global_test_error"] = repr(_gt_e)
                round_history.append(rec)

            if durability_bundle is not None:
                try:
                    _dur_rec = rec if log_per_round else {
                        "fl_round": int(i),
                        "avg_client_val_acc": float(avg_eval_acc) if hasattr(avg_eval_acc, "__float__") else None,
                        "best_eval_acc_so_far": float(best_eval_acc),
                        "patience": int(patience),
                        "round_time_s": round(time.time() - _t_round_start, 3),
                    }
                    durability_bundle.round(_dur_rec)
                except Exception:
                    pass

            if patience >= patience_threshold:
                print(f"Early stopping triggered at round {i}")
                early_stopped_at = i
                break

            # Memory clearing every N rounds to prevent accumulation
            if (i + 1) % 50 == 0:
                torch.cuda.empty_cache()
                gc.collect()
                print(f"  [Memory cleanup at round {i + 1}]")

        _train_secs = time.time() - _t_train_start

        # Checkpoint selection restoration
        if evaluation_checkpoint == "best_validation" and best_state_dict is not None:
            print(f"[Checkpoint] Restoring best validation model weights from round {best_round} (acc={best_eval_acc:.4f}, loss={best_eval_loss:.4f})")
            server.model.load_state_dict(best_state_dict)
            server.broadcast_params(best_round, sync=True)
        else:
            print(f"[Checkpoint] Using terminal weights from round {len(train_results)-1}")
        if telemetry is not None:
            telemetry.add_phase("train", _train_secs)
            telemetry.note_peaks()
        if debug:
            print(f"training_time_s: {round(_train_secs, 2)}")
        log_training_results(train_results, debug=debug)

        _t_eval = time.time()
        eval_results = server.evaluate_clients()
        log_evaluation_results(eval_results, debug=debug)

        training_results = ray.get([client.get_loss_acc.remote() for client in server.clients])
        save_results_to_csv(training_results)

        are_params_identical = compare_model_parameters(server.model, server.clients, debug=debug)
        if debug:
            print(f"\nAll model parameters are identical: {are_params_identical}")

        # C2: Recompute PE on global graph if configured. Multi-client runs no
        # longer use the raw full graph as their primary global test surface;
        # the aggregated model is tested on preprocessed client graphs below.
        use_pe_val = cfg.get("use_pe")
        try:
            from omegaconf import ListConfig
            pe_sequence_types = (list, tuple, ListConfig)
        except Exception:
            pe_sequence_types = (list, tuple)
        if isinstance(use_pe_val, pe_sequence_types):
            use_pe_val = use_pe_val[0] if use_pe_val else False
        if cfg.get("global_eval_pe_mode", "local") == "global_compute" and use_pe_val:
            from src.fedgnn.data.positional_encoding import generate_rfp_encoding
            pe_seed = cfg.get("positional_encoding_seed")
            if pe_seed is None:
                pe_seed = cfg.get("experiment_seed")
            print(f"[C2] Recomputing RFP on global graph before test_global_model")
            original_feature_dim = getattr(data, "original_feature_dim", None)
            if original_feature_dim is None and clients_data and hasattr(clients_data[0], "original_feature_dim"):
                original_feature_dim = int(clients_data[0].original_feature_dim)
            if original_feature_dim is not None and data.x.size(1) > int(original_feature_dim):
                base_features = data.x[:, :int(original_feature_dim)]
            else:
                base_features = data.x
            rfp = generate_rfp_encoding(
                data.edge_index, data.num_nodes,
                r=cfg.get("pe_r", 64), P=cfg.get("pe_P", 16),
                normalize=cfg.get("normalize", "qr"),
                device=str(DEVICE),
                seed=int(pe_seed) if pe_seed is not None else None,
                qr_max_nodes=cfg.get("rfp_qr_max_nodes", 50000),
            )
            orig_features = torch.nn.functional.normalize(base_features.to(DEVICE), p=2, dim=1)
            rfp_norm = torch.nn.functional.normalize(rfp, p=2, dim=1) * 0.5
            data.x = torch.cat([orig_features, rfp_norm], dim=1)

        # Evaluate: ensure consistency for single-client runs by testing both on the same global graph
        # Use batched testing when max_concurrent_clients is set to avoid memory issues
        max_concurrent = cfg.get("max_concurrent_clients", None)
        use_batched = max_concurrent is not None and max_concurrent > 0

        if len(server.clients) == 1:
            global_test_surface = "full_graph"
            test_results = server.test_global_model(data)
            if use_batched:
                client_test_results = server.test_clients_batched([data], max_concurrent)
            else:
                client_test_results = ray.get([client.test.remote(data) for client in server.clients])
        else:
            global_test_surface = "client_test_graphs"
            global_test_macro, global_test_micro, global_test_values = _test_server_on_test_data(
                server, test_data
            )
            test_results = global_test_micro
            if use_batched:
                client_test_results = server.test_clients_batched(test_data, max_concurrent)
            else:
                client_test_results = ray.get([client.test.remote(test) for client, test in zip(server.clients, test_data)])

        # Debug: verify masks and cross-accuracy when single client
        if debug:
            try:
                if len(server.clients) == 1:
                    print("\n=== DEBUG: Single-client cross-check ===")
                    try:
                        print("Global test nodes:", int(data.test_mask.sum()))
                        print("Client0 test nodes:", _client_data_test_count(test_data[0]))
                    except Exception as _dbg_e0:
                        print("debug_mask_error:", _dbg_e0)
                    try:
                        server_on_client = server.test_global_model(test_data[0])
                        client_on_global = ray.get([server.clients[0].test.remote(data)])[0]
                        print(f"Server model on client graph acc: {server_on_client}")
                        print(f"Client model on global graph acc: {client_on_global}")
                    except Exception as _dbg_e1:
                        print("debug_cross_eval_error:", _dbg_e1)
                    print("=== END DEBUG ===\n")
            except Exception as _dbg_e2:
                print("debug_section_error:", _dbg_e2)

        # Log test results to wandb - use proper step value instead of -1
        final_round = rounds  # Use the total number of rounds as the step
        log_test_metrics(test_results, client_test_results, current_global_epoch=final_round)

        def _metric_to_float(value):
            if hasattr(value, "detach") and hasattr(value, "cpu"):
                value = value.detach().cpu().item()
            return float(value)

        client_test_values = []
        for result in client_test_results:
            try:
                client_test_values.append(_metric_to_float(result))
            except Exception:
                client_test_values.append(float('nan'))

        average_results = float(np.nanmean(client_test_values)) if client_test_values else float('nan')

        # C4: also compute micro-averaged accuracy weighted by test set size
        total_correct = 0
        total_test_nodes = 0
        for acc, td in zip(client_test_values, test_data):
            try:
                n = _client_data_test_count(td)
            except Exception:
                n = 0
            if n > 0 and not np.isnan(acc):
                total_test_nodes += n
                total_correct += acc * n
        global_test_acc_micro = total_correct / total_test_nodes if total_test_nodes > 0 else float('nan')

        print(f"Client test acc (macro): {average_results:.4f}")
        print(f"Client test acc (micro): {global_test_acc_micro:.4f}")
        print(f"Global test acc ({global_test_surface}): {test_results}")

        _eval_secs = time.time() - _t_eval
        if telemetry is not None:
            telemetry.add_phase("eval", _eval_secs)
            telemetry.note_peaks()
            # Collect actor-side peak GPU; this is more accurate than the driver peak
            # because all CUDA training runs inside Ray worker processes.
            try:
                _actor_peaks = ray.get(
                    [c.get_peak_gpu_mb.remote() for c in server.clients],
                    timeout=10,
                )
                valid_peaks = [p for p in _actor_peaks if p is not None]
                if valid_peaks:
                    telemetry.actor_peak_gpu_mb = max(valid_peaks)
                    telemetry.actor_peak_gpu_mb_per_client = valid_peaks
            except Exception:
                pass

        # Extra per-repetition summary (backward-compatible: legacy callers that
        # only unpack (global, client) still work because the two extra values
        # are ignored when the caller does a 2-tuple unpack inside a try.  The
        # in-tree caller (``main_experiment`` below) has been updated to accept
        # all four values.
        run_extras = {
            "round_history": round_history,
            "rounds_executed": len(train_results),
            "early_stopped_at": early_stopped_at,
            "training_time_s": round(_train_secs, 3),
            "partition_time_s": round(_partition_secs, 3),
            "client_test_acc_micro": float(global_test_acc_micro),
            "global_test_surface": global_test_surface,
            "best_eval_acc": float(best_eval_acc),
            "loader_timing_sink_sec": dict(timing_sink),
            "evaluation_checkpoint": evaluation_checkpoint,
            "best_round": int(best_round),
            "partition_stats": {
                k: v for k, v in _partition_stats.items()
                if k != 'client_stats'  # keep JSON compact; per-client table is in logs
            },
            "partition_stats_per_client": _partition_stats.get('client_stats', []),
            "scientific_hashes": observed_scientific_hashes,
        }

        # Resolve effective propagation modes
        effective_modes = set()
        if data_loading_option == "diffusion":
            from src.fedgnn.data.propagation import resolve_effective_mode
            for cd in (clients_data if clients_data is not None else []):
                if hasattr(cd, "num_nodes"):
                    n_nodes = cd.num_nodes
                    n_edges = cd.num_edges if hasattr(cd, "num_edges") else cd.edge_index.size(1)
                elif hasattr(cd, "load"): # ClientShardRef
                    n_nodes = cd.num_nodes
                    n_edges = cd.num_edges
                else:
                    n_nodes = 0
                    n_edges = 0
                effective_modes.add(resolve_effective_mode("diffusion", n_nodes, n_edges, cfg))
        else:
            effective_modes.add(data_loading_option)
        run_extras["effective_propagation_modes"] = list(effective_modes)
        run_extras["requested_propagation_mode"] = data_loading_option
        if len(server.clients) > 1:
            run_extras["global_test_acc_macro"] = float(global_test_macro)
            run_extras["global_test_client_values"] = global_test_values
        return test_results, average_results, run_extras
    finally:
        # Terminate actors gracefully so their Python-side tensors are released
        # before Ray tears the worker process down.
        for client in clients:
            try:
                ray.get(client.__ray_terminate__.remote())
            except Exception:
                try:
                    ray.kill(client, no_restart=True)
                except Exception:
                    pass
        del server, clients, clients_data, test_data, data, model
        torch.cuda.empty_cache()
        gc.collect()

def main_experiment(
    clients_num,
    beta,
    data_loading_option,
    model_type,
    cfg,
    dataset_name = "Cora",
    hop = 1,
    fulltraining_flag = False,
    manage_ray_lifecycle = True,
    durability_bundle = None,
    materialized_inputs=None,
):
    # Device configuration: read from config, default to auto
    device_cfg = cfg.get("device", "auto")
    DEVICE = resolve_torch_device(device_cfg)
    using_cuda_device = DEVICE.type == "cuda"
    test_results = []
    client_test_results = []

    # Get debug flag from config
    debug = cfg.get("debug", False)

    if debug:
        print(f"DEVICE: {DEVICE}")
    repetitions = cfg.get("repetitions", 1)
    num_iterations = cfg.get("num_iterations", 50)

    # Canonical execution never changes the requested scientific condition.
    effective_clients = clients_num

    telemetry_coll = TelemetryCollector()
    observed_scientific_hashes = None

    _dur = durability_bundle  # shorthand; may be None

    results_data = {
        "experiment_config": {
            "device": str(DEVICE),
            "data_loading_option": data_loading_option,
            "model_type": model_type,
            "dataset": dataset_name,
            "num_clients": clients_num,
            "requested_num_clients": clients_num,
            "effective_num_clients": effective_clients,
            "beta": beta,
            "hop": hop,
            "fulltraining_flag": fulltraining_flag,
            "use_pe": cfg.get("use_pe"),
            "experiment_seed": cfg.get("experiment_seed"),
        },
        "rounds": []
    }

    if debug:
        print(f"Data loading option is {data_loading_option}")
        print(f"Model type is {model_type}")

    ray_was_initialized = ray.is_initialized()
    try:
        ensure_ray_initialized(cfg, using_cuda_device)

        if _dur is not None:
            _dur.event({"kind": "experiment_start", "dataset": dataset_name,
                        "data_loading": data_loading_option, "model": model_type,
                        "clients": effective_clients, "rounds": cfg.get("num_rounds"),
                        "repetitions": cfg.get("repetitions")})

        if using_cuda_device and torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except RuntimeError:
                pass

        # Adaptive device state — may flip to CPU after rep 0 if OOM or too slow
        _adaptive = cfg.get("adaptive_device", False)
        _adaptive_threshold = cfg.get("adaptive_time_threshold_sec", 120)
        _device_switched = False

        best_eval_acc_across_reps = None
        successful_reps: list[int] = []
        failed_reps: list[int] = []

        for i in range(cfg.get("repetitions", 5)):
            try:
                # Clear CUDA cache before each iteration
                if using_cuda_device and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

                # Force synchronization for memory-intensive operations
                if using_cuda_device and torch.cuda.is_available():
                    try:
                        torch.cuda.synchronize()
                    except RuntimeError as e:
                        print(f"[run] WARNING: cuda.synchronize failed ({e}), clearing state and continuing")
                        torch.cuda.empty_cache()
                    torch.cuda.empty_cache()

                # Between reps, give Ray worker processes time to fully release
                # their GPU contexts before new actors are spawned.  Without this
                # pause, fragmented CUDA memory from the previous rep's workers
                # can cause a transient OOM during the next rep's actor __init__.
                if i > 0 and using_cuda_device and torch.cuda.is_available():
                    time.sleep(5)
                    torch.cuda.empty_cache()


                run_config = {
                    "dataset": dataset_name,
                    "model": model_type,
                    "data_loading": data_loading_option,
                    "num_clients": cfg.get("num_clients"),
                    "num_rounds": cfg.get("num_rounds"),
                    "epochs": cfg.get("epochs"),
                    "beta": cfg.get("beta"),
                    "lr": cfg.get("lr"),
                    "optimizer": cfg.get("optimizer"),
                    "decay": cfg.get("decay"),
                    "hop": cfg.get("hop"),
                    "fulltraining_flag": cfg.get("fulltraining_flag"),
                    "use_pe": cfg.get("use_pe"),
                    "pe_r": cfg.get("pe_r"),
                    "pe_P": cfg.get("pe_P"),
                    "normalize": cfg.get("normalize"),
                    "run_index": i+1,
                    "num_iterations": cfg.get("num_iterations"),
                    "experiment_seed": cfg.get("experiment_seed"),
                }
                # Get wandb configuration from cfg
                use_wandb = cfg.get("use_wandb", True)  # Default to True for backward compatibility
                wandb_project = cfg.get("wandb_project", "FGL3")
                wandb_entity = cfg.get("wandb_entity", None)
                wandb_mode = cfg.get("wandb_mode", "online")

                initialize_wandb(
                    project=wandb_project,
                    entity=wandb_entity,
                    config=run_config,
                    group=f"{model_type}_{dataset_name}_{data_loading_option}",
                    mode=wandb_mode,
                    use_wandb=use_wandb
                )
                current_cfg = cfg.copy()

                # C5: derive per-repetition seed from experiment_seed (legacy
                # fallback stream) and from each explicit seed stream that
                # used to be derived from it, so repeated (non-canonical,
                # repetitions>1) runs keep varying every stream together.
                # Canonical runs always use repetitions=1, so this is a no-op
                # (i == 0) on the paired-comparison path.
                base_seed = cfg.get("experiment_seed")
                if base_seed is not None:
                    current_cfg["experiment_seed"] = int(base_seed) + i
                for _seed_key in (
                    "data_split_seed", "model_init_seed",
                    "client_training_seed", "dataloader_seed",
                    "positional_encoding_seed",
                ):
                    _base = cfg.get(_seed_key)
                    if _base is not None:
                        current_cfg[_seed_key] = int(_base) + i

                # Only process wandb config if wandb is enabled and initialized
                if use_wandb and wandb.run is not None:
                    print(f"Wandb config is set to: {wandb.config}")
                    print(wandb.config)
                    for key in wandb.config:
                        current_cfg[key] = wandb.config[key]
                    run_name = f"{model_type}_{dataset_name}_{current_cfg.get('optimizer')}_lr{current_cfg.get('lr')}_decay{current_cfg.get('decay')}_beta{current_cfg.get('beta')}_run{i+1}"
                    wandb.run.name = run_name

                # Clear memory before each experiment
                from src.fedgnn.utils.memory import clear_memory_aggressive, log_memory_usage
                log_memory_usage("before experiment")
                clear_memory_aggressive()

                _rep_start = time.time()
                try:
                    _rws_out = run_with_server(
                        dataset_name,
                        effective_clients,
                        beta,
                        data_loading_option,
                        model_type,
                        current_cfg,
                        DEVICE,
                        hop=hop,
                        fulltraining_flag=fulltraining_flag,
                        telemetry=telemetry_coll,
                        durability_bundle=_dur,
                        materialized_inputs=materialized_inputs,
                    )
                except torch.cuda.OutOfMemoryError:
                    _gb_free = torch.cuda.get_device_properties(0).total_memory / 1e9
                    print(f"[OOM] GPU OOM on rep {i+1} (GPU total: {_gb_free:.1f} GB) — failing hard, no CPU fallback")
                    raise

                _rep_secs = time.time() - _rep_start

                # After rep 0: check timing and switch to CPU if too slow on GPU
                if i == 0 and _adaptive and not _device_switched and current_cfg.get("keep_data_on_gpu", False):
                    if _rep_secs > _adaptive_threshold:
                        print(f"[adaptive] Rep 1 took {_rep_secs:.0f}s > threshold {_adaptive_threshold}s "
                              f"— switching to CPU for remaining reps")
                        cfg["keep_data_on_gpu"] = False
                        _device_switched = True
                    else:
                        print(f"[adaptive] Rep 1 took {_rep_secs:.0f}s — GPU is fast enough, keeping on GPU")

                # Backward-compatible unpack
                if isinstance(_rws_out, tuple) and len(_rws_out) >= 3:
                    global_results, client_results, run_extras = _rws_out[0], _rws_out[1], _rws_out[2] or {}
                else:
                    global_results, client_results = _rws_out
                    run_extras = {}

                # Clear memory after experiment
                log_memory_usage("after experiment")
                clear_memory_aggressive()

                # Check if results are valid
                if global_results is None or client_results is None:
                    print(f"Warning: Round {i+1} returned None results, skipping...")
                    failed_reps.append(i + 1)
                    continue

                test_results.append(global_results)
                client_test_results.append(client_results)
                successful_reps.append(i + 1)
                if debug:
                    print(f"Round {i+1} is complete")

                rep_record = {
                    "round": i+1,
                    "global_result": float(global_results),
                    "client_result": float(client_results),
                    "experiment_seed": current_cfg.get("experiment_seed"),
                }
                # Embed per-FL-round convergence curve + timing if the inner
                # loop recorded one.  Keeps legacy key shape intact.
                if run_extras:
                    if run_extras.get("round_history"):
                        rep_record["round_history"] = run_extras["round_history"]
                    for _k in ("rounds_executed", "early_stopped_at",
                               "training_time_s", "partition_time_s",
                               "client_test_acc_micro", "global_test_surface",
                               "global_test_acc_macro", "global_test_client_values",
                               "best_eval_acc", "loader_timing_sink_sec",
                               "evaluation_checkpoint", "best_round",
                               "effective_propagation_modes", "requested_propagation_mode"):
                        if _k in run_extras:
                            rep_record[_k] = run_extras[_k]
                if run_extras.get("scientific_hashes") is not None:
                    current_hashes = dict(run_extras["scientific_hashes"])
                    if observed_scientific_hashes is not None and current_hashes != observed_scientific_hashes:
                        raise RuntimeError("scientific inputs changed between repetitions")
                    observed_scientific_hashes = current_hashes
                if run_extras.get("best_eval_acc") is not None:
                    try:
                        _be = float(run_extras["best_eval_acc"])
                        best_eval_acc_across_reps = (
                            _be if best_eval_acc_across_reps is None else max(best_eval_acc_across_reps, _be)
                        )
                    except (TypeError, ValueError):
                        pass
                results_data["rounds"].append(rep_record)

                if _dur is not None:
                    try:
                        _dur.repetition({
                            "rep": i + 1,
                            "global_result": float(global_results),
                            "client_result": float(client_results),
                            "best_eval_acc": run_extras.get("best_eval_acc"),
                            "rounds_executed": run_extras.get("rounds_executed"),
                            "early_stopped_at": run_extras.get("early_stopped_at"),
                        })
                    except Exception:
                        pass

                # Log individual run results before finishing (only if wandb is enabled)
                if use_wandb and wandb.run is not None:
                    wandb.log({
                        "run_global_test_result": global_results,
                        "run_client_test_result": client_results                })

                if use_wandb:
                    wandb.finish()
            except Exception as e:
                print(f"Error in round {i+1}: {e}")
                import traceback
                traceback.print_exc()
                failed_reps.append(i + 1)
                if _dur is not None:
                    try:
                        _dur.event({"kind": "rep_failed", "rep": i + 1, "error": repr(e)})
                    except Exception:
                        pass
                # Clear resources even if there's an error
                torch.cuda.empty_cache()
                gc.collect()
                continue

        print(f"The global test results: {test_results}")
        print(f"The client test results: {client_test_results}")
        print(f"Successful reps: {successful_reps}, failed reps: {failed_reps}")

        if not successful_reps:
            raise RuntimeError(
                f"All {len(failed_reps)} repetitions failed for "
                f"{dataset_name}/{data_loading_option}/{model_type}. "
                "No valid results produced."
            )

        _rep_status = (
            "success" if not failed_reps
            else "partial_failed"
        )

        average_global_results = np.nanmean(test_results)
        average_client_results = np.nanmean(client_test_results)

        std_global = np.nanstd(test_results)
        std_client = np.nanstd(client_test_results)

        print(f"The average global test results: {average_global_results}")
        print(f"The average client test results: {average_client_results}")
        print(f"The standard deviation global is: {std_global}")
        print(f"The standard deviation client is: {std_client}")

        # Note: Final summary logging moved to before wandb.finish() in the loop above
        # This prevents logging after the wandb run has already been finished



        results_data["summary"] = {
            "global_results": [float(x) for x in test_results],
            "client_results": [float(x) for x in client_test_results],
            "average_global_result": float(average_global_results),
            "average_client_result": float(average_client_results),
            "std_global": float(std_global),
            "std_client": float(std_client),
            "successful_reps": successful_reps,
            "failed_reps": failed_reps,
            "status": _rep_status,
        }

        try:
            from omegaconf import OmegaConf

            _plain_cfg = OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else dict(cfg)
        except Exception:
            _plain_cfg = dict(cfg) if hasattr(cfg, "items") else {}
        results_data["config_hash"] = telemetry_config_hash(_plain_cfg)
        results_data["telemetry"] = telemetry_coll.to_json_blob()
        results_data["best_eval_acc_across_reps"] = best_eval_acc_across_reps
        if observed_scientific_hashes is not None:
            results_data["scientific_hashes"] = observed_scientific_hashes

        if _dur is not None:
            try:
                _dur.telemetry(telemetry_coll.to_json_blob())
                _dur.event({"kind": "experiment_complete",
                            "status": results_data.get("summary", {}).get("status"),
                            "avg_global": float(average_global_results),
                            "successful_reps": successful_reps,
                            "failed_reps": failed_reps})
            except Exception:
                pass

        output = f"DEVICE: {DEVICE}\n"
        output += f"Data loading option is {data_loading_option}\n"
        output += f"Model type is {model_type}\n"
        output += f"Full training flag is {fulltraining_flag}\n"
        output += f"\nFinal Results:\n"
        output += f"The global test results: {test_results}\n"
        output += f"The client test results: {client_test_results}\n"
        output += f"The average global test results: {average_global_results}\n"
        output += f"The average client test results: {average_client_results}\n"
        output += f"The standard deviation global is: {std_global}\n"
        output += f"The standard deviation client is: {std_client}\n"
    finally:
        if ray.is_initialized() and (manage_ray_lifecycle or not ray_was_initialized):
            ray.shutdown()
        # Final cleanup
        torch.cuda.empty_cache()
        gc.collect()

    return results_data, output


# run centralized is equal to run main_experiment with num_clients = 1, zerohop



def verify_test_masks(data):
    print("Test Mask Details:")
    print(f"Total nodes: {data.num_nodes}")
    print(f"Test mask sum: {data.test_mask.sum()}")
    print(f"Test mask indices: {torch.where(data.test_mask)[0]}")
