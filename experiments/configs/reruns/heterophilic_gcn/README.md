# Heterophilic GCN Reruns

Runnable heterophilic GCN configs for datasets currently supported by the codebase:
Texas and Wisconsin via the PyG `WebKB` loader.

Target matrix per dataset:

- model: GCN only
- hops: 1 and 2
- beta: 1, 10, 10000
- operators: zero_hop, adjacency, diffusion, full
- positional encoding: disabled
- repetitions: 10

Results land under:

```text
experiments/results/current/heterophilic/<dataset>/gcn/<hop>/
```

Actor, Roman-empire, Amazon-ratings, and Minesweeper have placeholder folders in
the organized config tree, but they are not yet supported by `GraphDataset`.
