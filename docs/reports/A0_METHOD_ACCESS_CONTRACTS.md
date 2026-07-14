# A0 Method Access Contracts

Recorded at commit `907e06f` on 2026-07-14. The canonical method registry is
`src/fedgnn/methods.py`; the frozen behavior is exercised by
`tests/test_scientific_invariants_frozen.py`.

| Method | Graph family | Remote feature access | Imputation / operator | Oracle labels? |
|---|---|---|---|---|
| `zero_hop_owned_only` | owned nodes only | no remote nodes | none | no |
| `zero_fill_augmented` | one-hop augmented | remote features replaced by zero | zero fill | no |
| `client_mean_fill_augmented` | one-hop augmented | remote features replaced by owned-client mean | client mean | no |
| `fedprop_adjacency_v1` | one-hop augmented | propagated remote features | adjacency | no |
| `fedprop_diffusion_v1` | one-hop augmented | propagated remote features | diffusion | no |
| `full_features_augmented` | one-hop augmented | true remote features | oracle/full features | features only; labels remain masked |

The paired-condition contract is identical split, partition assignment, and model
initialization across methods. Remote train/validation/test labels remain masked
for every non-owned node, including the full-feature oracle condition.
