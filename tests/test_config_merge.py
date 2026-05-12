import pytest

OmegaConf = pytest.importorskip("omegaconf").OmegaConf


def test_base_and_dataset_config_merge():
    """
    Lightweight config merge test that avoids importing training code.
    """
    base = OmegaConf.load("conf/base.yaml")
    dataset = OmegaConf.load("conf/cora_config.yaml")
    merged = OmegaConf.merge(base, dataset)
    override_check = OmegaConf.merge(
        OmegaConf.create({"results_dir": "__base_default__"}),
        dataset,
    )

    # Dataset config should override base without baking in historical paths.
    assert merged["results_dir"] == dataset["results_dir"]
    assert override_check["results_dir"] == dataset["results_dir"]

    # Base config should still provide defaults
    assert "paths" in merged
    assert "datasets_dir" in merged["paths"]
