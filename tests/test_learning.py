import json

import numpy as np
import pytest
import torch

from transitscope.evaluation import grouped_splits
from transitscope.model import TransitNet, classify, encode, integrated_gradients, load_checkpoint
from transitscope.preprocess import GLOBAL_BINS, LOCAL_BINS, PREPROCESS_VERSION
from transitscope.train import train


@pytest.fixture(autouse=True)
def bound_torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_splits_keep_sibling_signals_on_same_side():
    hosts = np.repeat(np.arange(40), 2)
    labels = hosts % 2
    partitions = grouped_splits(labels, hosts, 42)
    assert len(np.unique(np.concatenate(list(partitions.values())))) == len(labels)
    groups = [set(hosts[indices]) for indices in partitions.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
    assert all(len(np.unique(labels[indices])) == 2 for indices in partitions.values())
    with pytest.raises(ValueError, match="distinct labeled hosts"):
        grouped_splits(labels[:6], hosts[:6], 42)


def test_integration_approximates_logit_difference_at_fixed_mask():
    rng = np.random.default_rng(18)
    torch.manual_seed(18)
    model = TransitNet().eval()
    global_view, local_view = _mock_views(rng, GLOBAL_BINS, 1)[0], _mock_views(rng, LOCAL_BINS, 1)[0]
    g_credit, l_credit = integrated_gradients(model, global_view, local_view, steps=400)
    observed = [encode(item[None]) for item in (global_view, local_view)]
    baseline = [item.clone() for item in observed]
    for item in baseline:
        item[:, 0] = 0
    delta = (model(*observed) - model(*baseline)).item()
    assert g_credit.sum() + l_credit.sum() == pytest.approx(delta, abs=0.008)


def _mock_views(rng, bins, size):
    values = np.ones((size, 2, bins), dtype=np.float32)
    values[:, 0] = rng.normal(0, 0.4, (size, bins))
    return values


def test_training_creates_calibrated_checkpoint_and_held_out_artifacts(tmp_path):
    rng = np.random.default_rng(17)
    labels = np.tile([0, 1], 18)
    globals_ = _mock_views(rng, GLOBAL_BINS, len(labels))
    locals_ = _mock_views(rng, LOCAL_BINS, len(labels))
    locals_[labels == 1, 0, 34:47] -= 5
    dataset = tmp_path / "fixture.npz"
    np.savez_compressed(dataset, labels=labels, hosts=np.arange(len(labels)), global_views=globals_,
                        local_views=locals_, identifiers=[f"KOI-{i}" for i in range(len(labels))],
                        manifest=json.dumps({"preprocess_version": PREPROCESS_VERSION}))
    output = tmp_path / "results"
    result = train(dataset, output, epochs=1, batch_size=8, folds=5)
    assert set(result["models"]) == {"cnn", "random_forest", "box_contrast"}
    assert (output / "test_predictions.csv").exists()
    assert (output / "cnn.png").stat().st_size > 0
    model, checkpoint = load_checkpoint(output / "checkpoint.pt")
    probability, threshold = classify(model, checkpoint, globals_[0], locals_[0])
    assert 0 <= probability <= 1
    assert 0 <= threshold <= 1
