"""Shape, parameter and factory tests for the three models. No dataset needed."""

import pytest
import torch

from src.models import build_model
from src.models.cnn import SimpleCNN
from src.models.mlp import MLP
from src.utils import count_parameters


@pytest.mark.parametrize("kind,kwargs", [
    ("mlp", {}),
    ("cnn", {}),
    ("cnn", {"use_bn": False, "dropout": 0.0}),
    ("resnet", {"pretrained": False}),
])
def test_output_shape_is_batch_by_ten(kind, kwargs):
    model = build_model(kind, **kwargs).eval()
    x = torch.randn(4, 3, 32, 32)
    with torch.inference_mode():
        assert model(x).shape == (4, 10)


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        build_model("transformer")


def test_mlp_flattens_input_to_3072_features():
    model = MLP(hidden=(256,))
    first_linear = model.net[1]
    assert first_linear.in_features == 3 * 32 * 32


def test_cnn_head_matches_spatial_size_after_pooling():
    model = SimpleCNN(base_width=32, n_stages=3)
    # 32 -> 16 -> 8 -> 4 after three max pools, last width 32 * 2**2 = 128
    head_linear = model.classifier[2]
    assert head_linear.in_features == 128 * 4 * 4


def test_resnet_stem_keeps_32x32_resolution():
    model = build_model("resnet").eval()
    with torch.inference_mode():
        x = torch.randn(1, 3, 32, 32)
        h = model.relu(model.bn1(model.conv1(x)))
    assert h.shape[-2:] == (32, 32)
    assert isinstance(model.maxpool, torch.nn.Identity)


def test_cnn_has_fewer_parameters_than_mlp_baseline():
    mlp = build_model("mlp")
    cnn = build_model("cnn")
    assert count_parameters(cnn) < count_parameters(mlp)


def test_dropout_only_active_in_train_mode():
    model = MLP(dropout=0.5).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.inference_mode():
        assert torch.allclose(model(x), model(x))
