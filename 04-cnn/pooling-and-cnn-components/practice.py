# Practice: pooling from scratch, receptive fields, and shape tracing through a CNN.
# The network is randomly initialized (no training here), so feature maps show
# structure of the forward pass only, not learned features.

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def output_size(w: int, k: int, p: int, s: int) -> int:
    return (w - k + 2 * p) // s + 1


def pool2d(x: np.ndarray, k: int, s: int, mode: str) -> np.ndarray:
    """Pooling over a single 2D map. x: (H, W). mode: 'max' or 'avg'."""
    h_out = output_size(x.shape[0], k, 0, s)
    w_out = output_size(x.shape[1], k, 0, s)
    y = np.zeros((h_out, w_out), dtype=np.float64)
    for i in range(h_out):
        for j in range(w_out):
            win = x[i * s:i * s + k, j * s:j * s + k]
            y[i, j] = win.max() if mode == "max" else win.mean()
    return y


def receptive_field(layers: list[tuple[int, int]]) -> int:
    """layers: list of (kernel, stride). RF_l = RF_{l-1} + (K_l - 1) * prod_{i<l} S_i."""
    rf, jump = 1, 1
    for k, s in layers:
        rf = rf + (k - 1) * jump
        jump = jump * s
    return rf


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def pooling_demo() -> None:
    section("1. Max and average pooling by hand (2x2 window, stride 2)")
    X = np.array([[1, 3, 2, 0],
                  [5, 6, 1, 2],
                  [7, 2, 9, 4],
                  [0, 1, 3, 8]], dtype=float)
    mx = pool2d(X, 2, 2, "max")
    av = pool2d(X, 2, 2, "avg")
    print("max pool =\n", mx)
    print("avg pool =\n", av)
    assert np.allclose(mx, [[6, 2], [7, 9]])
    assert np.allclose(av, [[3.75, 1.25], [2.5, 6.0]])

    # Compare with PyTorch
    t = torch.from_numpy(X)[None, None]
    assert torch.allclose(F.max_pool2d(t, 2, 2)[0, 0].double(), torch.from_numpy(mx))
    assert torch.allclose(F.avg_pool2d(t, 2, 2)[0, 0].double(), torch.from_numpy(av))
    print("matches torch.nn.functional max_pool2d / avg_pool2d")


def receptive_field_demo() -> None:
    section("2. Receptive field growth")
    cases = {
        "1 x conv3 (s1)": [(3, 1)],
        "3 x conv3 (s1)": [(3, 1), (3, 1), (3, 1)],
        "conv3 -> pool2 -> conv3": [(3, 1), (2, 2), (3, 1)],
        "conv3 -> pool2 -> conv3 -> pool2 -> conv3": [(3, 1), (2, 2), (3, 1), (2, 2), (3, 1)],
    }
    for name, layers in cases.items():
        print(f"{name:<44} RF = {receptive_field(layers)}")
    assert receptive_field([(3, 1)] * 3) == 7
    assert receptive_field([(3, 1), (2, 2), (3, 1)]) == 8


def build_cnn() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 8 * 8, 10),
    )


def shape_trace_demo() -> None:
    section("3. Shape trace and parameter count (3x32x32 input)")
    torch.manual_seed(0)
    model = build_cnn()
    x = torch.randn(1, 3, 32, 32)
    for layer in model:
        x = layer(x)
        if not isinstance(layer, (nn.ReLU)):
            print(f"{layer.__class__.__name__:<12} -> {tuple(x.shape)}")
    total = sum(p.numel() for p in model.parameters())
    print(f"\ntotal parameters: {total:,}")
    for name, p in model.named_parameters():
        print(f"  {name:<12} {tuple(p.shape)}  {p.numel():,}")
    assert tuple(x.shape) == (1, 10)
    assert total == 3 * 32 * 9 + 32 + 32 * 64 * 9 + 64 + 4096 * 10 + 10


def feature_maps_demo() -> None:
    section("4. Feature maps at different depths (random weights)")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.manual_seed(0)
    model = build_cnn().eval()
    x = torch.zeros(1, 3, 32, 32)
    x[:, :, 8:24, 8:24] = 1.0  # bright square
    with torch.inference_mode():
        a1 = F.relu(model[0](x))          # after block 1 conv
        a2 = model[2](a1)                 # after block 1 pool
        a3 = F.relu(model[3](a2))         # after block 2 conv

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    axes[0].imshow(x[0].permute(1, 2, 0).numpy())
    axes[0].set_title("input 3x32x32")
    axes[1].imshow(a1[0, 0].numpy(), cmap="viridis")
    axes[1].set_title(f"conv1 ch0 {tuple(a1.shape[1:])}")
    axes[2].imshow(a2[0, 0].numpy(), cmap="viridis")
    axes[2].set_title(f"pool1 ch0 {tuple(a2.shape[1:])}")
    axes[3].imshow(a3[0, 0].numpy(), cmap="viridis")
    axes[3].set_title(f"conv2 ch0 {tuple(a3.shape[1:])}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "feature_maps_depths.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    pooling_demo()
    receptive_field_demo()
    shape_trace_demo()
    feature_maps_demo()
    print("\npooling-and-cnn-components practice finished.")
