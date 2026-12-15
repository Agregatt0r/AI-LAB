# Practice: convolution by hand and from scratch with NumPy.
# Verified against torch.nn.functional.conv2d at the end.
#
# Cross-correlation (what CNN frameworks compute):
#   Y[i, j] = sum_{m, n} Xp[i*S + m, j*S + n] * K[m, n]   where Xp is zero-padded X
# True convolution flips the kernel: conv(X, K) = corr(X, flip(K)).

import os

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def output_size(w: int, k: int, p: int, s: int) -> int:
    """O = floor((W - K + 2P) / S) + 1"""
    return (w - k + 2 * p) // s + 1


def pad2d(x: np.ndarray, p: int) -> np.ndarray:
    """Zero-pad the last two axes."""
    if p == 0:
        return x
    pad = [(0, 0)] * (x.ndim - 2) + [(p, p), (p, p)]
    return np.pad(x, pad, mode="constant", constant_values=0)


def conv2d_single(x: np.ndarray, k: np.ndarray, stride: int = 1, padding: int = 0) -> np.ndarray:
    """Single-channel cross-correlation. x: (H, W), k: (K, K) -> (H_out, W_out)."""
    xp = pad2d(x, padding)
    kh, kw = k.shape
    h_out = output_size(x.shape[0], kh, padding, stride)
    w_out = output_size(x.shape[1], kw, padding, stride)
    y = np.zeros((h_out, w_out), dtype=np.float64)
    for i in range(h_out):
        for j in range(w_out):
            patch = xp[i * stride:i * stride + kh, j * stride:j * stride + kw]
            y[i, j] = np.sum(patch * k)
    return y


def conv2d_multi(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1, padding: int = 0) -> np.ndarray:
    """Multi-channel convolution layer.
    x: (C_in, H, W), w: (C_out, C_in, K, K), b: (C_out,) -> (C_out, H_out, W_out)."""
    c_out, c_in = w.shape[0], w.shape[1]
    assert x.shape[0] == c_in, "input channels must match kernel channels"
    outs = []
    for o in range(c_out):
        # sum the per-channel results, then add the bias
        acc = sum(conv2d_single(x[c], w[o, c], stride, padding) for c in range(c_in))
        outs.append(acc + b[o])
    return np.stack(outs, axis=0)


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def manual_example() -> None:
    section("1. Hand-computed example (3x3 input, 2x2 kernel)")
    X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
    K = np.array([[1, 2], [3, 4]], dtype=float)
    print("X =\n", X, "\nK =\n", K)

    Y = conv2d_single(X, K)
    print("\nStep-by-step cross-correlation:")
    for i in range(2):
        for j in range(2):
            win = X[i:i + 2, j:j + 2]
            terms = [f"{win[m, n]:g}*{K[m, n]:g}" for m in range(2) for n in range(2)]
            print(f"  pos({i},{j}) window={win.ravel().tolist()} : "
                  + " + ".join(terms) + f" = {Y[i, j]:g}")
    assert np.allclose(Y, [[37, 47], [67, 77]])
    print("Y (cross-correlation) =\n", Y)

    Yc = conv2d_single(X, np.flip(K))  # flipping the kernel gives true convolution
    print("Y (true convolution, flipped kernel) =\n", Yc)
    assert np.allclose(Yc, [[23, 33], [53, 63]])


def stride_padding_demo() -> None:
    section("2. Stride and padding: shapes follow O = floor((W-K+2P)/S)+1")
    x = np.arange(1, 26, dtype=float).reshape(5, 5)
    k = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=float)  # vertical edge filter
    for p, s in [(0, 1), (1, 1), (1, 2), (0, 2)]:
        y = conv2d_single(x, k, stride=s, padding=p)
        expected = output_size(5, 3, p, s)
        print(f"padding={p} stride={s} -> output {y.shape}, formula gives {expected}")
        assert y.shape == (expected, expected)
    print("\nOutput with padding=1, stride=1 (same size):")
    print(conv2d_single(x, k, stride=1, padding=1))


def params_demo() -> None:
    section("3. Parameter counting and shared weights")
    c_in, c_out, k = 3, 64, 3
    conv_params = c_out * (c_in * k * k + 1)
    print(f"Conv2d({c_in},{c_out},{k}) params = {c_out} x ({c_in}*{k}*{k}+1) = {conv_params:,}")
    h = w = 32
    dense_params = (c_in * h * w) * (c_out * h * w) + c_out * h * w
    print(f"Dense 3x32x32 -> 64x32x32 params = {dense_params:,}")
    print(f"ratio dense/conv = {dense_params / conv_params:,.0f}x")
    torch_params = sum(p.numel() for p in torch.nn.Conv2d(c_in, c_out, k).parameters())
    assert torch_params == conv_params


def feature_maps_demo() -> None:
    section("4. Feature maps on a synthetic image")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 64x64 grayscale scene: a bright square and a diagonal line on a dark background.
    img = np.zeros((64, 64), dtype=float)
    img[16:40, 16:40] = 1.0
    yy, xx = np.mgrid[0:64, 0:64]
    img[np.abs(yy - xx) < 2] = 0.7

    kernels = {
        "vertical edge": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float),
        "horizontal edge": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float),
        "blur (mean)": np.ones((3, 3)) / 9.0,
    }
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("input (64x64)")
    for ax, (name, k) in zip(axes[1:], kernels.items()):
        fm = conv2d_single(img, k, stride=1, padding=1)
        ax.imshow(fm, cmap="gray")
        ax.set_title(f"{name}\n{fm.shape}")
        print(f"{name:<16} feature map shape {fm.shape}, max={fm.max():.2f}, min={fm.min():.2f}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "feature_maps.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)


def verify_with_pytorch() -> None:
    section("5. Verification against torch.nn.functional.conv2d")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 9, 9))
    w = rng.normal(size=(4, 3, 3, 3))
    b = rng.normal(size=(4,))
    for stride, padding in [(1, 0), (1, 1), (2, 1), (2, 0)]:
        ours = conv2d_multi(x, w, b, stride=stride, padding=padding)
        ref = F.conv2d(torch.from_numpy(x[None]).double(), torch.from_numpy(w).double(),
                       torch.from_numpy(b).double(), stride=stride, padding=padding)[0].numpy()
        err = np.max(np.abs(ours - ref))
        print(f"stride={stride} padding={padding}: shape {ours.shape}, max abs error {err:.2e}")
        assert np.allclose(ours, ref, atol=1e-10)
    print("multi-channel conv matches PyTorch.")


if __name__ == "__main__":
    manual_example()
    stride_padding_demo()
    params_demo()
    feature_maps_demo()
    verify_with_pytorch()
    print("\nconvolution practice finished.")

