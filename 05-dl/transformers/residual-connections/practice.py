# Practice: residual connections and their effect on gradient flow.

import numpy as np
import torch
import torch.nn as nn


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def main() -> None:
    section("1. Residual add")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 4))
    f = rng.normal(size=(2, 4))
    y_np = x + f
    y_torch = (torch.from_numpy(x) + torch.from_numpy(f)).numpy()
    print("y = x + f, shape:", y_np.shape)
    assert np.allclose(y_np, y_torch)

    section("2. Identity path in the gradient")
    x = torch.randn(1, 4, requires_grad=True)
    y = x + 0.0 * x  # sublayer output is zero
    y.sum().backward()
    print("gradient with zero sublayer:\n", x.grad)
    assert torch.allclose(x.grad, torch.ones_like(x))

    section("3. Gradient through 20 layers with and without residuals")
    torch.manual_seed(0)
    depth = 20
    layers = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(depth)])
    with torch.no_grad():
        for layer in layers:
            layer.weight.mul_(0.5)  # small weights make a plain product shrink

    x = torch.ones(1, 8, requires_grad=True)
    out_plain = x
    for layer in layers:
        out_plain = torch.tanh(layer(out_plain))
    out_plain.sum().backward()
    grad_plain = x.grad.norm().item()

    x = torch.ones(1, 8, requires_grad=True)
    out_res = x
    for layer in layers:
        out_res = out_res + torch.tanh(layer(out_res))
    out_res.sum().backward()
    grad_res = x.grad.norm().item()

    print(f"gradient norm, plain stack    : {grad_plain:.3e}")
    print(f"gradient norm, residual stack : {grad_res:.3e}")
    assert grad_res > grad_plain
    print("Residual connections preserve gradient magnitude through depth.")
    print("Residual connections practice finished.")


if __name__ == "__main__":
    main()
