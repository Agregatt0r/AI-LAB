# Practice: vanilla RNN forward pass, PyTorch cross-check, and vanishing gradients.
# h_t = tanh(W_x x_t + W_h h_{t-1} + b)

import numpy as np
import torch


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def rnn_forward(x: np.ndarray, wx: np.ndarray, wh: np.ndarray, b: np.ndarray, h0=None):
    """x: (T, d_in), wx: (d_in, hidden), wh: (hidden, hidden), b: (hidden,)
    -> hidden states (T, hidden)."""
    hidden = wh.shape[0]
    h = np.zeros(hidden) if h0 is None else h0.copy()
    hs = []
    for t in range(x.shape[0]):
        h = np.tanh(x[t] @ wx + h @ wh + b)
        hs.append(h)
    return np.stack(hs)


def main() -> None:
    rng = np.random.default_rng(0)
    T, d_in, hidden = 5, 3, 4
    x = rng.normal(size=(T, d_in))
    wx = rng.normal(scale=0.5, size=(d_in, hidden))
    wh = rng.normal(scale=0.5, size=(hidden, hidden))
    b = rng.normal(scale=0.1, size=(hidden,))

    section("1. Forward pass one step at a time")
    hs = rnn_forward(x, wx, wh, b)
    h = np.zeros(hidden)
    for t in range(T):
        h = np.tanh(x[t] @ wx + h @ wh + b)
        print(f"t={t}: h_t = {np.round(h, 4)}")
    assert np.allclose(hs[-1], h)  # last step matches the manual loop

    section("2. Verification against torch.nn.RNN")
    torch_rnn = torch.nn.RNN(input_size=d_in, hidden_size=hidden, batch_first=False)
    # torch stores weight_ih_l0 as (hidden, d_in) and weight_hh_l0 as (hidden, hidden);
    # its math is h_t = tanh(x_t W_ih^T + b_ih + h_{t-1} W_hh^T + b_hh).
    with torch.no_grad():
        torch_rnn.weight_ih_l0.copy_(torch.from_numpy(wx.T))
        torch_rnn.weight_hh_l0.copy_(torch.from_numpy(wh.T))
        torch_rnn.bias_ih_l0.copy_(torch.from_numpy(b))
        torch_rnn.bias_hh_l0.zero_()
        # default layout is (seq_len, batch, features) -> pass (T, 1, d_in)
        out, h_n = torch_rnn(torch.from_numpy(x[:, None, :]).float())
    err = np.max(np.abs(out[:, 0].detach().numpy() - hs))
    print(f"shape {tuple(out.shape)} vs numpy {hs.shape}, max abs error {err:.2e}")
    assert np.allclose(out[:, 0].detach().numpy(), hs, atol=1e-6)
    assert np.allclose(h_n[0, 0].detach().numpy(), hs[-1], atol=1e-6)

    section("3. Vanishing gradient: h_T depends weakly on x_0 as W_h shrinks")
    eps = 1e-6
    wx_demo = np.ones((d_in, hidden)) * 0.5
    for scale in [0.2, 0.5, 0.9, 1.2]:
        wh_demo = np.eye(hidden) * scale
        base = rnn_forward(x, wx_demo, wh_demo, b)[-1]
        xp = x.copy()
        xp[0, 0] += eps
        pert = rnn_forward(xp, wx_demo, wh_demo, b)[-1]
        sensitivity = np.linalg.norm(pert - base) / eps
        print(f"scale={scale:.1f}: ||dh_T/dx_0|| ~ {sensitivity:.3e}")
    print("For scale < 1 the influence of the first step decays exponentially.")

    section("4. Causality: output at step 0 does not depend on future inputs")
    x1 = rng.normal(size=(T, d_in))
    x2 = x1.copy()
    x2[1:] += 100.0
    hs1 = rnn_forward(x1, wx, wh, b)
    hs2 = rnn_forward(x2, wx, wh, b)
    print(f"t=0 max change: {np.max(np.abs(hs1[0] - hs2[0])):.2e}")
    assert np.allclose(hs1[0], hs2[0])
    print("RNN output at t=0 is causal: only x_0 can influence it.")
    print("RNN practice finished.")


if __name__ == "__main__":
    main()
