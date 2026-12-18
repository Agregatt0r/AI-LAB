# Practice: GRU cell from scratch, verified against torch.nn.GRU.
# Uses PyTorch's gate order (r, z, n) and update rule:
#   n_t = tanh(W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn))
#   h_t = (1 - z_t) * n_t + z_t * h_{t-1}

import numpy as np
import torch


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def gru_forward(x, w_ih, w_hh, b_ih, b_hh, h0=None):
    """x: (T, d_in); w_ih: (3*hidden, d_in); w_hh: (3*hidden, hidden);
    biases (3*hidden,)."""
    T, _ = x.shape
    hidden = w_hh.shape[1]
    h = np.zeros(hidden) if h0 is None else h0.copy()
    hs = []
    for t in range(T):
        gi = x[t] @ w_ih.T + b_ih
        gh = h @ w_hh.T + b_hh
        i_r, i_z, i_n = np.split(gi, 3)
        g_r, g_z, g_n = np.split(gh, 3)
        r = sigmoid(i_r + g_r)
        z = sigmoid(i_z + g_z)
        n = np.tanh(i_n + r * g_n)
        h = (1.0 - z) * n + z * h
        hs.append(h)
    return np.stack(hs), h


def main() -> None:
    rng = np.random.default_rng(0)
    T, d_in, hidden = 6, 3, 5
    x = rng.normal(size=(T, d_in))
    w_ih = rng.normal(scale=0.4, size=(3 * hidden, d_in))
    w_hh = rng.normal(scale=0.4, size=(3 * hidden, hidden))
    b_ih = rng.normal(scale=0.1, size=(3 * hidden,))
    b_hh = rng.normal(scale=0.1, size=(3 * hidden,))

    section("1. GRU forward pass and PyTorch verification")
    hs, h_last = gru_forward(x, w_ih, w_hh, b_ih, b_hh)
    torch_gru = torch.nn.GRU(input_size=d_in, hidden_size=hidden, batch_first=False)
    with torch.no_grad():
        torch_gru.weight_ih_l0.copy_(torch.from_numpy(w_ih))
        torch_gru.weight_hh_l0.copy_(torch.from_numpy(w_hh))
        torch_gru.bias_ih_l0.copy_(torch.from_numpy(b_ih))
        torch_gru.bias_hh_l0.copy_(torch.from_numpy(b_hh))
        # default layout is (seq_len, batch, features) -> pass (T, 1, d_in)
        out, h_n = torch_gru(torch.from_numpy(x[:, None, :]).float())
    out_np = out[:, 0].detach().numpy()
    print("output shape:", tuple(out.shape), "numpy:", hs.shape)
    print(f"max abs error: {np.max(np.abs(out_np - hs)):.2e}")
    assert np.allclose(out_np, hs, atol=1e-6)
    assert np.allclose(h_n[0, 0].detach().numpy(), h_last, atol=1e-6)

    section("2. Gate behaviour")
    # Update gate z interpolates between the past and the candidate; reset gate r
    # controls how much of the past enters the candidate.
    for z in [0.0, 0.5, 1.0]:
        h_prev, n_candidate = 1.0, 4.0
        h_new = (1 - z) * n_candidate + z * h_prev
        print(f"update z={z:.1f}: h_new = {h_new:.2f} "
              f"({z * 100:.0f}% past, {(1 - z) * 100:.0f}% candidate)")
    for r in [0.0, 1.0]:
        h_prev, g_n = 2.0, 0.5
        cand = np.tanh(r * g_n * h_prev)  # simplified: r scales the past contribution
        print(f"reset r={r:.1f}: candidate dependence on h_prev -> {cand:.3f}")

    section("3. Parameter counts: GRU vs LSTM vs RNN")
    n_gru = sum(p.numel() for p in torch.nn.GRU(d_in, hidden).parameters())
    n_lstm = sum(p.numel() for p in torch.nn.LSTM(d_in, hidden).parameters())
    n_rnn = sum(p.numel() for p in torch.nn.RNN(d_in, hidden).parameters())
    print(f"GRU : {n_gru}")
    print(f"LSTM: {n_lstm}")
    print(f"RNN : {n_rnn}")
    assert n_gru < n_lstm and n_rnn < n_gru
    print("GRU is about 3/4 the size of LSTM and 3x the size of a vanilla RNN.")
    print("GRU practice finished.")


if __name__ == "__main__":
    main()
