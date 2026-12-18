# Practice: LSTM cell from scratch, verified against torch.nn.LSTM.

import numpy as np
import torch


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def lstm_forward(x, w, b, h0=None, c0=None):
    """x: (T, d_in); w: (4*hidden, d_in + hidden); b: (4*hidden,)
    Gate order matches PyTorch: i, f, g (candidate), o."""
    T, d_in = x.shape
    hidden = b.shape[0] // 4
    h = np.zeros(hidden) if h0 is None else h0.copy()
    c = np.zeros(hidden) if c0 is None else c0.copy()
    hs, cs = [], []
    for t in range(T):
        gates = np.concatenate([x[t], h]) @ w.T + b  # w columns: [input | hidden]
        i, f, g, o = np.split(gates, 4)
        i, f, o = sigmoid(i), sigmoid(f), sigmoid(o)
        g = np.tanh(g)
        c = f * c + i * g
        h = o * np.tanh(c)
        hs.append(h)
        cs.append(c)
    return np.stack(hs), h, c


def main() -> None:
    rng = np.random.default_rng(0)
    T, d_in, hidden = 6, 3, 5
    x = rng.normal(size=(T, d_in))
    w = rng.normal(scale=0.4, size=(4 * hidden, d_in + hidden))
    b = rng.normal(scale=0.1, size=(4 * hidden,))

    section("1. LSTM forward pass and PyTorch verification")
    hs, h_last, c_last = lstm_forward(x, w, b)
    torch_lstm = torch.nn.LSTM(input_size=d_in, hidden_size=hidden, batch_first=False)
    with torch.no_grad():
        torch_lstm.weight_ih_l0.copy_(torch.from_numpy(w[:, :d_in]))
        torch_lstm.weight_hh_l0.copy_(torch.from_numpy(w[:, d_in:]))
        torch_lstm.bias_ih_l0.copy_(torch.from_numpy(b))
        torch_lstm.bias_hh_l0.zero_()
        # default layout is (seq_len, batch, features) -> pass (T, 1, d_in)
        out, (h_n, c_n) = torch_lstm(torch.from_numpy(x[:, None, :]).float())
    out_np = out[:, 0].detach().numpy()
    print("output shape:", tuple(out.shape), "numpy:", hs.shape)
    print(f"max abs error: {np.max(np.abs(out_np - hs)):.2e}")
    assert np.allclose(out_np, hs, atol=1e-6)
    assert np.allclose(h_n[0, 0].detach().numpy(), h_last, atol=1e-6)
    assert np.allclose(c_n[0, 0].detach().numpy(), c_last, atol=1e-6)

    section("2. Cell state as memory (forget gate behaviour)")
    # Isolate c_t = f * c_{t-1} to show exponential retention/decay.
    for forget_bias in [-5.0, 0.0, 5.0]:
        f = sigmoid(forget_bias)
        c = 1.0
        for _ in range(20):
            c = f * c
        print(f"forget bias {forget_bias:+.1f} -> f={f:.3f}, cell after 20 steps = {c:.3e}")
    print("f ~ 1 keeps the cell state; f ~ 0 erases it quickly.")

    section("3. Parameter count")
    lstm_params = 4 * (hidden * (d_in + hidden) + hidden)
    torch_params = sum(p.numel() for p in torch.nn.LSTM(d_in, hidden).parameters())
    torch_expected = 4 * hidden * (d_in + hidden) + 8 * hidden  # two biases per gate
    print(f"combined-bias formula: {lstm_params}, PyTorch (2 biases): {torch_params}")
    assert torch_params == torch_expected
    assert torch_params == lstm_params + 4 * hidden
    rnn_params = hidden * (d_in + hidden) + hidden
    print(f"vanilla RNN with the same size: {rnn_params} params "
          f"({torch_params / rnn_params:.1f}x fewer)")
    print("LSTM practice finished.")


if __name__ == "__main__":
    main()
