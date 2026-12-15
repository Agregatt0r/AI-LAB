# Practice: forward/backward of a convolution, and a small CNN trained on CIFAR-10.
# Run: python practice.py            (math checks + a short CIFAR-10 training run)
# The math checks need no data; the training part downloads CIFAR-10 to ../data.

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
DATA_DIR = os.path.join(os.path.dirname(HERE), "data")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def forward_example() -> None:
    section("1. Forward pass by hand (see README)")
    X = torch.tensor([[[[1., 2., 0.], [0., 1., 3.], [2., 1., 1.]]]])
    W = torch.tensor([[[[1., -1.], [0., 1.]]]])
    Z = F.conv2d(X, W, bias=None)
    A = F.relu(Z)
    print("Z =\n", Z[0, 0])
    print("A =\n", A[0, 0])
    assert torch.equal(Z[0, 0], torch.tensor([[0., 5.], [0., -1.]]))
    assert torch.equal(A[0, 0], torch.tensor([[0., 5.], [0., 0.]]))
    print("matches the README example.")


def gradient_check() -> None:
    section("2. Filter gradients vs finite differences")
    torch.manual_seed(0)
    conv = nn.Conv2d(2, 3, kernel_size=3, padding=1, bias=True).double()
    x = torch.randn(4, 2, 6, 6, dtype=torch.double)
    target = torch.randn(4, 3, 6, 6, dtype=torch.double)

    def loss_fn(weight):
        return F.mse_loss(F.conv2d(x, weight, conv.bias, padding=1), target)

    loss = loss_fn(conv.weight)
    loss.backward()
    analytic = conv.weight.grad.clone()

    numeric = torch.zeros_like(conv.weight)
    eps = 1e-6
    with torch.no_grad():
        for idx in np.ndindex(*conv.weight.shape):
            w_plus = conv.weight.detach().clone()
            w_minus = conv.weight.detach().clone()
            w_plus[idx] += eps
            w_minus[idx] -= eps
            numeric[idx] = (loss_fn(w_plus) - loss_fn(w_minus)) / (2 * eps)
    err = (analytic - numeric).abs().max().item()
    print(f"weight grad shape {tuple(analytic.shape)}, max |analytic - numeric| = {err:.2e}")
    assert err < 1e-7
    print("each filter weight gets the sum of contributions from all positions it was applied to.")


def cross_entropy_check() -> None:
    section("3. Cross-entropy gradient w.r.t. logits: p - onehot")
    z = torch.tensor([[2.0, 1.0, 0.1]], requires_grad=True)
    y = torch.tensor([0])
    loss = F.cross_entropy(z, y)
    loss.backward()
    p = torch.softmax(z.detach(), dim=1)
    expected = p - F.one_hot(y, 3).float()
    print("p =", p.numpy().round(3), " grad =", z.grad.numpy().round(3))
    assert torch.allclose(z.grad, expected)


class SmallCNN(nn.Module):
    """Two Conv-[BN]-ReLU-Pool blocks + linear head. BN and Dropout are switchable for experiments."""

    def __init__(self, use_bn: bool = True, dropout: float = 0.0, width: int = 32):
        super().__init__()

        def block(c_in, c_out):
            layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=not use_bn)]
            if use_bn:
                layers.append(nn.BatchNorm2d(c_out))
            layers += [nn.ReLU(), nn.MaxPool2d(2)]
            return layers

        self.features = nn.Sequential(*block(3, width), *block(width, 2 * width))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(2 * width * 8 * 8, 10))

    def forward(self, x):
        return self.head(self.features(x))


def load_cifar_subset(n_train: int, n_test: int, seed: int = 0):
    """Return float tensors (N, 3, 32, 32) in [0,1] and int labels, from the CIFAR-10 train/test sets."""
    import torchvision
    from torchvision import transforms

    to_tensor = transforms.ToTensor()
    train = torchvision.datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=to_tensor)
    test = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=to_tensor)
    rng = np.random.default_rng(seed)
    tr_idx = rng.choice(len(train), n_train, replace=False)
    te_idx = rng.choice(len(test), n_test, replace=False)
    Xtr = torch.stack([train[i][0] for i in tr_idx])
    ytr = torch.tensor([train[i][1] for i in tr_idx])
    Xte = torch.stack([test[i][0] for i in te_idx])
    yte = torch.tensor([test[i][1] for i in te_idx])
    return Xtr, ytr, Xte, yte


def train_run(model, Xtr, ytr, Xte, yte, lr: float, batch_size: int, epochs: int, label: str):
    """Train with SGD+momentum and cross-entropy. Returns history and final test accuracy."""
    torch.manual_seed(0)
    model = model.to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    n = len(Xtr)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total, correct, loss_sum = 0, 0, 0.0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            xb, yb = Xtr[idx].to(DEVICE), ytr[idx].to(DEVICE)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(idx)
        history["train_loss"].append(loss_sum / total)
        history["train_acc"].append(correct / total)
        tl, ta = evaluate(model, Xte, yte)
        history["test_loss"].append(tl)
        history["test_acc"].append(ta)
        print(f"[{label}] epoch {epoch + 1}/{epochs} train_loss={history['train_loss'][-1]:.3f} "
              f"train_acc={history['train_acc'][-1]:.3f} test_loss={tl:.3f} test_acc={ta:.3f}")
    return history, history["test_acc"][-1]


@torch.inference_mode()
def evaluate(model, X, y):
    model.eval()
    logits = torch.cat([model(X[s:s + 500].to(DEVICE)) for s in range(0, len(X), 500)]).cpu()
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def lr_batch_sweep(Xtr, ytr, Xte, yte) -> None:
    section("4. Effect of learning rate and batch size (short runs, SGD+momentum)")
    for lr in [0.001, 0.01, 0.1]:
        _, acc = train_run(SmallCNN(), Xtr, ytr, Xte, yte, lr=lr, batch_size=64, epochs=3, label=f"lr={lr}")
        print(f"==> lr={lr} batch=64 test_acc={acc:.3f}")
    for bs in [16, 128]:
        _, acc = train_run(SmallCNN(), Xtr, ytr, Xte, yte, lr=0.01, batch_size=bs, epochs=3, label=f"bs={bs}")
        print(f"==> lr=0.01 batch={bs} test_acc={acc:.3f}")


def main_run(Xtr, ytr, Xte, yte) -> None:
    section("5. Training run: BN + Dropout on a 10k/2k subset with learning curves")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start = time.perf_counter()
    model = SmallCNN(use_bn=True, dropout=0.3)
    history, acc = train_run(model, Xtr, ytr, Xte, yte, lr=0.05, batch_size=64, epochs=10, label="main")
    print(f"training time: {time.perf_counter() - start:.1f}s on {DEVICE}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ep = range(1, len(history["train_loss"]) + 1)
    ax[0].plot(ep, history["train_loss"], label="train")
    ax[0].plot(ep, history["test_loss"], label="test")
    ax[0].set_title("loss")
    ax[1].plot(ep, history["train_acc"], label="train")
    ax[1].plot(ep, history["test_acc"], label="test")
    ax[1].set_title("accuracy")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "learning_curves.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)

    model.eval()
    with torch.inference_mode():
        preds = torch.cat([model(Xte[s:s + 500].to(DEVICE)).argmax(1).cpu() for s in range(0, len(Xte), 500)])
    cm = torch.zeros(10, 10, dtype=torch.long)
    for t, p in zip(yte, preds):
        cm[t, p] += 1
    print("\nper-class precision / recall / F1:")
    names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    for k in range(10):
        tp = cm[k, k].item()
        prec = tp / max(cm[:, k].sum().item(), 1)
        rec = tp / max(cm[k].sum().item(), 1)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        print(f"  {names[k]:<11} P={prec:.2f} R={rec:.2f} F1={f1:.2f}")
    print(f"final test accuracy: {acc:.3f}")


if __name__ == "__main__":
    forward_example()
    gradient_check()
    cross_entropy_check()
    Xtr, ytr, Xte, yte = load_cifar_subset(n_train=10000, n_test=2000)
    lr_batch_sweep(Xtr, ytr, Xte, yte)
    main_run(Xtr, ytr, Xte, yte)
    print("\ntraining-cnn practice finished.")

