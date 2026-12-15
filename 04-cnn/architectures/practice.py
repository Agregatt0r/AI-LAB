# Practice: LeNet-5, a VGG block, a residual block, and ResNet-18 adapted to CIFAR-10.
# Run: python practice.py   (no data download needed)

import torch
import torch.nn as nn
import torch.nn.functional as F


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


class LeNet5(nn.Module):
    """LeNet-5 on 1x32x32 input (tanh + average pooling, as in the 1998 paper)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5), nn.Tanh(), nn.AvgPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5), nn.Tanh(), nn.AvgPool2d(2),
            nn.Conv2d(16, 120, kernel_size=5), nn.Tanh(),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def vgg_block(c_in: int, c_out: int, n_convs: int) -> nn.Sequential:
    """n_convs x [conv3x3 + ReLU], then 2x2 max pool. The VGG building block."""
    layers = []
    for i in range(n_convs):
        layers += [nn.Conv2d(c_in if i == 0 else c_out, c_out, 3, padding=1), nn.ReLU()]
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class BasicBlock(nn.Module):
    """ResNet basic block: y = ReLU(F(x) + shortcut(x)), F = conv-BN-ReLU-conv-BN."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        # projection shortcut only when shape changes; identity otherwise
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    """ResNet-18 for CIFAR-10: 3x3 stride-1 stem, no max pool (32 -> 32, 16, 8, 4)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        self.layer1 = nn.Sequential(BasicBlock(64, 64), BasicBlock(64, 64))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, stride=2), BasicBlock(128, 128))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, stride=2), BasicBlock(256, 256))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, stride=2), BasicBlock(512, 512))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.fc(torch.flatten(self.pool(x), 1))


def lenet_demo() -> None:
    section("1. LeNet-5: shapes and parameters")
    m = LeNet5()
    x = torch.randn(1, 1, 32, 32)
    for name, layer in m.features.named_children():
        x = layer(x)
        if not isinstance(layer, nn.Tanh):
            print(f"features.{name:<2} {layer.__class__.__name__:<10} -> {tuple(x.shape)}")
    print(f"total parameters: {count_params(m):,}")
    assert tuple(m(torch.randn(2, 1, 32, 32)).shape) == (2, 10)
    assert count_params(m) == 61_706  # classic LeNet-5 count (with 84-unit F6)


def vgg_demo() -> None:
    section("2. VGG block vs. one large kernel")
    blk = vgg_block(64, 128, n_convs=2)
    x = torch.randn(1, 64, 32, 32)
    print(f"VGG block (2 x conv3x3, 64->128) output: {tuple(blk(x).shape)}, params {count_params(blk):,}")
    c7 = nn.Conv2d(128, 128, 7, padding=3)
    c3x3 = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.Conv2d(128, 128, 3, padding=1),
                         nn.Conv2d(128, 128, 3, padding=1))
    print(f"one 7x7 conv (128->128) params     : {count_params(c7):,}")
    print(f"three 3x3 convs (128->128) params  : {count_params(c3x3):,}")
    print("three 3x3 convs: same 7x7 receptive field, 3 ReLUs instead of 0")
    assert count_params(c3x3) < count_params(c7)


def residual_demo() -> None:
    section("3. Residual block: identity path in the gradient")
    torch.manual_seed(0)
    blk = BasicBlock(16, 16).eval()
    # Set the last BN to zero so F(x) = 0 and the block reduces to y = ReLU(x).
    with torch.no_grad():
        blk.bn2.weight.zero_()
        blk.bn2.bias.zero_()
    x = torch.randn(1, 16, 8, 8, requires_grad=True)
    y = blk(x)
    print("identity shortcut used:", isinstance(blk.shortcut, nn.Identity))
    print(f"max |y - relu(x)| when F(x)=0: {(y - F.relu(x)).abs().max().item():.2e}")
    y.sum().backward()
    # With F = 0 the gradient is the ReLU mask, carried only by the identity path.
    expected = (x.detach() > 0).float()
    print("dL/dx equals the ReLU mask (identity path):", torch.allclose(x.grad, expected))
    assert torch.allclose(y, F.relu(x), atol=1e-6)
    assert torch.allclose(x.grad, expected)

    proj = BasicBlock(16, 32, stride=2)
    print("projection shortcut for a shape change:", type(proj.shortcut).__name__,
          "-> output", tuple(proj(torch.randn(1, 16, 8, 8)).shape))


def resnet_demo() -> None:
    section("4. ResNet-18 for CIFAR-10")
    m = ResNet18().eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.inference_mode():
        h = m.stem(x)
        print("stem    ->", tuple(h.shape))
        for name in ["layer1", "layer2", "layer3", "layer4"]:
            h = getattr(m, name)(h)
            print(f"{name:<7} ->", tuple(h.shape))
        out = m(x)
    print("logits  ->", tuple(out.shape))
    print(f"total parameters: {count_params(m):,}")
    assert tuple(out.shape) == (2, 10)


if __name__ == "__main__":
    lenet_demo()
    vgg_demo()
    residual_demo()
    resnet_demo()
    print("\narchitectures practice finished.")
