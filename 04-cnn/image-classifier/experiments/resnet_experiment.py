"""Experiment 3: ResNet-18 for CIFAR-10.

Two conditions, always labelled explicitly in the results:
- resnet_scratch:    random initialization, same recipe as the other models (fair comparison);
- resnet_pretrained: ImageNet weights for layer1-4 (transfer learning, ImageNet normalization).
    The new stem and classifier are random, so this is NOT directly comparable to scratch.

Run from 04-cnn/image-classifier:
    python experiments/resnet_experiment.py                 # scratch only
    python experiments/resnet_experiment.py --pretrained    # also the transfer-learning run
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train import DEFAULTS, train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()

    train(name="resnet_scratch", kind="resnet", model_kwargs={"pretrained": False},
          stats="cifar", augment=True, lr=0.1, epochs=args.epochs, seed=args.seed)
    if args.pretrained:
        train(name="resnet_pretrained", kind="resnet", model_kwargs={"pretrained": True},
              stats="imagenet", augment=True, lr=0.01, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
