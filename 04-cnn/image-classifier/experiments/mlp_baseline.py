"""Experiment 1: MLP baseline on CIFAR-10 with the shared recipe.

Run from 04-cnn/image-classifier:
    python experiments/mlp_baseline.py            # full run
    python experiments/mlp_baseline.py --epochs 2 # smoke test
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
    args = parser.parse_args()
    # MLP: no spatial prior, so augmentation is applied the same way as for the other models.
    train(name="mlp_baseline", kind="mlp", model_kwargs={"hidden": (1024, 512), "dropout": 0.2},
          stats="cifar", augment=True, lr=0.05, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
