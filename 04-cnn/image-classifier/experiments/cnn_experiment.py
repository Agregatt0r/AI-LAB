"""Experiment 2: our CNN on CIFAR-10, plus an ablation on BatchNorm, Dropout and augmentation.

The main run uses BN + Dropout + augmentation. Ablations change exactly one factor each.
Run from 04-cnn/image-classifier:
    python experiments/cnn_experiment.py                 # main CNN
    python experiments/cnn_experiment.py --ablation      # also run the ablations
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train import DEFAULTS, train  # noqa: E402

MAIN_KWARGS = {"base_width": 32, "n_stages": 3, "convs_per_stage": 2, "use_bn": True, "dropout": 0.3}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--ablation", action="store_true")
    args = parser.parse_args()

    train(name="cnn_main", kind="cnn", model_kwargs=MAIN_KWARGS, augment=True,
          lr=0.05, epochs=args.epochs, seed=args.seed)
    if args.ablation:
        ablations = {
            "cnn_no_bn": ({**MAIN_KWARGS, "use_bn": False}, True),
            "cnn_no_dropout": ({**MAIN_KWARGS, "dropout": 0.0}, True),
            "cnn_no_augment": (MAIN_KWARGS, False),
        }
        for name, (kwargs, augment) in ablations.items():
            # no-BN without a smaller LR is known to be unstable; keep the LR fixed for a fair single-factor change
            train(name=name, kind="cnn", model_kwargs=kwargs, augment=augment,
                  lr=0.05, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
