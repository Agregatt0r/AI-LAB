# Practice: Choose the output activation and loss for different task types.
# Demonstrates which activation produces valid outputs for each task.

import numpy as np


def identity(z):
    return z


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def softmax(z):
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


OUTPUT_CONFIG = {
    "regression": (identity, "MSE"),
    "binary classification": (sigmoid, "Binary cross-entropy"),
    "multiclass classification": (softmax, "Categorical cross-entropy"),
    "multi-label classification": (sigmoid, "Binary cross-entropy per class"),
}


if __name__ == "__main__":
    z_scalar = np.array([[-2.0]])
    z_multi = np.array([[2.0, 1.0, 0.1]])

    for task, (act, loss) in OUTPUT_CONFIG.items():
        z = z_multi if task == "multiclass classification" else z_scalar
        if task == "multi-label classification":
            z = np.array([[2.0, -1.0, 0.5]])
        out = act(z)
        print(f"{task:<28} activation={act.__name__:<8} loss={loss:<30} output={np.round(out, 3)}")

    # Validity checks
    assert np.allclose(softmax(z_multi).sum(), 1.0)                # distribution
    assert np.all((sigmoid(z_multi) > 0) & (sigmoid(z_multi) < 1))  # bounded per class
    assert identity(z_scalar).item() == -2.0                        # unbounded regression
    print("\nOutput activations produce valid outputs for each task.")
