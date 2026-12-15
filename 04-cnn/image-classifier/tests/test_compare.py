"""compare.py must read the real on-disk layout written by train.py and evaluate.py."""

import json

from src import compare


def _write_run(root, name):
    d = root / name
    d.mkdir()
    hist = {"epoch": [1, 2], "train_loss": [1.0, 0.5], "train_acc": [0.5, 0.8],
            "val_loss": [1.1, 0.7], "val_acc": [0.5, 0.7], "epoch_seconds": [1.0, 1.0], "lr": [0.1, 0.0]}
    (d / "history.json").write_text(json.dumps({
        "name": name, "augment": True, "best_epoch": 2, "mean_epoch_seconds": 1.0,
        "total_train_seconds": 2.0, "history": hist}))
    lat = [{"batch_size": b, "median_ms_per_call": 1.0, "median_ms_per_image": 1.0 / b,
            "throughput_img_per_s": 1000.0 * b} for b in (1, 128)]
    per_class = [{"class": str(i), "precision": 0.7, "recall": 0.7, "f1": 0.7, "support": 1000}
                 for i in range(10)]
    (d / "test_report.json").write_text(json.dumps({
        "kind": "mlp", "model_kwargs": {}, "parameters": 10, "checkpoint_size_mb": 0.1,
        "val_accuracy": 0.7, "test_accuracy": 0.7, "test_macro_f1": 0.7, "test_loss": 0.8,
        "device": "cpu", "latency": lat, "per_class": per_class,
        "top_confusions": [{"true": "cat", "predicted": "dog", "count": 3}] * 3,
        "confusion_matrix": [[1 if i == j else 0 for j in range(10)] for i in range(10)]}))


def test_comparison_rows_from_saved_files(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "RESULTS_DIR", tmp_path)
    _write_run(tmp_path, "run_a")
    runs = compare.load_runs()
    rows = compare.comparison_rows(runs)
    assert rows[0]["final_train_loss"] == 0.5
    assert rows[0]["generalization_gap"] == 0.8 - 0.7
    compare.write_markdown(rows, tmp_path / "comparison.md")
    assert "run_a" in (tmp_path / "comparison.md").read_text()
