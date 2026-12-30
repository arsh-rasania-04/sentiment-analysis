"""Unit tests for the shared Phase 3 transformer training utilities."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import train_transformer as tt
from src.utils import PROJECT_ROOT, load_config


def test_build_label_mappings_roundtrip() -> None:
    labels = ["negative", "neutral", "positive"]
    label2id, id2label = tt.build_label_mappings(labels)
    assert label2id == {"negative": 0, "neutral": 1, "positive": 2}
    assert id2label == {0: "negative", 1: "neutral", 2: "positive"}


def test_softmax_and_prediction_dataframe() -> None:
    logits = np.array([[2.0, 0.0, -1.0], [0.0, 3.0, 1.0]])
    probs = tt.softmax_logits(logits)
    assert np.allclose(probs.sum(axis=1), np.ones(2))

    df = pd.DataFrame(
        {
            "uid": ["10", "20"],
            "raw_text": ["bakwas hai", "theek hai"],
            "clean_text": ["bakwas hai", "theek hai"],
            "label": ["negative", "neutral"],
        }
    )
    out = tt.build_prediction_dataframe(df, logits, labels=["negative", "neutral", "positive"])
    assert list(out.columns) == [
        "uid",
        "raw_text",
        "clean_text",
        "label",
        "pred_label",
        "prob_negative",
        "prob_neutral",
        "prob_positive",
    ]
    assert list(out["pred_label"]) == ["negative", "neutral"]


def test_compute_hf_eval_metrics() -> None:
    eval_pred = SimpleNamespace(
        predictions=np.array([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]),
        label_ids=np.array([0, 1, 2]),
    )
    metrics = tt.compute_hf_eval_metrics(eval_pred, labels=["negative", "neutral", "positive"])
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["accuracy"] == pytest.approx(1.0)


def test_transformer_config_and_notebook_valid() -> None:
    cfg = load_config()
    models = cfg["transformer"]["models"]
    assert models["xlmr"]["model_name"] == "xlm-roberta-base"
    assert models["muril"]["model_name"] == "google/muril-base-cased"

    nb_path = PROJECT_ROOT / "notebooks" / "train_transformers_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8


def test_train_and_tune_transformer_selects_best_lr_with_mock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)
    for split_name in ("train", "val", "test"):
        pd.DataFrame(
            {
                "uid": ["1", "2", "3"],
                "raw_text": ["bakwas", "theek", "mast"],
                "clean_text": ["bakwas", "theek", "mast"],
                "label": ["negative", "neutral", "positive"],
                "orig_split": [split_name] * 3,
            }
        ).to_csv(processed_dir / f"{split_name}.csv", index=False)

    monkeypatch.setattr(tt, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tt, "_make_hf_dataset", lambda df, *args, **kwargs: df)

    class DummyTrainer:
        def __init__(self, score_high: bool) -> None:
            self.score_high = score_high

        def save_model(self, out_dir: str) -> None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "config.json").write_text("{}", encoding="utf-8")

        def predict(self, _ds: object) -> SimpleNamespace:
            if self.score_high:
                logits = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
            else:
                logits = np.array([[5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
            return SimpleNamespace(predictions=logits)

    class DummyTokenizer:
        def save_pretrained(self, out_dir: str) -> None:
            (Path(out_dir) / "tokenizer.json").write_text("{}", encoding="utf-8")

    def fake_single_trial(**kwargs: object) -> tuple[DummyTrainer, DummyTokenizer, dict[str, object], np.ndarray]:
        lr = kwargs["learning_rate"]
        trial_dir = Path(str(kwargs["trial_dir"]))
        trial_dir.mkdir(parents=True, exist_ok=True)
        is_best = lr == 3e-5
        logits = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]) if is_best else np.zeros((3, 3))
        metrics = {
            "macro_f1": 0.90 if is_best else 0.40,
            "accuracy": 0.90 if is_best else 0.40,
            "per_class": {},
            "labels": ["negative", "neutral", "positive"],
            "confusion_matrix": [],
        }
        return DummyTrainer(is_best), DummyTokenizer(), metrics, logits

    monkeypatch.setattr(tt, "train_single_trial", fake_single_trial)

    cfg = load_config()
    cfg["dataset"]["processed_dir"] = "data/processed"
    result = tt.train_and_tune_transformer(
        config=cfg,
        model_key="muril",
        learning_rates_override=[2e-5, 3e-5],
        predict_test=True,
    )

    assert result["best_params"]["learning_rate"] == 3e-5
    assert (tmp_path / "models" / "muril" / "best_checkpoint" / "config.json").exists()
    assert (tmp_path / "reports" / "muril_val_metrics.json").exists()
    assert (tmp_path / "reports" / "muril_val_predictions.csv").exists()
    assert (tmp_path / "reports" / "muril_test_predictions.csv").exists()
    assert not list((tmp_path / "models" / "muril").glob("_trial_*"))
