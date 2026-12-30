"""Unit tests for the Phase 2 TF-IDF + Logistic Regression baseline."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from src.baseline import (
    build_baseline_pipeline,
    compute_classification_metrics,
    save_confusion_matrix_plot,
    tune_on_validation,
)


def _sample_dataset() -> tuple[list[str], list[str], list[str], list[str]]:
    train_texts = [
        "bahut accha movie h mast",
        "superb acting ekdam zabardast",
        "love this song amazing yaar",
        "bilkul bakwas ghatiya film",
        "bekar service worst experience",
        "hate this crap boring",
        "theek thak h normal day",
        "kal match 8 baje h",
        "just saw the news <url>",
        "<user> bahut badhiya kaam",
        "<user> sharm karo bekar",
        "report published today",
    ]
    train_labels = [
        "positive",
        "positive",
        "positive",
        "negative",
        "negative",
        "negative",
        "neutral",
        "neutral",
        "neutral",
        "positive",
        "negative",
        "neutral",
    ]
    val_texts = [
        "mast film h yaar",
        "ghatiya aur bekar",
        "normal news today <url>",
        "zabardast song love it",
        "worst service ever",
        "match at 8 pm",
    ]
    val_labels = [
        "positive",
        "negative",
        "neutral",
        "positive",
        "negative",
        "neutral",
    ]
    return train_texts, train_labels, val_texts, val_labels


def test_feature_union_preserves_special_and_single_char_tokens() -> None:
    pipeline = build_baseline_pipeline(min_df=1)
    train_texts, train_labels, _, _ = _sample_dataset()
    pipeline.fit(train_texts, train_labels)

    word_vocab = pipeline.named_steps["features"].transformer_list[0][1].vocabulary_
    assert "<url>" in word_vocab
    assert "<user>" in word_vocab
    assert "h" in word_vocab


def test_tune_on_validation_and_joblib_roundtrip(tmp_path: Path) -> None:
    train_texts, train_labels, val_texts, val_labels = _sample_dataset()
    labels = ["negative", "neutral", "positive"]
    baseline_cfg = {
        "min_df": 1,
        "max_word_features": 500,
        "max_char_features": 500,
        "sublinear_tf": True,
        "max_iter": 200,
        "search_space": {
            "word_ngram_ranges": [[1, 2]],
            "char_ngram_ranges": [[3, 4]],
            "c_values": [0.5, 2.0],
            "class_weights": [None, "balanced"],
        },
    }

    pipeline, best_params, trials = tune_on_validation(
        train_texts=train_texts,
        train_labels=train_labels,
        val_texts=val_texts,
        val_labels=val_labels,
        labels=labels,
        baseline_cfg=baseline_cfg,
        seed=42,
    )

    assert len(trials) == 4
    assert best_params["C"] in (0.5, 2.0)

    preds = pipeline.predict(val_texts)
    probs = pipeline.predict_proba(val_texts)
    assert probs.shape == (len(val_texts), 3)

    metrics = compute_classification_metrics(val_labels, preds, labels=labels)
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert np.asarray(metrics["confusion_matrix"]).shape == (3, 3)

    model_file = tmp_path / "baseline.joblib"
    joblib.dump(pipeline, model_file)
    reloaded = joblib.load(model_file)
    assert list(reloaded.predict(val_texts)) == list(preds)

    plot_file = tmp_path / "cm.png"
    save_confusion_matrix_plot(metrics["confusion_matrix"], labels, plot_file)
    assert plot_file.exists() and plot_file.stat().st_size > 0
