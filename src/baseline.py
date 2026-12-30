"""Word + char n-gram TF-IDF + Logistic Regression baseline for Hinglish sentiment."""

from __future__ import annotations

import argparse
import inspect
import json
from itertools import product
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline

from src.utils import PROJECT_ROOT, load_config, set_seed

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Preserves `<url>` / `<user>` special tokens as well as 1-char Hinglish words (`h`, `k`, `m`).
HINGLISH_WORD_TOKEN_PATTERN = r"(?u)<[a-z]+>|\b\w+\b"


def build_feature_union(
    word_ngram_range: tuple[int, int] = (1, 2),
    char_ngram_range: tuple[int, int] = (3, 5),
    min_df: int = 2,
    max_word_features: int = 50000,
    max_char_features: int = 60000,
    sublinear_tf: bool = True,
) -> FeatureUnion:
    """Create a FeatureUnion combining word n-grams and character-wb n-grams."""
    word_vec = TfidfVectorizer(
        analyzer="word",
        token_pattern=HINGLISH_WORD_TOKEN_PATTERN,
        ngram_range=word_ngram_range,
        min_df=min_df,
        max_features=max_word_features,
        sublinear_tf=sublinear_tf,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=char_ngram_range,
        min_df=min_df,
        max_features=max_char_features,
        sublinear_tf=sublinear_tf,
    )
    return FeatureUnion(
        transformer_list=[
            ("word_tfidf", word_vec),
            ("char_tfidf", char_vec),
        ]
    )


def _make_logreg(
    c_value: float,
    class_weight: str | None,
    max_iter: int,
    seed: int,
) -> LogisticRegression:
    """Instantiate LogisticRegression without deprecation warnings across sklearn versions."""
    kwargs: dict[str, Any] = {
        "class_weight": class_weight,
        "max_iter": max_iter,
        "random_state": seed,
    }
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        kwargs["alpha"] = 1.0 / c_value
    else:
        kwargs["C"] = c_value
    return LogisticRegression(**kwargs)


def build_baseline_pipeline(
    word_ngram_range: tuple[int, int] = (1, 2),
    char_ngram_range: tuple[int, int] = (3, 5),
    c_value: float = 1.0,
    class_weight: str | None = None,
    min_df: int = 2,
    max_word_features: int = 50000,
    max_char_features: int = 60000,
    sublinear_tf: bool = True,
    max_iter: int = 1000,
    seed: int = 42,
) -> Pipeline:
    """Build an end-to-end TF-IDF FeatureUnion + LogisticRegression pipeline."""
    features = build_feature_union(
        word_ngram_range=word_ngram_range,
        char_ngram_range=char_ngram_range,
        min_df=min_df,
        max_word_features=max_word_features,
        max_char_features=max_char_features,
        sublinear_tf=sublinear_tf,
    )
    clf = _make_logreg(
        c_value=c_value,
        class_weight=class_weight,
        max_iter=max_iter,
        seed=seed,
    )
    return Pipeline([("features", features), ("clf", clf)])


def compute_classification_metrics(
    y_true: list[str] | pd.Series,
    y_pred: list[str] | np.ndarray,
    labels: list[str],
) -> dict[str, Any]:
    """Compute Macro F1, accuracy, per-class precision/recall/F1, and confusion matrix."""
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {
        label: {
            "precision": float(report[label]["precision"]),
            "recall": float(report[label]["recall"]),
            "f1": float(report[label]["f1-score"]),
            "support": int(report[label]["support"]),
        }
        for label in labels
    }

    return {
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "per_class": per_class,
        "labels": labels,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray | list[list[int]],
    labels: list[str],
    output_path: Path,
    title: str = "Baseline Validation Confusion Matrix",
) -> Path:
    """Save an annotated confusion matrix heatmap to disk."""
    cm_arr = np.asarray(cm)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Label",
        ylabel="True Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                f"{int(cm_arr[i, j])}",
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def tune_on_validation(
    train_texts: pd.Series | list[str],
    train_labels: pd.Series | list[str],
    val_texts: pd.Series | list[str],
    val_labels: pd.Series | list[str],
    labels: list[str],
    baseline_cfg: dict[str, Any],
    seed: int = 42,
) -> tuple[Pipeline, dict[str, Any], list[dict[str, Any]]]:
    """Tune TF-IDF + LogisticRegression strictly on the validation set.

    Vectorizer matrices are cached per (word_ngram_range, char_ngram_range) pair
    before sweeping regularization C and class_weight, then the winning end-to-end
    Pipeline is refit on `train_texts` for clean serialization.
    """
    search_cfg = baseline_cfg["search_space"]
    word_ranges = [tuple(r) for r in search_cfg["word_ngram_ranges"]]
    char_ranges = [tuple(r) for r in search_cfg["char_ngram_ranges"]]
    c_values = [float(c) for c in search_cfg["c_values"]]
    class_weights = list(search_cfg["class_weights"])

    min_df = int(baseline_cfg.get("min_df", 2))
    max_word_features = int(baseline_cfg.get("max_word_features", 50000))
    max_char_features = int(baseline_cfg.get("max_char_features", 60000))
    sublinear_tf = bool(baseline_cfg.get("sublinear_tf", True))
    max_iter = int(baseline_cfg.get("max_iter", 1000))

    trials: list[dict[str, Any]] = []
    best_params: dict[str, Any] | None = None
    best_score: tuple[float, float] = (-1.0, -1.0)

    for word_range, char_range in product(word_ranges, char_ranges):
        features = build_feature_union(
            word_ngram_range=word_range,
            char_ngram_range=char_range,
            min_df=min_df,
            max_word_features=max_word_features,
            max_char_features=max_char_features,
            sublinear_tf=sublinear_tf,
        )
        x_train = features.fit_transform(train_texts)
        x_val = features.transform(val_texts)

        for c_val, cw in product(c_values, class_weights):
            clf = _make_logreg(
                c_value=c_val,
                class_weight=cw,
                max_iter=max_iter,
                seed=seed,
            )
            clf.fit(x_train, train_labels)
            val_preds = clf.predict(x_val)

            val_macro_f1 = float(
                f1_score(val_labels, val_preds, labels=labels, average="macro", zero_division=0)
            )
            val_acc = float(accuracy_score(val_labels, val_preds))

            trial = {
                "word_ngram_range": list(word_range),
                "char_ngram_range": list(char_range),
                "C": c_val,
                "class_weight": cw,
                "val_macro_f1": val_macro_f1,
                "val_accuracy": val_acc,
            }
            trials.append(trial)

            score_key = (val_macro_f1, val_acc)
            if score_key > best_score:
                best_score = score_key
                best_params = {
                    "word_ngram_range": word_range,
                    "char_ngram_range": char_range,
                    "C": c_val,
                    "class_weight": cw,
                }

    assert best_params is not None
    trials.sort(key=lambda t: (t["val_macro_f1"], t["val_accuracy"]), reverse=True)

    best_pipeline = build_baseline_pipeline(
        word_ngram_range=best_params["word_ngram_range"],
        char_ngram_range=best_params["char_ngram_range"],
        c_value=best_params["C"],
        class_weight=best_params["class_weight"],
        min_df=min_df,
        max_word_features=max_word_features,
        max_char_features=max_char_features,
        sublinear_tf=sublinear_tf,
        max_iter=max_iter,
        seed=seed,
    )
    best_pipeline.fit(train_texts, train_labels)
    return best_pipeline, best_params, trials


def train_and_evaluate_baseline(config: dict[str, Any]) -> dict[str, Any]:
    """Train, validate, save, and report the TF-IDF + LogisticRegression baseline."""
    seed = int(config.get("seed", 42))
    set_seed(seed)

    processed_dir = PROJECT_ROOT / config["dataset"]["processed_dir"]
    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")

    labels = list(config["labels"])
    baseline_cfg = config["baseline"]

    pipeline, best_params, trials = tune_on_validation(
        train_texts=train_df["clean_text"].fillna(""),
        train_labels=train_df["label"],
        val_texts=val_df["clean_text"].fillna(""),
        val_labels=val_df["label"],
        labels=labels,
        baseline_cfg=baseline_cfg,
        seed=seed,
    )

    val_preds = pipeline.predict(val_df["clean_text"].fillna(""))
    val_metrics = compute_classification_metrics(val_df["label"], val_preds, labels=labels)

    model_path = PROJECT_ROOT / baseline_cfg["model_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    cm_plot_path = PROJECT_ROOT / baseline_cfg["confusion_matrix_path"]
    save_confusion_matrix_plot(
        cm=val_metrics["confusion_matrix"],
        labels=labels,
        output_path=cm_plot_path,
        title="Baseline (TF-IDF + LogReg) — Validation Confusion Matrix",
    )

    result = {
        "model": "tfidf_word_char_logreg",
        "split_evaluated": "val",
        "seed": seed,
        "best_params": {
            "word_ngram_range": list(best_params["word_ngram_range"]),
            "char_ngram_range": list(best_params["char_ngram_range"]),
            "C": best_params["C"],
            "class_weight": best_params["class_weight"],
        },
        "num_trials": len(trials),
        "top_5_trials": trials[:5],
        "validation_metrics": val_metrics,
        "artifacts": {
            "model_path": str(baseline_cfg["model_path"]),
            "metrics_path": str(baseline_cfg["metrics_path"]),
            "confusion_matrix_path": str(baseline_cfg["confusion_matrix_path"]),
        },
    }

    metrics_path = PROJECT_ROOT / baseline_cfg["metrics_path"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & tune TF-IDF + LogReg baseline.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = train_and_evaluate_baseline(cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
