"""Unified held-out test evaluation comparing Baseline, XLM-RoBERTa, and MuRIL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd

from src.baseline import compute_classification_metrics, save_confusion_matrix_plot
from src.train_transformer import build_prediction_dataframe
from src.utils import PROJECT_ROOT, load_config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DISPLAY_NAMES = {
    "baseline": "Baseline (TF-IDF + LogReg)",
    "xlmr": "XLM-RoBERTa-base",
    "muril": "MuRIL-base-cased",
}


def _evaluate_baseline(
    test_df: pd.DataFrame,
    labels: list[str],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Load trained baseline pipeline, predict on test set, and return metrics."""
    model_path = PROJECT_ROOT / config["baseline"]["model_path"]
    if not model_path.exists():
        return None

    pipeline = joblib.load(model_path)
    texts = test_df["clean_text"].fillna("").astype(str)
    raw_probs = pipeline.predict_proba(texts)
    model_classes = [str(c) for c in pipeline.classes_]
    col_order = [model_classes.index(lbl) for lbl in labels]
    ordered_probs = raw_probs[:, col_order]
    pred_ids = np.argmax(ordered_probs, axis=-1)
    pred_labels = [labels[int(idx)] for idx in pred_ids]

    pred_df = pd.DataFrame(
        {
            "uid": test_df["uid"].values,
            "raw_text": test_df["raw_text"].values,
            "clean_text": test_df["clean_text"].values,
            "label": test_df["label"].values,
            "pred_label": pred_labels,
        }
    )
    for idx, label in enumerate(labels):
        pred_df[f"prob_{label}"] = ordered_probs[:, idx]

    out_csv = PROJECT_ROOT / config["evaluation"]["baseline_test_predictions_path"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_csv, index=False)

    metrics = compute_classification_metrics(test_df["label"], pred_labels, labels=labels)
    return pred_df, metrics


def _predict_transformer_from_checkpoint(
    checkpoint_dir: Path,
    test_df: pd.DataFrame,
    labels: list[str],
    text_column: str,
    max_length: int,
    batch_size: int,
) -> pd.DataFrame:
    """Run inference using a saved Hugging Face checkpoint."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_dir))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    texts = test_df[text_column].fillna("").astype(str).tolist()
    all_logits: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            outputs = model(**enc)
            all_logits.append(outputs.logits.detach().cpu().numpy())

    logits = np.vstack(all_logits) if all_logits else np.zeros((0, len(labels)))
    return build_prediction_dataframe(test_df, logits, labels=labels)


def _evaluate_transformer(
    model_key: str,
    test_df: pd.DataFrame,
    labels: list[str],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any], str] | None:
    """Load saved test predictions or run checkpoint inference for a transformer."""
    transformer_cfg = config["transformer"]
    entry = transformer_cfg["models"][model_key]
    preds_path = PROJECT_ROOT / entry["test_predictions_path"]
    checkpoint_dir = PROJECT_ROOT / entry["output_dir"] / "best_checkpoint"

    source_note = ""
    if preds_path.exists():
        pred_df = pd.read_csv(preds_path)
        if len(pred_df) != len(test_df) or list(pred_df["uid"].astype(str)) != list(
            test_df["uid"].astype(str)
        ):
            raise ValueError(
                f"UID mismatch between {preds_path} and data/processed/test.csv"
            )
        source_note = str(entry["test_predictions_path"])
    elif checkpoint_dir.exists():
        try:
            pred_df = _predict_transformer_from_checkpoint(
                checkpoint_dir=checkpoint_dir,
                test_df=test_df,
                labels=labels,
                text_column=str(transformer_cfg.get("text_column", "clean_text")),
                max_length=int(transformer_cfg.get("max_length", 128)),
                batch_size=int(transformer_cfg.get("eval_batch_size", 64)),
            )
        except ImportError:
            return None
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(preds_path, index=False)
        source_note = str(Path(entry["output_dir"]) / "best_checkpoint")
    else:
        return None

    metrics = compute_classification_metrics(
        test_df["label"], pred_df["pred_label"], labels=labels
    )
    return pred_df, metrics, source_note


def save_combined_confusion_matrices(
    model_results: dict[str, dict[str, Any]],
    labels: list[str],
    output_path: Path,
) -> Path | None:
    """Plot side-by-side confusion matrices for all executed models."""
    if not model_results:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_models = len(model_results)
    fig, axes = plt.subplots(1, n_models, figsize=(5.2 * n_models, 4.6), squeeze=False)

    for idx, (model_key, info) in enumerate(model_results.items()):
        ax = axes[0, idx]
        cm_arr = np.asarray(info["metrics"]["confusion_matrix"])
        im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        macro_f1 = info["metrics"]["macro_f1"]
        ax.set(
            xticks=np.arange(len(labels)),
            yticks=np.arange(len(labels)),
            xticklabels=labels,
            yticklabels=labels,
            xlabel="Predicted",
            ylabel="True" if idx == 0 else "",
            title=f"{DISPLAY_NAMES.get(model_key, model_key)}\nMacro F1: {macro_f1:.4f}",
        )
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

        thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
        for r in range(cm_arr.shape[0]):
            for c in range(cm_arr.shape[1]):
                ax.text(
                    c,
                    r,
                    f"{int(cm_arr[r, c])}",
                    ha="center",
                    va="center",
                    color="white" if cm_arr[r, c] > thresh else "black",
                )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def evaluate_all_models(
    config: dict[str, Any],
    strict: bool = False,
) -> dict[str, Any]:
    """Evaluate all available models on the held-out test set and write reports."""
    processed_dir = PROJECT_ROOT / config["dataset"]["processed_dir"]
    test_df = pd.read_csv(processed_dir / "test.csv")
    labels = list(config["labels"])
    eval_cfg = config["evaluation"]

    executed: dict[str, dict[str, Any]] = {}
    missing_models: list[dict[str, str]] = []
    comparison_rows: list[dict[str, Any]] = []

    baseline_out = _evaluate_baseline(test_df, labels, config)
    if baseline_out is None:
        missing_models.append(
            {
                "model": "baseline",
                "reason": f"Missing {config['baseline']['model_path']}",
            }
        )
    else:
        _, b_metrics = baseline_out
        cm_path = PROJECT_ROOT / "reports" / "baseline_test_confusion_matrix.png"
        save_confusion_matrix_plot(
            b_metrics["confusion_matrix"],
            labels=labels,
            output_path=cm_path,
            title=f"{DISPLAY_NAMES['baseline']} — Test Confusion Matrix",
        )
        executed["baseline"] = {
            "display_name": DISPLAY_NAMES["baseline"],
            "source": str(config["baseline"]["model_path"]),
            "metrics": b_metrics,
            "confusion_matrix_plot": "reports/baseline_test_confusion_matrix.png",
        }

    for model_key in ("xlmr", "muril"):
        t_out = _evaluate_transformer(model_key, test_df, labels, config)
        if t_out is None:
            entry = config["transformer"]["models"][model_key]
            missing_models.append(
                {
                    "model": model_key,
                    "reason": (
                        f"Missing {entry['test_predictions_path']} and runnable "
                        f"{entry['output_dir']}/best_checkpoint"
                    ),
                }
            )
            continue

        _, t_metrics, source_note = t_out
        cm_rel = f"reports/{model_key}_test_confusion_matrix.png"
        save_confusion_matrix_plot(
            t_metrics["confusion_matrix"],
            labels=labels,
            output_path=PROJECT_ROOT / cm_rel,
            title=f"{DISPLAY_NAMES[model_key]} — Test Confusion Matrix",
        )
        executed[model_key] = {
            "display_name": DISPLAY_NAMES[model_key],
            "source": source_note,
            "metrics": t_metrics,
            "confusion_matrix_plot": cm_rel,
        }

    if strict and missing_models:
        missing_names = [m["model"] for m in missing_models]
        raise FileNotFoundError(
            f"Strict evaluation failed; missing test predictions/checkpoints for: {missing_names}"
        )

    for model_key, info in executed.items():
        m = info["metrics"]
        row: dict[str, Any] = {
            "model_key": model_key,
            "model_name": info["display_name"],
            "test_macro_f1": round(m["macro_f1"], 4),
            "test_accuracy": round(m["accuracy"], 4),
        }
        for lbl in labels:
            row[f"{lbl}_precision"] = round(m["per_class"][lbl]["precision"], 4)
            row[f"{lbl}_recall"] = round(m["per_class"][lbl]["recall"], 4)
            row[f"{lbl}_f1"] = round(m["per_class"][lbl]["f1"], 4)
        comparison_rows.append(row)

    comp_path = PROJECT_ROOT / eval_cfg["test_comparison_csv"]
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comparison_rows).to_csv(comp_path, index=False)

    combined_cm_rel = str(eval_cfg["combined_confusion_matrix_path"])
    save_combined_confusion_matrices(
        executed,
        labels=labels,
        output_path=PROJECT_ROOT / combined_cm_rel,
    )

    summary = {
        "split": "test",
        "num_test_samples": int(len(test_df)),
        "labels": labels,
        "executed_models": executed,
        "missing_models": missing_models,
        "artifacts": {
            "test_evaluation_json": str(eval_cfg["test_evaluation_json"]),
            "test_comparison_csv": str(eval_cfg["test_comparison_csv"]),
            "combined_confusion_matrix_path": combined_cm_rel if executed else None,
        },
    }

    eval_json_path = PROJECT_ROOT / eval_cfg["test_evaluation_json"]
    eval_json_path.parent.mkdir(parents=True, exist_ok=True)
    with eval_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all available models on held-out test.csv.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any of baseline, xlmr, or muril artifacts are missing.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = evaluate_all_models(cfg, strict=args.strict)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
