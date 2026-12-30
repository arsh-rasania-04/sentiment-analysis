"""Shared Hugging Face + PyTorch fine-tuning module for XLM-RoBERTa and MuRIL."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baseline import compute_classification_metrics
from src.utils import PROJECT_ROOT, load_config, set_seed


def build_label_mappings(labels: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    """Create deterministic label2id and id2label dictionaries."""
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for idx, label in enumerate(labels)}
    return label2id, id2label


def softmax_logits(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities over class logits."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def build_prediction_dataframe(
    source_df: pd.DataFrame,
    logits: np.ndarray,
    labels: list[str],
) -> pd.DataFrame:
    """Format model logits and source metadata into a standardized prediction table."""
    probs = softmax_logits(np.asarray(logits, dtype=np.float64))
    pred_ids = np.argmax(probs, axis=-1)
    pred_labels = [labels[int(idx)] for idx in pred_ids]

    out = pd.DataFrame(
        {
            "uid": source_df["uid"].values,
            "raw_text": source_df["raw_text"].values,
            "clean_text": source_df["clean_text"].values,
            "label": source_df["label"].values,
            "pred_label": pred_labels,
        }
    )
    for idx, label in enumerate(labels):
        out[f"prob_{label}"] = probs[:, idx]
    return out


def compute_hf_eval_metrics(eval_pred: Any, labels: list[str]) -> dict[str, float]:
    """Compute Macro F1 and accuracy callback for Hugging Face Trainer."""
    logits = eval_pred.predictions[0] if isinstance(eval_pred.predictions, tuple) else eval_pred.predictions
    pred_ids = np.argmax(logits, axis=-1)
    true_ids = eval_pred.label_ids

    y_true = [labels[int(i)] for i in true_ids]
    y_pred = [labels[int(i)] for i in pred_ids]
    metrics = compute_classification_metrics(y_true, y_pred, labels=labels)
    return {
        "macro_f1": float(metrics["macro_f1"]),
        "accuracy": float(metrics["accuracy"]),
    }


def _set_transformer_seeds(seed: int) -> None:
    """Fix Python, NumPy, PyTorch, and Transformers random seeds."""
    import torch
    from transformers import set_seed as hf_set_seed

    set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)


def _make_hf_dataset(
    df: pd.DataFrame,
    tokenizer: Any,
    text_column: str,
    label2id: dict[str, int],
    max_length: int,
) -> Any:
    """Tokenize a pandas DataFrame into a Hugging Face Dataset."""
    from datasets import Dataset

    payload = {
        "text": df[text_column].fillna("").astype(str).tolist(),
        "label": [label2id[str(lbl)] for lbl in df["label"].tolist()],
    }
    ds = Dataset.from_dict(payload)
    ds = ds.map(
        lambda batch: tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        ),
        batched=True,
        remove_columns=["text"],
    )
    return ds


def train_single_trial(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    labels: list[str],
    text_column: str,
    max_length: int,
    learning_rate: float,
    num_train_epochs: int,
    train_batch_size: int,
    eval_batch_size: int,
    weight_decay: float,
    warmup_ratio: float,
    early_stopping_patience: int,
    save_total_limit: int,
    trial_dir: Path,
    seed: int,
    gradient_accumulation_steps: int = 1,
    group_by_length: bool = False,
) -> tuple[Any, Any, dict[str, Any], np.ndarray]:
    """Fine-tune one transformer configuration and return best checkpoint artifacts."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    _set_transformer_seeds(seed)
    label2id, id2label = build_label_mappings(labels)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
    )

    train_ds = _make_hf_dataset(train_df, tokenizer, text_column, label2id, max_length)
    val_ds = _make_hf_dataset(val_df, tokenizer, text_column, label2id, max_length)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    use_fp16 = bool(torch.cuda.is_available())
    use_mps = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and not use_fp16)
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(trial_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        group_by_length=group_by_length,
        dataloader_pin_memory=not use_mps,
        num_train_epochs=num_train_epochs,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=save_total_limit,
        fp16=use_fp16,
        seed=seed,
        data_seed=seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=lambda pred: compute_hf_eval_metrics(pred, labels),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )

    trainer.train()
    val_pred_output = trainer.predict(val_ds)
    val_logits = (
        val_pred_output.predictions[0]
        if isinstance(val_pred_output.predictions, tuple)
        else val_pred_output.predictions
    )
    val_pred_ids = np.argmax(val_logits, axis=-1)
    val_pred_labels = [labels[int(idx)] for idx in val_pred_ids]
    # Score against the labels the trainer actually used, so batch reordering can never misalign them.
    val_true_labels = [labels[int(idx)] for idx in val_pred_output.label_ids]
    val_metrics = compute_classification_metrics(val_true_labels, val_pred_labels, labels=labels)
    return trainer, tokenizer, val_metrics, val_logits


def train_and_tune_transformer(
    config: dict[str, Any],
    model_key: str,
    learning_rates_override: list[float] | None = None,
    epochs_override: int | None = None,
    train_batch_size_override: int | None = None,
    eval_batch_size_override: int | None = None,
    gradient_accumulation_steps_override: int | None = None,
    predict_test: bool = True,
) -> dict[str, Any]:
    """Tune a transformer strictly on validation Macro F1, save checkpoint & reports."""
    seed = int(config.get("seed", 42))
    transformer_cfg = config["transformer"]
    model_entries = transformer_cfg["models"]
    if model_key not in model_entries:
        raise KeyError(f"Unknown transformer key `{model_key}`. Expected one of {list(model_entries)}")

    model_entry = model_entries[model_key]
    model_name = str(model_entry["model_name"])
    labels = list(config["labels"])

    processed_dir = PROJECT_ROOT / config["dataset"]["processed_dir"]
    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")

    text_column = str(transformer_cfg.get("text_column", "clean_text"))
    max_length = int(transformer_cfg.get("max_length", 128))
    num_epochs = int(epochs_override or transformer_cfg.get("num_train_epochs", 4))
    train_batch_size = int(train_batch_size_override or transformer_cfg.get("train_batch_size", 32))
    eval_batch_size = int(eval_batch_size_override or transformer_cfg.get("eval_batch_size", 64))
    grad_accum = int(
        gradient_accumulation_steps_override or transformer_cfg.get("gradient_accumulation_steps", 1)
    )
    group_by_length = bool(transformer_cfg.get("group_by_length", False))
    weight_decay = float(transformer_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(transformer_cfg.get("warmup_ratio", 0.1))
    early_stopping_patience = int(transformer_cfg.get("early_stopping_patience", 2))
    save_total_limit = int(transformer_cfg.get("save_total_limit", 1))
    learning_rates = [
        float(lr)
        for lr in (learning_rates_override or transformer_cfg.get("learning_rates", [2e-5, 3e-5]))
    ]

    output_dir = PROJECT_ROOT / model_entry["output_dir"]
    best_checkpoint_dir = output_dir / "best_checkpoint"
    output_dir.mkdir(parents=True, exist_ok=True)

    best_score: tuple[float, float] = (-1.0, -1.0)
    best_lr: float | None = None
    best_val_metrics: dict[str, Any] | None = None
    best_val_logits: np.ndarray | None = None
    best_trainer: Any = None
    best_tokenizer: Any = None
    trials: list[dict[str, Any]] = []

    for idx, lr in enumerate(learning_rates):
        trial_dir = output_dir / f"_trial_{idx}_lr_{lr:.0e}"
        trainer, tokenizer, val_metrics, val_logits = train_single_trial(
            model_name=model_name,
            train_df=train_df,
            val_df=val_df,
            labels=labels,
            text_column=text_column,
            max_length=max_length,
            learning_rate=lr,
            num_train_epochs=num_epochs,
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
            early_stopping_patience=early_stopping_patience,
            save_total_limit=save_total_limit,
            trial_dir=trial_dir,
            seed=seed,
            gradient_accumulation_steps=grad_accum,
            group_by_length=group_by_length,
        )

        trial_record = {
            "learning_rate": lr,
            "val_macro_f1": val_metrics["macro_f1"],
            "val_accuracy": val_metrics["accuracy"],
        }
        trials.append(trial_record)

        score_key = (val_metrics["macro_f1"], val_metrics["accuracy"])
        if score_key > best_score:
            best_score = score_key
            best_lr = lr
            best_val_metrics = val_metrics
            best_val_logits = val_logits
            best_trainer = trainer
            best_tokenizer = tokenizer
            # Release optimizer states so the next trial does not hold two full GPU states in memory.
            if hasattr(best_trainer, "optimizer"):
                best_trainer.optimizer = None
            if hasattr(best_trainer, "lr_scheduler"):
                best_trainer.lr_scheduler = None
            if hasattr(best_trainer, "model") and best_trainer.model is not None:
                best_trainer.model.to("cpu")
        else:
            del trainer, tokenizer

        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except ImportError:
            pass

    assert best_trainer is not None and best_tokenizer is not None
    assert best_val_metrics is not None and best_val_logits is not None

    if best_checkpoint_dir.exists():
        shutil.rmtree(best_checkpoint_dir)
    best_trainer.save_model(str(best_checkpoint_dir))
    best_tokenizer.save_pretrained(str(best_checkpoint_dir))

    # Clean up intermediate trial checkpoint folders to keep storage minimal on Colab/Drive.
    for path in output_dir.glob("_trial_*"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)

    val_preds_path = PROJECT_ROOT / model_entry["val_predictions_path"]
    val_preds_path.parent.mkdir(parents=True, exist_ok=True)
    val_pred_df = build_prediction_dataframe(val_df, best_val_logits, labels=labels)
    val_pred_df.to_csv(val_preds_path, index=False)

    test_preds_rel: str | None = None
    if predict_test:
        if hasattr(best_trainer, "model") and best_trainer.model is not None:
            best_trainer.model.to(best_trainer.args.device)
        test_df = pd.read_csv(processed_dir / "test.csv")
        label2id, _ = build_label_mappings(labels)
        test_ds = _make_hf_dataset(test_df, best_tokenizer, text_column, label2id, max_length)
        test_output = best_trainer.predict(test_ds)
        test_logits = (
            test_output.predictions[0]
            if isinstance(test_output.predictions, tuple)
            else test_output.predictions
        )
        test_preds_path = PROJECT_ROOT / model_entry["test_predictions_path"]
        test_preds_path.parent.mkdir(parents=True, exist_ok=True)
        test_pred_df = build_prediction_dataframe(test_df, test_logits, labels=labels)
        test_pred_df.to_csv(test_preds_path, index=False)
        test_preds_rel = str(model_entry["test_predictions_path"])

    trials.sort(key=lambda t: (t["val_macro_f1"], t["val_accuracy"]), reverse=True)
    result = {
        "model_key": model_key,
        "model_name": model_name,
        "split_evaluated": "val",
        "seed": seed,
        "text_column": text_column,
        "max_length": max_length,
        "best_params": {
            "learning_rate": best_lr,
            "num_train_epochs": num_epochs,
            "train_batch_size": train_batch_size,
            "gradient_accumulation_steps": grad_accum,
            "effective_batch_size": train_batch_size * grad_accum,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
        },
        "trials": trials,
        "validation_metrics": best_val_metrics,
        "artifacts": {
            "checkpoint_dir": str(Path(model_entry["output_dir"]) / "best_checkpoint"),
            "val_metrics_path": str(model_entry["val_metrics_path"]),
            "val_predictions_path": str(model_entry["val_predictions_path"]),
            "test_predictions_path": test_preds_rel,
        },
    }

    metrics_path = PROJECT_ROOT / model_entry["val_metrics_path"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a Hugging Face transformer on SentiMix.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["xlmr", "muril"],
        help="Transformer model key defined in configs/config.yaml.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--learning-rates",
        type=float,
        nargs="+",
        default=None,
        help="Optional override list of learning rates to tune on validation.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override.")
    parser.add_argument("--train-batch-size", type=int, default=None, help="Optional per-device train batch size override.")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Optional per-device eval batch size override.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Optional gradient accumulation steps override.")
    parser.add_argument(
        "--no-test-predict",
        action="store_true",
        help="Skip exporting held-out test predictions after checkpoint selection.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = train_and_tune_transformer(
        config=cfg,
        model_key=args.model,
        learning_rates_override=args.learning_rates,
        epochs_override=args.epochs,
        train_batch_size_override=args.train_batch_size,
        eval_batch_size_override=args.eval_batch_size,
        gradient_accumulation_steps_override=args.grad_accum,
        predict_test=not args.no_test_predict,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
