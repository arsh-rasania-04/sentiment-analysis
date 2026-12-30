"""Unit tests for Phase 4 unified evaluation and Hinglish error analysis."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest

from src import error_analysis as ea
from src import evaluate as ev
from src.baseline import build_baseline_pipeline
from src.utils import load_config


def _setup_mock_workspace(tmp_path: Path, include_transformers: bool = True) -> dict:
    cfg = load_config()
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_rows = [
        {"uid": f"tr{i}", "raw_text": txt, "clean_text": txt, "label": lbl, "orig_split": "train"}
        for i, (txt, lbl) in enumerate(
            [
                ("bahut mast movie", "positive"),
                ("zabardast amazing", "positive"),
                ("bilkul bakwas", "negative"),
                ("ghatiya service", "negative"),
                ("kal match hai", "neutral"),
                ("report out today", "neutral"),
            ]
        )
    ]
    pd.DataFrame(train_rows).to_csv(processed_dir / "train.csv", index=False)

    test_rows = []
    for i in range(60):
        lbl = ["negative", "neutral", "positive"][i % 3]
        if i % 4 == 0:
            txt = f"waah great job yaar {i}"
        elif i % 4 == 1:
            txt = f"ye bilkul accha nhi h {i}"
        elif i % 4 == 2:
            txt = f"bhotttt mast h bhai {i}"
        else:
            txt = f"this is very good aur simple {i}"
        test_rows.append(
            {"uid": str(i), "raw_text": txt, "clean_text": txt, "label": lbl, "orig_split": "test"}
        )
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    pipeline = build_baseline_pipeline(min_df=1, max_iter=200)
    pipeline.fit([r["clean_text"] for r in train_rows], [r["label"] for r in train_rows])
    joblib.dump(pipeline, tmp_path / cfg["baseline"]["model_path"])

    if include_transformers:
        for model_key, shift in (("xlmr", 1), ("muril", 2)):
            pred_df = test_df[["uid", "raw_text", "clean_text", "label"]].copy()
            labels = ["negative", "neutral", "positive"]
            pred_df["pred_label"] = [labels[(i + shift) % 3] for i in range(len(test_df))]
            pred_df["prob_negative"] = [0.8 if p == "negative" else 0.1 for p in pred_df["pred_label"]]
            pred_df["prob_neutral"] = [0.8 if p == "neutral" else 0.1 for p in pred_df["pred_label"]]
            pred_df["prob_positive"] = [0.8 if p == "positive" else 0.1 for p in pred_df["pred_label"]]
            out_path = tmp_path / cfg["transformer"]["models"][model_key]["test_predictions_path"]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pred_df.to_csv(out_path, index=False)

    return cfg


def test_categorize_failure_mode_covers_all_four_modes() -> None:
    mode, _ = ea.categorize_failure_mode("Waah great job!! 🙄", "waah great job emoji_face_with_rolling_eyes")
    assert mode == "sarcasm"

    mode, _ = ea.categorize_failure_mode("Movie accha nhi tha", "movie accha nhi tha")
    assert mode == "negation"

    mode, _ = ea.categorize_failure_mode("Bohotttt bhot mast", "bohott bhot mast")
    assert mode == "spelling_transliteration"

    mode, _ = ea.categorize_failure_mode("This film is very bad aur boring", "this film is very bad aur boring")
    assert mode == "code_mixed_switching"

    mode, _ = ea.categorize_failure_mode("Monday schedule update", "monday schedule update")
    assert mode == "other_ambiguity"


def test_evaluate_all_models_and_strict_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_partial = _setup_mock_workspace(tmp_path, include_transformers=False)
    monkeypatch.setattr(ev, "PROJECT_ROOT", tmp_path)

    summary_partial = ev.evaluate_all_models(cfg_partial, strict=False)
    assert "baseline" in summary_partial["executed_models"]
    assert {m["model"] for m in summary_partial["missing_models"]} == {"xlmr", "muril"}
    assert (tmp_path / cfg_partial["evaluation"]["test_evaluation_json"]).exists()
    assert (tmp_path / cfg_partial["evaluation"]["test_comparison_csv"]).exists()
    assert (tmp_path / cfg_partial["evaluation"]["combined_confusion_matrix_path"]).exists()

    with pytest.raises(FileNotFoundError):
        ev.evaluate_all_models(cfg_partial, strict=True)

    cfg_full = _setup_mock_workspace(tmp_path, include_transformers=True)
    summary_full = ev.evaluate_all_models(cfg_full, strict=True)
    assert set(summary_full["executed_models"].keys()) == {"baseline", "xlmr", "muril"}
    assert summary_full["missing_models"] == []


def test_error_analysis_exports_at_least_30_examples(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _setup_mock_workspace(tmp_path, include_transformers=True)
    monkeypatch.setattr(ev, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ea, "PROJECT_ROOT", tmp_path)

    ev.evaluate_all_models(cfg, strict=True)
    summary = ea.run_error_analysis(cfg, primary_model="muril", min_examples=35)

    assert summary["exported_examples"] == 35
    out_csv = tmp_path / cfg["evaluation"]["error_analysis_csv"]
    df = pd.read_csv(out_csv)
    assert len(df) == 35
    assert set(df["failure_mode"]).issubset(set(ea.FAILURE_MODES))
    assert df["model_disagreement"].any()

    with pytest.raises(ValueError):
        ea.run_error_analysis(cfg, min_examples=10)
