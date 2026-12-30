"""Unit and data-integrity tests for Hinglish preprocessing and stratified splits."""

from __future__ import annotations

import pandas as pd
import pytest

from src.prepare_data import (
    assert_zero_overlap,
    deduplicate_dataframe,
    stratified_split_with_zero_overlap,
)
from src.preprocess import (
    PreprocessConfig,
    clean_text,
    demojize_text,
    fix_mojibake,
    normalization_key,
    normalize_repeated_chars,
    replace_mentions,
    replace_urls,
    strip_hashtag_symbols,
)
from src.utils import PROJECT_ROOT


def test_replace_urls_standard_and_conll() -> None:
    assert replace_urls("Dekho https://t.co/abc123 mast hai") == "Dekho  <url>  mast hai"
    assert replace_urls("Visit www.example.com now") == "Visit  <url>  now"
    assert replace_urls("Check https // t . co / HmH8M7PTaK") == "Check  <url> "
    assert replace_urls("Check https // t co / XPCzJ7GFqC") == "Check  <url> "
    assert replace_urls("Check https // tco / 5RSlSbZNtt") == "Check  <url> "


def test_replace_mentions_preserves_following_words() -> None:
    assert replace_mentions("@rahul_123 kya haal hai") == " <user>  kya haal hai"
    assert replace_mentions("@ nehantics Haan yaar") == " <user>  Haan yaar"
    # Trailing underscore in `@ Heisunberg _` must not swallow the next Hinglish word `Agr`.
    cleaned = clean_text("@ 454dkhan @ Heisunberg _ Agr kse ko")
    assert cleaned == "<user> <user> _ agr kse ko"


def test_strip_hashtag_symbols() -> None:
    assert strip_hashtag_symbols("#BestMovie ever") == "BestMovie ever"
    assert strip_hashtag_symbols("# deshkamahatyohar hai") == "deshkamahatyohar hai"


def test_fix_mojibake_and_demojize() -> None:
    repaired = fix_mojibake("Itni importance chahiye ðŸ˜… â€¦")
    assert "😅" in repaired
    assert "…" in repaired
    assert demojize_text("mast😍") == "mast emoji_smiling_face_with_heart_eyes "
    assert clean_text("ni tou ðŸ˜…") == "ni tou emoji_grinning_face_with_sweat"


def test_normalize_repeated_chars_preserves_numbers() -> None:
    assert normalize_repeated_chars("bohotttt yaarrrr 2020 1000", max_repeat=2) == (
        "bohott yaarr 2020 1000"
    )
    assert normalize_repeated_chars("sooooo", max_repeat=1) == "so"
    with pytest.raises(ValueError):
        normalize_repeated_chars("abc", max_repeat=0)


def test_clean_text_handles_non_string_and_whitespace() -> None:
    assert clean_text(None) == ""  # type: ignore[arg-type]
    assert clean_text("  Bahut   ACCHA\n\tbhai!!  ") == "bahut accha bhai!!"


def test_deduplicate_dataframe_drops_consistent_and_conflicting_duplicates() -> None:
    raw_df = pd.DataFrame(
        [
            {"uid": "1", "raw_text": "@user1 Bohotttt mast movie!! https://t.co/111", "label": "positive", "orig_split": "train"},
            {"uid": "2", "raw_text": "@user2 Bohottt mast movie https://t.co/222", "label": "positive", "orig_split": "dev"},
            {"uid": "3", "raw_text": "Ye movie theek thi", "label": "neutral", "orig_split": "train"},
            {"uid": "4", "raw_text": "Ye movie theek thi!!", "label": "negative", "orig_split": "test"},
            {"uid": "5", "raw_text": "Ekdam bakwas hai", "label": "negative", "orig_split": "train"},
            {"uid": "6", "raw_text": "https://t.co/onlyurl", "label": "neutral", "orig_split": "train"},
        ]
    )
    dedup_df, stats = deduplicate_dataframe(
        raw_df,
        preprocess_cfg=PreprocessConfig(),
        min_tokens=1,
        drop_conflicting_duplicates=True,
    )
    # Row 1 & 2 share normalized key with consistent label -> 1 kept.
    # Row 3 & 4 share normalized key with conflicting labels -> both dropped.
    # Row 5 kept. Row 6 has `<url>` (1 token) kept.
    assert stats["conflicting_key_groups"] == 1
    assert stats["dropped_conflicting_rows"] == 2
    assert stats["dropped_consistent_duplicates"] == 1
    assert set(dedup_df["uid"]) == {"1", "5", "6"}


def test_stratified_split_zero_overlap_and_assertion() -> None:
    rows = []
    for i in range(60):
        label = ["negative", "neutral", "positive"][i % 3]
        raw = f"Hinglish sample tweet number {i} {label}"
        rows.append(
            {
                "uid": str(i),
                "raw_text": raw,
                "clean_text": clean_text(raw),
                "dedup_key": normalization_key(raw),
                "label": label,
                "orig_split": "train",
            }
        )
    df = pd.DataFrame(rows)
    tr, va, te = stratified_split_with_zero_overlap(
        df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
    )
    assert len(tr) == 42
    assert len(va) == 9
    assert len(te) == 9
    assert_zero_overlap(tr, va, te)

    # Injecting an overlapping text must trigger AssertionError.
    leaked_va = pd.concat([va, tr.iloc[[0]]], ignore_index=True)
    with pytest.raises(AssertionError):
        assert_zero_overlap(tr, leaked_va, te)


@pytest.mark.skipif(
    not (PROJECT_ROOT / "data" / "processed" / "train.csv").exists(),
    reason="Processed splits not generated yet",
)
def test_processed_splits_have_zero_overlap_and_valid_schema() -> None:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    tr = pd.read_csv(processed_dir / "train.csv")
    va = pd.read_csv(processed_dir / "val.csv")
    te = pd.read_csv(processed_dir / "test.csv")

    expected_cols = ["uid", "raw_text", "clean_text", "label", "orig_split"]
    for split_df in (tr, va, te):
        assert list(split_df.columns) == expected_cols
        assert split_df["clean_text"].isna().sum() == 0
        assert (split_df["clean_text"].str.strip() == "").sum() == 0
        assert set(split_df["label"].unique()) == {"negative", "neutral", "positive"}

    tr_keys = set(tr["raw_text"].map(normalization_key))
    va_keys = set(va["raw_text"].map(normalization_key))
    te_keys = set(te["raw_text"].map(normalization_key))
    assert not (tr_keys & va_keys)
    assert not (tr_keys & te_keys)
    assert not (va_keys & te_keys)

    tr_clean = set(tr["clean_text"])
    va_clean = set(va["clean_text"])
    te_clean = set(te["clean_text"])
    assert not (tr_clean & va_clean)
    assert not (tr_clean & te_clean)
    assert not (va_clean & te_clean)
