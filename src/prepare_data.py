"""Dataset download, CoNLL parsing, deduplication, and stratified splitting."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from src.preprocess import PreprocessConfig, clean_text, fix_mojibake, normalization_key
from src.utils import PROJECT_ROOT, load_config, set_seed


def download_file(url: str, destination: Path, timeout: int = 60) -> Path:
    """Download a file from `url` to `destination` if it does not already exist."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    response = requests.get(url, timeout=timeout, stream=True)
    response.raise_for_status()
    with destination.open("wb") as f:
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)
    return destination


def ensure_raw_dataset(config: dict[str, Any], force_download: bool = False) -> Path:
    """Ensure all SentiMix raw files exist locally under `raw_dir`."""
    dataset_cfg = config["dataset"]
    raw_dir = PROJECT_ROOT / dataset_cfg["raw_dir"]
    files = dataset_cfg["files"]
    urls = dataset_cfg["urls"]

    for key, filename in files.items():
        dest = raw_dir / filename
        if force_download and dest.exists():
            dest.unlink()
        download_file(urls[key], dest)
    return raw_dir


def parse_sentimix_conll(path: Path, has_label: bool = True) -> list[dict[str, str]]:
    """Parse a SemEval-2020 SentiMix CoNLL file into tweet records."""
    records: list[dict[str, str]] = []
    uid: str | None = None
    label: str | None = None
    tokens: list[str] = []

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                if uid is not None:
                    records.append(
                        {
                            "uid": uid,
                            "raw_text": fix_mojibake(" ".join(tokens)),
                            "label": label or "",
                        }
                    )
                    uid = None
                    label = None
                    tokens = []
                continue

            parts = line.split("\t")
            if parts[0] == "meta":
                if uid is not None:
                    records.append(
                        {
                            "uid": uid,
                            "raw_text": fix_mojibake(" ".join(tokens)),
                            "label": label or "",
                        }
                    )
                uid = parts[1].strip()
                label = parts[2].strip().lower() if (has_label and len(parts) > 2) else ""
                tokens = []
            else:
                tokens.append(parts[0])

    if uid is not None:
        records.append(
            {
                "uid": uid,
                "raw_text": fix_mojibake(" ".join(tokens)),
                "label": label or "",
            }
        )
    return records


def load_test_labels(path: Path) -> dict[str, str]:
    """Load `Uid,Sentiment` mapping from `test_labels_hinglish.txt`."""
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mapping[row["Uid"].strip()] = row["Sentiment"].strip().lower()
    return mapping


def load_raw_dataframe(config: dict[str, Any]) -> pd.DataFrame:
    """Load train, dev, and labeled test splits into a single unified DataFrame."""
    dataset_cfg = config["dataset"]
    raw_dir = PROJECT_ROOT / dataset_cfg["raw_dir"]
    files = dataset_cfg["files"]

    train_records = parse_sentimix_conll(raw_dir / files["train"], has_label=True)
    for r in train_records:
        r["orig_split"] = "train"

    dev_records = parse_sentimix_conll(raw_dir / files["dev"], has_label=True)
    for r in dev_records:
        r["orig_split"] = "dev"

    test_records = parse_sentimix_conll(raw_dir / files["test_text"], has_label=False)
    test_label_map = load_test_labels(raw_dir / files["test_labels"])
    for r in test_records:
        r["label"] = test_label_map[r["uid"]]
        r["orig_split"] = "test"

    df = pd.DataFrame(train_records + dev_records + test_records)
    allowed_labels = set(config["labels"])
    invalid = set(df["label"].unique()) - allowed_labels
    if invalid:
        raise ValueError(f"Unexpected sentiment labels found: {invalid}")
    return df


def deduplicate_dataframe(
    df: pd.DataFrame,
    preprocess_cfg: PreprocessConfig,
    min_tokens: int = 1,
    drop_conflicting_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean texts, filter empty/short rows, and deduplicate on canonical keys."""
    working = df.copy()
    working["clean_text"] = working["raw_text"].map(lambda t: clean_text(t, preprocess_cfg))
    working["dedup_key"] = working["raw_text"].map(
        lambda t: normalization_key(t, preprocess_cfg)
    )

    token_counts = working["clean_text"].str.split().map(len)
    non_empty_mask = (working["dedup_key"] != "") & (token_counts >= min_tokens)
    dropped_short = int((~non_empty_mask).sum())
    working = working.loc[non_empty_mask].reset_index(drop=True)

    # Group by canonical deduplication key to detect consistent duplicates and label conflicts.
    labels_by_key: dict[str, set[str]] = defaultdict(set)
    for key, label in zip(working["dedup_key"], working["label"]):
        labels_by_key[key].add(label)

    conflicting_keys = {k for k, lbls in labels_by_key.items() if len(lbls) > 1}
    dropped_conflict_rows = 0
    if drop_conflicting_duplicates and conflicting_keys:
        conflict_mask = working["dedup_key"].isin(conflicting_keys)
        dropped_conflict_rows = int(conflict_mask.sum())
        working = working.loc[~conflict_mask].reset_index(drop=True)

    before_dedup = len(working)
    working = working.drop_duplicates(subset=["dedup_key"], keep="first").reset_index(drop=True)
    dropped_exact_or_norm_dups = before_dedup - len(working)

    stats = {
        "raw_rows": int(len(df)),
        "dropped_short_or_empty": dropped_short,
        "conflicting_key_groups": int(len(conflicting_keys)),
        "dropped_conflicting_rows": dropped_conflict_rows,
        "dropped_consistent_duplicates": int(dropped_exact_or_norm_dups),
        "deduplicated_rows": int(len(working)),
    }
    return working, stats


def stratified_split_with_zero_overlap(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic stratified train/val/test splits and assert zero overlap."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df["label"],
        random_state=seed,
    )
    relative_test_size = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    assert_zero_overlap(train_df, val_df, test_df)
    return train_df, val_df, test_df


def assert_zero_overlap(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Assert zero text/key overlap across train, validation, and test splits."""
    for col in ("dedup_key", "clean_text"):
        if col not in train_df.columns:
            continue
        tr = set(train_df[col])
        va = set(val_df[col])
        te = set(test_df[col])
        if tr & va or tr & te or va & te:
            raise AssertionError(
                f"Detected overlap on `{col}`: "
                f"train∩val={len(tr & va)}, train∩test={len(tr & te)}, val∩test={len(va & te)}"
            )


def prepare_splits(
    config: dict[str, Any],
    download: bool = True,
    force_download: bool = False,
) -> dict[str, Any]:
    """Run full Phase 1 pipeline: optional download, clean, dedup, split, and save."""
    set_seed(int(config.get("seed", 42)))

    if download:
        ensure_raw_dataset(config, force_download=force_download)

    raw_df = load_raw_dataframe(config)
    preprocess_cfg = PreprocessConfig.from_dict(config.get("preprocessing"))
    split_cfg = config["splits"]

    dedup_df, dedup_stats = deduplicate_dataframe(
        raw_df,
        preprocess_cfg=preprocess_cfg,
        min_tokens=int(split_cfg.get("min_tokens", 1)),
        drop_conflicting_duplicates=bool(split_cfg.get("drop_conflicting_duplicates", True)),
    )

    train_df, val_df, test_df = stratified_split_with_zero_overlap(
        dedup_df,
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        seed=int(config.get("seed", 42)),
    )

    processed_dir = PROJECT_ROOT / config["dataset"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    export_cols = ["uid", "raw_text", "clean_text", "label", "orig_split"]

    train_df[export_cols].to_csv(processed_dir / "train.csv", index=False)
    val_df[export_cols].to_csv(processed_dir / "val.csv", index=False)
    test_df[export_cols].to_csv(processed_dir / "test.csv", index=False)

    summary = {
        "dataset": config["dataset"]["name"],
        "source_repo": config["dataset"]["source_repo"],
        "seed": int(config.get("seed", 42)),
        "deduplication": dedup_stats,
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "labels": dict(Counter(train_df["label"])),
            },
            "val": {
                "rows": int(len(val_df)),
                "labels": dict(Counter(val_df["label"])),
            },
            "test": {
                "rows": int(len(test_df)),
                "labels": dict(Counter(test_df["label"])),
            },
        },
        "zero_overlap_verified": True,
    }

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with (reports_dir / "data_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=False)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SemEval-2020 SentiMix Hinglish splits.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Skip downloading and read existing files from raw_dir.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download raw dataset files even if present.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = prepare_splits(
        cfg,
        download=not args.no_download,
        force_download=args.force_download,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
