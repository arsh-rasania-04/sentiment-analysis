"""Export and categorize misclassified test examples across Hinglish failure modes."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluate import evaluate_all_models
from src.utils import PROJECT_ROOT, load_config

FAILURE_MODES = (
    "sarcasm",
    "negation",
    "spelling_transliteration",
    "code_mixed_switching",
    "other_ambiguity",
)

SARCASM_PATTERNS = [
    re.compile(r"\b(?:wa+h+|wah|shabash|shabaash|kya baat|accha ji|bade log|mazaak|mazak)\b", re.I),
    re.compile(r"\b(?:great job|well done|genius|slow clap|congrats|congratulations|sarcasm|irony)\b", re.I),
    re.compile(r"emoji_(?:rolling_on_the_floor_laughing|face_with_tears_of_joy|face_with_rolling_eyes|smirking_face|upside_down_face|clown_face)", re.I),
]

NEGATION_PATTERN = re.compile(
    r"\b(?:not|no|never|neither|nor|nothing|nowhere|hardly|scarcely|without|"
    r"nahi|nhi|na|mat|bin|bina|ghanta|kuch\s+nhi|kuch\s+nahi|bilkul\s+nhi|bilkul\s+nahi)\b"
    r"|n't\b",
    flags=re.I,
)

# Common Hinglish spelling/transliteration variants, abbreviations, and elongated words.
TRANSLIT_VARIANT_PATTERN = re.compile(
    r"\b(?:nhi|nahe|bhot|bohot|bhut|boht|achha|accha|acha|kyu|kyun|kya|kaise|kese|"
    r"tou|toh|thk|theek|thik|smjh|samajh|bhai|bhaiya|yaar|yar|h|k|m|n|u|r|plz|pls|"
    r"gr8|luv|bakwas|bkwas|ghatiya|ghatia|chutiya|bc|mc|bkl|lodu|bhosdike)\b",
    flags=re.I,
)
ELONGATED_RAW_PATTERN = re.compile(r"([A-Za-z])\1{2,}")
INDIC_SCRIPT_PATTERN = re.compile(r"[\u0900-\u097F\u0A00-\u0A7F]")

HINDI_ROMAN_MARKERS = {
    "hai", "h", "hain", "ho", "tha", "thi", "the", "ka", "ki", "ke", "ko", "k",
    "me", "mein", "m", "par", "pe", "se", "ne", "aur", "ya", "to", "toh", "tou",
    "bhi", "hi", "kya", "kyu", "kyun", "kuch", "koi", "sab", "ye", "yeh", "wo",
    "woh", "hum", "tum", "aap", "main", "mai", "mera", "tera", "apna", "kar",
    "karo", "kr", "karna", "karke", "raha", "rahi", "rahe", "gaya", "gayi",
    "nhi", "nahi", "na", "mat", "bahut", "bohot", "bhot", "accha", "acha",
    "bakwas", "bekar", "yaar", "bhai", "ji", "abhi", "fir", "phir", "lekin", "par",
}

ENGLISH_MARKERS = {
    "the", "is", "are", "was", "were", "am", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "will", "would", "can", "could", "should",
    "this", "that", "these", "those", "with", "for", "from", "about", "what",
    "when", "where", "why", "how", "who", "which", "you", "your", "they", "their",
    "we", "our", "he", "she", "it", "not", "no", "very", "good", "bad", "best",
    "worst", "love", "hate", "like", "just", "only", "more", "but", "and", "or",
    "if", "so", "because", "really", "please", "thanks", "thank", "happy", "sad",
}


def categorize_failure_mode(raw_text: str, clean_text: str) -> tuple[str, list[str]]:
    """Assign a primary Hinglish failure mode and return matched cue strings.

    Priority order reflects specificity:
    1. `sarcasm` (ironic praise/emojis that invert literal polarity)
    2. `negation` (English or Roman-Hindi negation scope flips)
    3. `spelling_transliteration` (elongation, non-standard Roman spellings, Indic scripts)
    4. `code_mixed_switching` (both Roman-Hindi and English clauses/markers in one tweet)
    5. `other_ambiguity` (weak/neutral/context-dependent phrasing)
    """
    cues: list[str] = []
    combined = f"{raw_text} {clean_text}"

    sarcasm_hits: list[str] = []
    for pat in SARCASM_PATTERNS:
        sarcasm_hits.extend(m.group(0) for m in pat.finditer(combined))
    if sarcasm_hits:
        cues.extend(f"sarcasm:{h}" for h in dict.fromkeys(sarcasm_hits))

    neg_hits = [m.group(0) for m in NEGATION_PATTERN.finditer(clean_text)]
    if neg_hits:
        cues.extend(f"negation:{h}" for h in dict.fromkeys(neg_hits))

    translit_hits: list[str] = []
    if ELONGATED_RAW_PATTERN.search(raw_text):
        translit_hits.append("elongated_chars")
    if INDIC_SCRIPT_PATTERN.search(raw_text):
        translit_hits.append("non_latin_indic_script")
    translit_hits.extend(m.group(0) for m in TRANSLIT_VARIANT_PATTERN.finditer(clean_text))
    if translit_hits:
        cues.extend(f"translit:{h}" for h in dict.fromkeys(translit_hits))

    tokens = set(re.findall(r"\b[a-z]+\b", clean_text.lower()))
    hi_hits = sorted(tokens & HINDI_ROMAN_MARKERS)
    en_hits = sorted(tokens & ENGLISH_MARKERS)
    has_code_switch = (len(hi_hits) >= 1 and len(en_hits) >= 1) or (
        bool(INDIC_SCRIPT_PATTERN.search(raw_text)) and len(en_hits) >= 1
    )
    if has_code_switch:
        cues.append(f"code_switch:hi={hi_hits[:3]}|en={en_hits[:3]}")

    if sarcasm_hits:
        return "sarcasm", cues
    if neg_hits:
        return "negation", cues
    if translit_hits:
        return "spelling_transliteration", cues
    if has_code_switch:
        return "code_mixed_switching", cues
    return "other_ambiguity", ["no_explicit_lexical_cue"]


def _load_available_test_predictions(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Load all existing test prediction CSVs for baseline, xlmr, and muril."""
    eval_cfg = config["evaluation"]
    paths = {
        "baseline": PROJECT_ROOT / eval_cfg["baseline_test_predictions_path"],
        "xlmr": PROJECT_ROOT / config["transformer"]["models"]["xlmr"]["test_predictions_path"],
        "muril": PROJECT_ROOT / config["transformer"]["models"]["muril"]["test_predictions_path"],
    }
    loaded: dict[str, pd.DataFrame] = {}
    for key, path in paths.items():
        if path.exists():
            loaded[key] = pd.read_csv(path)
    return loaded


def select_diverse_errors(
    errors_df: pd.DataFrame,
    min_examples: int = 40,
) -> pd.DataFrame:
    """Select at least `min_examples` diverse misclassified rows across failure modes."""
    if len(errors_df) <= min_examples:
        return errors_df.sort_values(by="confidence", ascending=False).reset_index(drop=True)

    selected_indices: list[int] = []
    used: set[int] = set()

    # Pass 1: Take top high-confidence examples proportionally from each failure mode.
    present_modes = [m for m in FAILURE_MODES if m in set(errors_df["failure_mode"])]
    per_mode_quota = max(1, min_examples // max(1, len(present_modes)))
    for mode in present_modes:
        subset = (
            errors_df.loc[errors_df["failure_mode"] == mode]
            .sort_values(by="confidence", ascending=False)
            .head(per_mode_quota)
        )
        for idx in subset.index:
            if idx not in used:
                selected_indices.append(int(idx))
                used.add(int(idx))

    # Pass 2: Top up remaining slots by highest prediction confidence.
    if len(selected_indices) < min_examples:
        remaining = errors_df.drop(index=list(used)).sort_values(by="confidence", ascending=False)
        for idx in remaining.index:
            selected_indices.append(int(idx))
            used.add(int(idx))
            if len(selected_indices) >= min_examples:
                break

    return errors_df.loc[selected_indices].sort_values(
        by=["failure_mode", "confidence"], ascending=[True, False]
    ).reset_index(drop=True)


def run_error_analysis(
    config: dict[str, Any],
    primary_model: str | None = None,
    min_examples: int | None = None,
) -> dict[str, Any]:
    """Export and categorize >=30 misclassified test examples into `reports/error_analysis.csv`."""
    preds_by_model = _load_available_test_predictions(config)
    if not preds_by_model:
        evaluate_all_models(config, strict=False)
        preds_by_model = _load_available_test_predictions(config)

    if not preds_by_model:
        raise FileNotFoundError(
            "No test predictions found. Run `python -m src.baseline` or provide transformer test predictions."
        )

    preference = ("muril", "xlmr", "baseline")
    chosen_model = primary_model or next(m for m in preference if m in preds_by_model)
    if chosen_model not in preds_by_model:
        raise KeyError(
            f"Requested primary model `{chosen_model}` not found. Available: {list(preds_by_model)}"
        )

    primary_df = preds_by_model[chosen_model].copy()
    labels = list(config["labels"])
    prob_cols = [f"prob_{lbl}" for lbl in labels]
    primary_df["confidence"] = primary_df[prob_cols].max(axis=1)

    for model_key in ("baseline", "xlmr", "muril"):
        col_name = f"{model_key}_pred"
        if model_key in preds_by_model:
            primary_df[col_name] = preds_by_model[model_key]["pred_label"].values
        else:
            primary_df[col_name] = ""

    available_pred_cols = [f"{m}_pred" for m in preds_by_model]
    primary_df["model_disagreement"] = primary_df[available_pred_cols].nunique(axis=1) > 1

    misclassified = primary_df.loc[primary_df["label"] != primary_df["pred_label"]].copy()
    categorized = [
        categorize_failure_mode(str(raw), str(clean))
        for raw, clean in zip(
            misclassified["raw_text"].fillna(""),
            misclassified["clean_text"].fillna(""),
        )
    ]
    misclassified["failure_mode"] = [c[0] for c in categorized]
    misclassified["matched_cues"] = ["; ".join(c[1]) for c in categorized]
    misclassified["primary_model"] = chosen_model
    misclassified["true_label"] = misclassified["label"]
    misclassified["manual_notes"] = ""

    target_count = int(
        min_examples or config["evaluation"].get("error_analysis_min_examples", 40)
    )
    if target_count < 30:
        raise ValueError(f"min_examples must be >= 30, got {target_count}")

    sampled = select_diverse_errors(misclassified, min_examples=target_count)
    export_cols = [
        "uid",
        "primary_model",
        "raw_text",
        "clean_text",
        "true_label",
        "pred_label",
        "confidence",
        "model_disagreement",
        "failure_mode",
        "matched_cues",
        "baseline_pred",
        "xlmr_pred",
        "muril_pred",
        "manual_notes",
    ]

    csv_path = PROJECT_ROOT / config["evaluation"]["error_analysis_csv"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sampled[export_cols].to_csv(csv_path, index=False)

    confusion_pairs = Counter(
        f"{t}->{p}" for t, p in zip(misclassified["true_label"], misclassified["pred_label"])
    )
    summary = {
        "primary_model": chosen_model,
        "available_models": list(preds_by_model.keys()),
        "total_test_rows": int(len(primary_df)),
        "total_misclassified": int(len(misclassified)),
        "error_rate": float(len(misclassified) / len(primary_df)) if len(primary_df) else 0.0,
        "exported_examples": int(len(sampled)),
        "all_errors_by_failure_mode": dict(Counter(misclassified["failure_mode"])),
        "exported_by_failure_mode": dict(Counter(sampled["failure_mode"])),
        "all_errors_by_confusion_pair": dict(confusion_pairs),
        "output_csv": str(config["evaluation"]["error_analysis_csv"]),
    }

    summary_path = PROJECT_ROOT / config["evaluation"]["error_analysis_summary_json"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and categorize misclassified test tweets.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--primary-model",
        type=str,
        default=None,
        choices=["baseline", "xlmr", "muril"],
        help="Model whose errors are exported (defaults to best available: muril > xlmr > baseline).",
    )
    parser.add_argument(
        "--min-examples",
        type=int,
        default=None,
        help="Minimum number of misclassified examples to export (>= 30).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = run_error_analysis(
        cfg,
        primary_model=args.primary_model,
        min_examples=args.min_examples,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
