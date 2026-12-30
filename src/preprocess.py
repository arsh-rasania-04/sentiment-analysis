"""Readable text preprocessing and deduplication utilities for Hinglish tweets."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import emoji

# Matches contiguous UTF-8-as-cp1252/latin1 mojibake runs (e.g., `ðŸ˜…`, `â€¦`).
MOJIBAKE_SEGMENT_PATTERN = re.compile(
    r"[\u0080-\u00ff\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc\u2013-\u203a\u20ac\u2122]{2,}"
)

# Matches standard URLs as well as CoNLL-tokenized SentiMix URLs (e.g., `https // t . co / abc`, `https // t co / abc`).
URL_PATTERN = re.compile(
    r"(?:"
    r"https?://\S+"
    r"|www\.\S+"
    r"|t\.co/\S+"
    r"|https?\s*(?::\s*)?//\s*(?:t\s*\.?\s*co|tco)\b(?:\s*/\s*[A-Za-z0-9_.-]+)?"
    r"|https?\s*(?::\s*)?//\s*[A-Za-z0-9-]+(?:\s*\.\s*[A-Za-z0-9-]+)+(?:\s*/\s*[A-Za-z0-9_.-]*)?"
    r")",
    flags=re.IGNORECASE,
)

# Matches Twitter @mentions (including optional CoNLL space after '@', without consuming following words).
MENTION_PATTERN = re.compile(r"@\s*[A-Za-z0-9_]+")

# Matches hashtag prefix '#' (including optional CoNLL space after '#') before a word token.
HASHTAG_SYMBOL_PATTERN = re.compile(r"#\s*(?=\w)")

# Matches any run of whitespace (spaces, tabs, newlines).
WHITESPACE_PATTERN = re.compile(r"\s+")

# Matches punctuation/symbols used only when building canonical deduplication keys.
DEDUP_PUNCT_PATTERN = re.compile(r"[^\w\s<>]+", flags=re.UNICODE)


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration controlling each preprocessing step."""

    fix_mojibake: bool = True
    lowercase: bool = True
    replace_urls: bool = True
    url_token: str = "<url>"
    replace_mentions: bool = True
    mention_token: str = "<user>"
    strip_hashtag_symbol: bool = True
    max_char_repeat: int = 2
    demojize: bool = True
    normalize_whitespace: bool = True

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "PreprocessConfig":
        """Build PreprocessConfig from the `preprocessing` section of config.yaml."""
        if not cfg:
            return cls()
        return cls(
            fix_mojibake=bool(cfg.get("fix_mojibake", True)),
            lowercase=bool(cfg.get("lowercase", True)),
            replace_urls=bool(cfg.get("replace_urls", True)),
            url_token=str(cfg.get("url_token", "<url>")),
            replace_mentions=bool(cfg.get("replace_mentions", True)),
            mention_token=str(cfg.get("mention_token", "<user>")),
            strip_hashtag_symbol=bool(cfg.get("strip_hashtag_symbol", True)),
            max_char_repeat=int(cfg.get("max_char_repeat", 2)),
            demojize=bool(cfg.get("demojize", True)),
            normalize_whitespace=bool(cfg.get("normalize_whitespace", True)),
        )


def _decode_mojibake_match(match: re.Match[str]) -> str:
    segment = match.group(0)
    for encoding in ("cp1252", "latin1"):
        try:
            decoded = segment.encode(encoding).decode("utf-8")
            if decoded != segment:
                return decoded
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return segment


def fix_mojibake(text: str) -> str:
    """Repair UTF-8 text that was mistakenly decoded as cp1252/latin1.

    Design choice: ~70% of the SentiMix Hinglish test file contains UTF-8
    bytes decoded as Windows-1252/Latin-1 (e.g., `ðŸ˜…` for 😅, `â€¦` for …).
    Repairing contiguous mojibake runs restores emojis and punctuation without
    altering valid Unicode characters (such as accented Latin or Devanagari).
    """
    return MOJIBAKE_SEGMENT_PATTERN.sub(_decode_mojibake_match, text)


def replace_urls(text: str, token: str = "<url>") -> str:
    """Replace URLs (standard and CoNLL-split) with a single placeholder token.

    Design choice: Tweet URLs are high-cardinality random shortlinks (e.g., t.co)
    that cause vocabulary bloat and overfitting without carrying sentiment polarity.
    Keeping `<url>` preserves the signal that a link was shared.
    """
    return URL_PATTERN.sub(f" {token} ", text)


def replace_mentions(text: str, token: str = "<user>") -> str:
    """Replace @username handles (standard and CoNLL-split) with a placeholder token.

    Design choice: Usernames are PII/noise and rarely generalize across splits,
    whereas `<user>` preserves conversational/reply structure.
    """
    return MENTION_PATTERN.sub(f" {token} ", text)


def strip_hashtag_symbols(text: str) -> str:
    """Remove leading '#' while retaining the hashtag word itself.

    Design choice: In Hinglish tweets, hashtags often carry key sentiment words
    (e.g., `#bakwas`, `#awesome`, `#shame`), so keeping the word retains signal.
    """
    return HASHTAG_SYMBOL_PATTERN.sub("", text)


def demojize_text(text: str) -> str:
    """Convert Unicode emojis into readable word tokens prefixed with `emoji_`.

    Design choice: Emojis are strong sentiment indicators in code-mixed tweets.
    Converting them to `emoji_<name>` with surrounding spaces prevents gluing to
    adjacent words (e.g., `mast😍` -> `mast emoji_smiling_face_with_heart_eyes`)
    and keeps each emoji as a single `\\w+` token for TF-IDF word n-grams.
    """
    converted = emoji.demojize(text, delimiters=(" emoji_", " "))
    return re.sub(
        r"emoji_[A-Za-z0-9_-]+",
        lambda m: m.group(0).replace("-", "_"),
        converted,
    )


def normalize_repeated_chars(text: str, max_repeat: int = 2) -> str:
    """Cap runs of identical alphabetic characters to `max_repeat` (default 2).

    Design choice: Hinglish tweets frequently elongate words for emphasis
    (`yaaaar`, `bohotttt`, `sooooo`). Capping at 2 removes arbitrary elongation
    variants while preserving valid double letters in English (`good`, `poor`)
    and Romanized Hindi (`haan`, `yaar`, `accha`).
    Digits are untouched so numbers like `2020` or `1000` remain exact.
    """
    if max_repeat < 1:
        raise ValueError("max_repeat must be >= 1")
    pattern = re.compile(rf"([A-Za-z])\1{{{max_repeat},}}")
    return pattern.sub(lambda m: m.group(1) * max_repeat, text)


def normalize_whitespace(text: str) -> str:
    """Collapse consecutive whitespace/newlines into single spaces and strip ends."""
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def clean_text(text: str, config: PreprocessConfig | None = None) -> str:
    """Apply the full Hinglish preprocessing pipeline in a deterministic order."""
    if not isinstance(text, str):
        return ""
    cfg = config or PreprocessConfig()

    cleaned = fix_mojibake(text) if cfg.fix_mojibake else text

    # NFKC normalization standardizes full-width characters and compatibility glyphs.
    cleaned = unicodedata.normalize("NFKC", cleaned)

    if cfg.replace_urls:
        cleaned = replace_urls(cleaned, token=cfg.url_token)

    if cfg.replace_mentions:
        cleaned = replace_mentions(cleaned, token=cfg.mention_token)

    if cfg.strip_hashtag_symbol:
        cleaned = strip_hashtag_symbols(cleaned)

    if cfg.demojize:
        cleaned = demojize_text(cleaned)

    if cfg.lowercase:
        cleaned = cleaned.lower()

    if cfg.max_char_repeat >= 1:
        cleaned = normalize_repeated_chars(cleaned, max_repeat=cfg.max_char_repeat)

    if cfg.normalize_whitespace:
        cleaned = normalize_whitespace(cleaned)

    return cleaned


def normalization_key(text: str, config: PreprocessConfig | None = None) -> str:
    """Build a canonical key for exact & normalized deduplication across splits.

    In addition to `clean_text`, this strips punctuation differences so near-exact
    copies (e.g., differing only in trailing `!`, `?`, quotes, or `@handle`/`url`)
    cannot leak across train/validation/test splits.
    """
    cleaned = clean_text(text, config=config).lower()
    key = DEDUP_PUNCT_PATTERN.sub(" ", cleaned)
    return normalize_whitespace(key)
