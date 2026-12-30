"""Try the trained models on your own Hinglish text.

Run from the project folder:
    python try_model.py            # type messages, press Enter, Ctrl+C to quit
    python try_model.py "movie bahut mast thi"
"""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.preprocess import clean_text

MODELS = {"MuRIL": "models/muril/best_checkpoint", "XLM-R": "models/xlmr/best_checkpoint"}
loaded = {}
for name, path in MODELS.items():
    if Path(path).exists():
        loaded[name] = (
            AutoTokenizer.from_pretrained(path),
            AutoModelForSequenceClassification.from_pretrained(path).eval(),
        )


def predict(text: str) -> None:
    cleaned = clean_text(text)
    print(f"\n{text}")
    for name, (tok, model) in loaded.items():
        enc = tok(cleaned, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits[0], dim=-1)
        best = int(probs.argmax())
        scores = ", ".join(f"{model.config.id2label[i]} {p:.0%}" for i, p in enumerate(probs))
        print(f"  {name:6} -> {model.config.id2label[best].upper():9} ({scores})")


if len(sys.argv) > 1:
    for t in sys.argv[1:]:
        predict(t)
else:
    print("Type a Hinglish message and press Enter (Ctrl+C to quit).")
    while True:
        try:
            line = input("\n> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if line:
            predict(line)
