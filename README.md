# Hinglish sentiment classification

This project compares three classifiers on code-mixed Hindi–English tweets from [SemEval-2020 SentiMix](https://huggingface.co/datasets/RTT1/SentiMix). It uses a custom stratified split, so these scores are not official shared-task results.

## Data and evaluation

The pipeline pools 20,000 records, excludes 394 records from conflicting label groups and removes 365 duplicate records. The resulting 19,241 tweets are split into 13,468 training, 2,886 validation and 2,887 test examples. The preparation script checks normalized text overlap across splits.

| Model | Test macro-F1 | Accuracy | Neutral F1 |
|---|---:|---:|---:|
| Word + character TF-IDF and logistic regression | 0.6344 | 63.04% | 0.5678 |
| XLM-RoBERTa | 0.6553 | 65.22% | 0.5834 |
| MuRIL | 0.6571 | 65.22% | 0.5844 |

The two transformers each classified 1,883 tweets correctly. XLM-R had higher negative recall (71.8% vs 67.2%), while MuRIL had higher neutral recall (59.6% vs 56.5%). Neutral was either the true or predicted label in 919 of MuRIL’s 1,004 mistakes. Automatic error tags are heuristic and do not establish why a prediction failed.

A paired bootstrap of the saved predictions (5,000 draws, seed 42) gives a 95% percentile interval of +0.0061 to +0.0397 for MuRIL’s macro-F1 difference against TF-IDF. Against XLM-R the interval spans zero (−0.0135 to +0.0168). These intervals capture test-row sampling variation only, not training variation or correlation among tweets.

## Reproduce the checks

In a fresh Python 3.12 environment, run from the repository root.

```sh
python -m pip install -e '.[dev]'
python -m src.prepare_data
python -m pytest -q
python check_baseline.py
python audit_predictions.py
```

The baseline checker refits the saved winning configuration. Small differences are possible across library versions. The prediction audit checks identifiers, labels, cleaned text and probability argmaxes, then computes scores and paired intervals. Use the notebook in notebooks/ for transformer training. The test predictions are sufficient for scoring. Reproducing transformer training requires separate GPU runs and saving validation reports. Keep checkpoint weights outside version control.
