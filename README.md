# Food product classification 2 — final edition

Subject 8: classify packaged products from multilingual labels and nutrition records using Open Food Facts. Seven broad classes, a reproducible data-cleaning pipeline, a group-aware evaluation, and an interactive predictor.

## Quick start

Use Python 3.14 on Windows x64 with the pinned versions in `requirements.txt`. The supplied model was trained under Python 3.13; the core dependencies have Python 3.14-compatible distributions. From the extracted project directory:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python verify.py
.venv\Scripts\python test.py
```

On Linux/macOS use `python3.14 -m venv .venv` and `.venv/bin/python` instead. Use only the included or otherwise trusted joblib model. The supplied model is version-specific.

To rerun training with the included raw CSV: `python main.py` (with the environment active). This rebuilds labels, validates nutrients, compares configurations, evaluates the winner and refits it on all eligible data. `python -m src.eda` regenerates raw EDA. To obtain a fresh sample, install `requirements-download.txt` and run `python main.py --download`; the download depends on the external Open Food Facts SDK and the current database, and was not rerun for this revision.

## Method

- Raw sample: 30,000 Open Food Facts records supplied by the professor, as clarified by the team. The included manifest describes the sample provenance; the optional download script is not needed for this project. 28,965 products retained; seven labels. Original category metadata only constructs the target, never enters the predictive feature allowlist.
- Priority: Beverages, Dairy, Meat & seafood, Fruits & vegetables, Snacks & sweets, Cereals & bakery, Other foods (fallback). 1,035 excluded, 1,980 matching several families. Labels are rule-derived, not independently verified.
- Deduplicate by barcode; validate 0–100 g/100 g nutrients (including sodium), 0–900 kcal/100 g energy, and convert kJ to kcal. Conflicting energy is missing. Mask both members of saturated-fat/total-fat or sugar/carbohydrate pairs when child exceeds parent by >0.1 g. Missing values remain missing until fold-local imputation. The demo applies identical range/relationship checks to canonical kcal input.
- Unicode NFKC, lowercasing and whitespace normalization; word (1–2) and character (3–5) TF-IDF, up to 30,000 features each. Nine nutrition variables, nine missing indicators, optional multi-hot country tags (not language identifiers). Imputation, scaling and vocabularies fitted within each fold.
- Five-fold stratified group splitter provides one held-out fold; three-fold stratified group CV on the remainder. Identical nonempty normalized descriptions cannot cross splits; empty descriptions have unique groups. This does not remove fuzzy/semantic duplicates. Model selection by mean macro F1. Nine configurations include majority baseline, LR, NB, KNN and text/metadata ablations. The final model is refitted on all data after evaluation.

## Outputs

- `reports/model_comparison.csv`: revised validation metrics.
- `reports/final_test_metrics.json`: selected configuration and revised holdout metrics.
- `reports/final_test_classification_report.csv`, `final_test_confusion_matrix.csv`: per-class and confusion results.
- `reports/nutrition_validation_audit.csv`, `cleaned_nutrition_statistics.csv`: cleaning audits.
- `reports/original/`: original project scores and diagnostics for historical comparison only. Different splits, cleaning and CV procedures mean results are not directly comparable.
- `models/food_classifier.joblib`: refitted pipeline for prediction.
- `verify.py`: checks invalid measurements, Unicode normalization, disjoint groups and feature allowlist.

## Limitations

Rule-derived labels and heterogeneous Other foods; residual near-duplicates and regional shift; no reliable language annotations; missing country information at inference; uncalibrated estimated probabilities; conservative nutrition checks. The optional fresh-data download is not validated in this offline revision.

## Revised measured results

Selected: LR - Word + Character + Nutrition + Country. Held-out accuracy **76.35%**, macro F1 **76.66%**, weighted F1 **76.30%** on 5,794 test records. Blank-country holdout diagnostic: accuracy 76.61%, macro F1 76.98%. The final interactive predictor does not ask for country: it supplies an empty country field internally, preserving compatibility with the existing trained pipeline. No retraining or new benchmark was performed for this interface change. Run `python demo_examples.py` for three illustrative multilingual smoke predictions. The separate diagnostic is not evidence of language-level performance.
