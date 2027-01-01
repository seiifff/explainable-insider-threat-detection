# Explainable Insider Threat Detection

A research prototype that turns enterprise activity logs into daily user behavior profiles, ranks anomalous activity, and provides local explanations to support analyst review.

> **Research prototype:** This project is for research and demonstration. It does not establish that a person is malicious, and it is not suitable for automated employment or disciplinary decisions.

## Contents

- [Overview and objectives](#project-overview)
- [Methodology and architecture](#research-methodology-and-system-architecture)
- [Dataset and preprocessing](#dataset-description)
- [Models and explainability](#machine-learning-methodology)
- [Evaluation and results](#model-evaluation-and-results)
- [Dashboard](#dashboard-screenshots)
- [Installation and usage](#installation-and-execution)
- [Limitations and future work](#limitations-and-future-improvements)
- [Acknowledgements and license](#acknowledgements-and-license)

## Project overview

The pipeline combines a supervised Random Forest with an unsupervised Isolation Forest. SHAP and LIME are used to inspect the supervised model's predictions. The Streamlit dashboard presents alerts, explanations, and model evaluation views.

## Problem statement

Insider threat detection is difficult because malicious events are rare, user activity varies by role, and an alert needs context before an analyst can investigate it. This project aggregates log events into user-day features and evaluates whether those features can distinguish labeled CERT insider activity while keeping the model's behavior inspectable.

## Research objectives

1. Review insider-threat detection and explainable-AI approaches.
2. Extract behavioral features from enterprise activity logs.
3. Compare supervised and unsupervised anomaly-detection methods.
4. Explain model outputs with SHAP and LIME.
5. Evaluate detection performance, false-positive behavior, and explanation agreement on CERT r4.2.

## Research methodology and system architecture

```text
CERT r4.2 logs + scenario labels
             |
             v
  ingestion and validation (src/ingest.py)
             |
             v
  labels + user-day features (src/labels.py, src/features.py)
             |
             v
 Random Forest + Isolation Forest (src/models.py)
             |
             +--> metrics and plots (src/evaluate.py)
             +--> SHAP/LIME explanations (src/explain.py)
             +--> risk scores and reports (src/scoring.py)
             |
             v
     Streamlit analyst dashboard
```

## Dataset description

Experiments use the CERT Insider Threat Test Dataset r4.2, published by Carnegie Mellon University's Software Engineering Institute: [dataset record](https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247). The raw archive is not included. Obtain the data under its source terms and place the extracted files in `data/raw/` as described in [USER_GUIDE.md](USER_GUIDE.md).

The recorded evaluation run is stamped `CERT_R4.2`. Its ingestion summary reports 300 working-set users (70 labeled malicious and 230 sampled normal users), 93,303 user-day feature rows, and a 1.3869% positive user-day rate. The HTTP stream was skipped in that run (`rows_http: 0`), so conclusions do not cover HTTP behavior. The shipped summary files document this run; they are not a claim that every possible CERT preprocessing configuration was evaluated.

## Data preprocessing and feature engineering

The ingestion pipeline reads log streams, maps events to users, applies scenario labels, and aggregates activity by user and day. The recorded feature table has 21 columns. Feature families include logon, device, file, email, timing, and role-relative activity measures. Role-relative z-scores compare a user's activity with peers. `src/check_data.py` provides a preflight check before a full run.

## Machine-learning methodology

- **Random Forest:** `src/models.py` trains a `RandomForestClassifier` with 300 trees, `min_samples_leaf=2`, balanced class weights, and a fixed random seed. It returns the probability assigned to the malicious class.
- **Isolation Forest:** `src/models.py` trains an `IsolationForest` with 200 trees. The pipeline sets contamination from the training split's observed positive rate, then reverses and scales its decision function so larger values mean more anomalous.
- **Splitting:** the implementation uses `GroupShuffleSplit` and `GroupKFold` grouped by user, so one user's days are not shared across train and test folds.
- **Thresholding and metrics:** `src/evaluate.py` reports precision, recall, F1, ROC AUC, average precision (PR AUC), false-positive rate, and confusion counts. A validation-selected threshold is reported separately from the fixed 0.50 operating point.
- **Evaluation:** held-out metrics and cross-validation summaries are included in `results/`.

The held-out Random Forest result at the default 0.50 threshold was precision 0.2573, recall 0.2642, F1 0.2607, ROC AUC 0.8944, PR AUC 0.1900, and false-positive rate 0.0081. Validation threshold tuning selected 0.4407 and yielded precision 0.2579, recall 0.3010, F1 0.2778, ROC AUC 0.8944, PR AUC 0.1900, and false-positive rate 0.0092. This tuned result did not meet the project's F1 target of 0.85 or ROC AUC target of 0.90; it did meet its false-positive-rate target of at most 0.05. See [`results/heldout_results.csv`](results/heldout_results.csv) and [`results/success_criteria.csv`](results/success_criteria.csv) for the source values.

## Explainable AI: SHAP and LIME

SHAP provides feature attributions for individual predictions and a global importance summary. LIME fits local surrogate explanations. The project also records top-feature agreement and stability checks in its full run outputs; only compact aggregate result files are included here. Explanations describe what the model used, not causal evidence or proof of intent.

![Global SHAP feature importance](figures/shap_global_importance.png)

![Held-out evaluation curves](figures/roc_curves.png)

## Model evaluation and results

Cross-validation and held-out evaluation are reported separately in `results/`. In the recorded held-out run, Isolation Forest had precision, recall, and F1 of 0.0134, ROC AUC 0.7595, PR AUC 0.0235, and false-positive rate 0.0104. These figures show the class-imbalance challenge and should be read with the run configuration and omitted HTTP stream in mind.

![Dashboard model performance view](screenshots/S3_dashboard_performance.png)

The overview and investigation captures from the source displayed CERT user identifiers and labeled user-day records. They are omitted from this publication copy pending anonymization. The threshold trade-off panel is a descriptive plot based on held-out labels; use the separately reported validation-selected threshold for the stated operating point.

## Dashboard screenshots

The included performance view is above. Overview and investigation screenshots can be added after removing the displayed CERT user identifiers and labeled user-day records.

## Installation and execution

Requires Python 3.11 or newer. The full CERT workflow is memory and disk intensive; see the guide for resource notes and input layout.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --synthetic       # installation smoke run; not research evidence
python -m src.check_data        # validate locally supplied CERT files
python run.py                   # run with data/raw populated
streamlit run dashboard.py      # dashboard for run.py artifacts
```

The Makefile exposes setup, synthetic-data, dashboard, and preflight commands. Its phase targets still call legacy scripts that need compatibility repair. See [USER_GUIDE.md](USER_GUIDE.md) for dataset layout and configuration.

### Configuration and phase commands

Pipeline settings are centralized in `src/config.py`, including the user sample, HTTP handling (`HTTP_MODE`), feature families, model parameters, split settings, and SHAP/LIME sample sizes. Review that file before a full run.

Run the available test suite with `pytest -v`.

The standalone `run_phase1.py`, `run_phase2.py`, and `run_phase3.py` files are retained from the project, but their current calls do not match APIs exposed by the current `src` modules (for example, they reference missing configuration attributes and explanation classes). They need a compatibility repair before they can be relied on. The tested single-entry pipeline is `run.py`; the phase scripts are not presented as working commands.

## Technologies

Python, pandas, NumPy, scikit-learn, SHAP, LIME, Streamlit, Matplotlib, joblib, Parquet (PyArrow), and pytest. Exact versions are pinned in [`requirements.txt`](requirements.txt).

## Limitations and future improvements

- The recorded evaluation skipped HTTP logs and used a sampled normal-user working set.
- The held-out F1 and ROC AUC did not meet the project's stated targets; stronger validation is needed before practical use.
- Results depend on scenario labels and the chosen split, sampling, feature engineering, and threshold.
- Behavioral explanations can be unstable or misleading and require analyst context.
- Future work should validate across time and scenarios, evaluate calibration and subgroup error rates, include HTTP under a documented resource budget, and assess explanation stability with domain reviewers.

## Academic disclaimer and acknowledgements

This repository documents an academic research prototype. Model scores and explanation plots are decision-support signals for investigation, not proof of misconduct or a substitute for human review. The dataset is the CERT Insider Threat Test Dataset published by Carnegie Mellon University's Software Engineering Institute. Follow the dataset's access and usage terms when obtaining it.

## Repository contents

- `src/`, `tests/`: implementation and automated checks.
- `notebooks/`: currently no standalone notebooks; the tested end-to-end workflow is `run.py`.
- `figures/`, `screenshots/`: compact model visualizations and dashboard captures.
- `results/`: selected aggregate evaluation summaries.
- `USER_GUIDE.md`: detailed setup and operating instructions.

## Acknowledgements and license

No project license is included because the source does not establish licensing rights for all project components. The CERT data has its own terms and is not redistributed here. Choose and add a project license only after confirming that it is compatible with the dataset and third-party components.

