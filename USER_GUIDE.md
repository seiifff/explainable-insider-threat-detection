# User Guide

**Explainable Machine Learning for Insider Threat Detection**

---

## 1. What this system does

It reads enterprise user-activity logs, aggregates them into per-user, per-day
behavioural profiles, scores each day for insider-threat risk using two
complementary detectors, and explains every score in terms of the specific
behaviours that drove it.

Two detectors run side by side:

- **Random Forest** — supervised. Learns from labelled examples of known
  insider activity.
- **Isolation Forest** — unsupervised. Flags behaviour that is anomalous
  regardless of whether that pattern has been seen before.

Two explanation methods run over the supervised model:

- **SHAP** — theoretically grounded, gives consistent attributions.
- **LIME** — faster, model-agnostic, fits a local surrogate.

Where the two agree, the explanation is more likely to reflect genuine model
behaviour rather than an artefact of either method.

---

## 2. Requirements

- Python 3.11 or later
- 16 GB RAM minimum (32 GB comfortable for the full CERT dataset)
- Roughly 40 GB free disk if using the complete CERT r4.2 archive

No GPU is required.

---

## 3. Installation

```bash
cd insider-threat-detection
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 4. Quick start without real data

The system ships with a synthetic data generator so you can verify the
installation immediately:

```bash
python run.py --synthetic
```

This generates CERT-schema logs, runs the complete pipeline, and writes all
tables and figures. It takes roughly one minute.

> **Important.** Synthetic results are meaningless as findings. The generator
> makes malicious behaviour far more separable than reality, so metrics will
> be near-perfect. Every output produced this way is stamped `SYNTHETIC` and
> carries a warning. Never report these numbers.

---

## 5. Running on CERT r4.2

### 5.1 Obtain the data

CERT r4.2 is published by Carnegie Mellon University's Software Engineering
Institute. Download the r4.2 release and unpack it.

### 5.2 Place the files

Arrange `data/raw/` so it contains:

```
data/raw/
├── logon.csv
├── device.csv
├── file.csv
├── email.csv
├── http.csv
├── LDAP.csv          (or LDAP/ containing monthly snapshots)
└── insiders.csv      (or answers/ containing scenario files)
```

The ingestion layer searches recursively and matches filenames
case-insensitively, so a nested extraction will usually still be found.

If a `PROVENANCE.txt` file is present from a previous synthetic run, delete it
— otherwise outputs will be incorrectly stamped as synthetic.

### 5.3 Validate before running

Ingesting the full dataset takes a long time, and the most common failures are
silent — an empty feature table rather than an error. Check first:

```bash
python -m src.check_data
```

This inspects `data/raw` in seconds and reports what it found, what is
missing, whether any stream lacks a header row, whether user ID formats differ
between streams, and — most importantly — whether the malicious users in the
answer key actually match the users in LDAP. If they do not, labelling will
produce zero positives and every downstream metric will be meaningless.

### 5.4 Run

```bash
python run.py
```

---

## 6. Configuration

All settings live in `src/config.py`.

| Setting | Default | Effect |
|---|---|---|
| `SUBSET_USERS` | `True` | Retain all malicious users plus a sample of normal users |
| `N_NORMAL_USERS` | `230` | Size of the normal-user sample |
| `HTTP_MODE` | `"sample"` | `full`, `sample` or `skip` for the HTTP stream |
| `HTTP_SAMPLE_FRAC` | `0.10` | Fraction retained when sampling HTTP |
| `CHUNK_SIZE` | `500000` | Rows per chunk when streaming large files |
| `SEED` | `42` | Global random seed |
| `LIME_NUM_SAMPLES` | `5000` | Perturbations per LIME explanation |
| `STABILITY_RUNS` | `10` | Repeated LIME runs for the stability metric |

**If the machine runs out of memory**, reduce `N_NORMAL_USERS`, set
`HTTP_MODE = "skip"`, or lower `CHUNK_SIZE`.

**If the run takes too long**, use `python run.py --quick`, which skips the
LIME stability analysis and multi-instance agreement measurement. These are
the slowest steps because LIME must be refitted many times.

---

## 7. Command reference

```bash
python run.py                    # full pipeline on data in data/raw
python run.py --synthetic        # generate synthetic data first
python run.py --quick            # skip stability and agreement analysis
python run.py --n-reports 25     # export 25 structured alert reports
python -m src.check_data         # validate data/raw before a long run
```

---

## 8. Outputs

```
outputs/
├── tables/
│   ├── cv_results.csv                 per-fold cross-validation metrics
│   ├── cv_summary.csv                 mean and standard deviation per model
│   ├── heldout_results.csv            held-out test performance
│   ├── imbalance_comparison.csv       class weighting vs threshold tuning
│   ├── ablation.csv                   feature family contributions
│   ├── shap_global_importance.csv     ranked global feature importance
│   ├── shap_lime_agreement.csv        top-k overlap across instances
│   ├── lime_stability.json            Jaccard similarity across seeds
│   ├── detector_overlap.json          where RF and IF agree and differ
│   ├── severity_distribution.csv      alert volume and precision per band
│   ├── success_criteria.csv           results against project targets
│   ├── alert_reports.json             structured analyst reports
│   └── alert_reports_index.csv        flat index of the above
├── figures/
│   ├── roc_curves.png
│   ├── pr_curves.png
│   ├── confusion_matrix.png
│   ├── threshold_tradeoff.png
│   ├── shap_summary.png
│   └── shap_waterfall_1..3.png
└── run_manifest.json                  seed, arguments, provenance, timing
```

---

## 9. Dashboard

```bash
streamlit run dashboard.py
```

Opens at `http://localhost:8501`. Requires `run.py` to have completed at least
once, since it loads the serialised models rather than retraining.

Three views:

- **Overview** — alert queue by severity, precision within each band, global
  feature importance
- **Investigate** — drill into a single user-day: risk score, severity,
  SHAP contributions, LIME corroboration, and the structured alert report
- **Model performance** — all evaluation figures and results against the
  success criteria

---

## 10. Running the tests

```bash
pytest -v
```

37 tests covering ingestion, feature engineering, split integrity, model
behaviour, explanation correctness, severity banding and evaluation metrics.

Of these, the most important are in `TestSplitting`, which verify that no user
appears in both the training and test partitions. A user-day level split would
place the same malicious actor's behaviour on both sides and inflate every
reported metric.

---

## 11. Reproducibility

Random seeds are fixed at module level, dependency versions are pinned in
`requirements.txt`, user sampling is seeded, and event streams are sorted
before aggregation. Two runs on identical input produce identical output.

To verify:

```bash
python run.py --synthetic --quick
cp outputs/tables/heldout_results.csv /tmp/run1.csv
python run.py --synthetic --quick
diff /tmp/run1.csv outputs/tables/heldout_results.csv    # expect no output
```

---

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `No LDAP.csv or LDAP/ directory` | Data not in `data/raw`. Check §5.2 |
| `No ground truth found` | Missing `insiders.csv` and `answers/` |
| `No positive labels found` | Ground truth loaded but no user-days matched. Run `python -m src.check_data` — usually a user ID mismatch or a threat window outside the log date range |
| Feature table builds but all features are zero | Activity streams filtered out by user mismatch. Run `python -m src.check_data` |
| Outputs stamped SYNTHETIC unexpectedly | Delete `data/raw/PROVENANCE.txt` |
| MemoryError during ingestion | Lower `N_NORMAL_USERS`; set `HTTP_MODE = "skip"` |
| Run takes hours | Use `--quick`; LIME stability is the bottleneck |
| Dashboard shows "No trained models found" | Run `python run.py` first |
| Perfect scores (F1 = 1.0) | Running on synthetic data. Expected |

### Known phase-script compatibility issue

`run_phase1.py`, `run_phase2.py`, and `run_phase3.py` are retained source files, but the current implementations reference APIs and configuration attributes that are absent from the current `src` modules. They have not been validated and should not be used as the supported workflow yet. Use `run.py` for the end-to-end pipeline. This is a known maintenance issue, not a missing-data error.

---

## 13. Project structure

```
insider-threat-detection/
├── run.py                  pipeline orchestration
├── requirements.txt        pinned dependencies
├── USER_GUIDE.md           this document
├── README.md
├── src/
│   ├── config.py           all settings
│   ├── synth.py            synthetic data generator (development only)
│   ├── ingest.py           chunked log ingestion, user subsetting
│   ├── features.py         per-user-per-day feature engineering
│   ├── models.py           Random Forest, Isolation Forest, grouped splits
│   ├── explain.py          SHAP, LIME, stability, agreement
│   ├── scoring.py          severity banding, structured alert reports
│   ├── check_data.py       preflight validation of data/raw
│   ├── evaluate.py         metrics, curves, ablation, imbalance comparison
│   └── dashboard.py        Streamlit interface
├── tests/
│   └── test_pipeline.py    37 tests
├── data/raw/               place CERT files here
├── data/processed/         generated feature tables
├── models/                 serialised classifiers
└── outputs/                tables and figures
```

---

## 14. Release schema differences

Verified against the real CERT archives. These are handled automatically, but
they explain why the ingestion layer is more defensive than it first appears.

| Observation | Handling |
|---|---|
| Activity streams may prefix users with a domain (`DTAA/KEE0997`) while LDAP and the answer key use the bare ID (`KEE0997`) | User IDs normalised on ingest. Without this, every activity row is filtered out and the feature table comes back empty |
| `http.csv` ships without a header row in several releases | Detected via the brace-delimited CERT event ID; column names supplied |
| r4.2 `file.csv` has no `to_removable_media` column (present only in r5.x and r6.x) | Reconstructed by intersecting file events with device connect/disconnect windows for the same user and PC |
| LDAP is published as monthly snapshots under `LDAP/`, with capitalised column names, and column sets that vary between releases | Snapshots concatenated, most recent record kept per user, column names normalised with fallbacks |
| `http.csv` is roughly 14.5 GB uncompressed in r4.2 | Sampled by default (`HTTP_MODE`), which is what makes the pipeline tractable on a laptop |

## 15. Known limitations

- CERT r4.2 is **synthetic data** simulating a single fictional organisation.
  Performance here bounds what is achievable against scripted insider
  behaviour and says considerably less about novel tradecraft.
- The default configuration **subsamples users and the HTTP stream** for
  tractability. This is a declared methodological constraint, not a bug, but
  it affects generalisability and should be reported alongside any result.
- Severity band thresholds are **operational defaults**. In deployment they
  would be calibrated to a security operations centre's actual alert-handling
  capacity.
- LIME explanations are **not fully stable** between runs. The stability
  metric measures this rather than hiding it.
