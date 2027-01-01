"""Central configuration for the insider threat detection pipeline.

Every tunable lives here so that experimental settings are declared in one
auditable place rather than scattered through the codebase. This directly
supports the reproducibility requirement (NFR1/NFR4).
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"          # unpacked CERT r4.2 CSVs live here
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"
FIGS = OUT / "figures"
TABLES = OUT / "tables"

for _p in (RAW, PROC, MODELS, OUT, FIGS, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- reproducibility
SEED = 42

# ---------------------------------------------------------------- subsetting policy
# Rationale (report S3.x / S8.x): CERT r4.2 holds 32.77M events across 1,000
# users. Full ingestion is not feasible within the project's compute and time
# budget. We retain ALL malicious users and a stratified random sample of
# normal users, which preserves the extreme class imbalance that makes this
# problem hard while cutting volume by roughly 70%.
SUBSET_USERS = True
N_NORMAL_USERS = 230        # sampled; all malicious users are always retained

# The HTTP stream is the overwhelming bulk of r4.2 by row count and contributes
# least to the exfiltration scenarios under study. Sampling it keeps a signal
# proxy (browsing volume) at a fraction of the parsing cost.
HTTP_MODE = "skip"        # one of: "full" | "sample" | "skip"
HTTP_SAMPLE_FRAC = 0.10
CHUNK_SIZE = 500_000        # rows per chunk when streaming large logs

# ---------------------------------------------------------------- feature families
# Named explicitly so the ablation study (report S7.6) can address them by group.
FREQUENCY_FEATURES = [
    "n_logon", "n_logoff", "n_distinct_pc", "n_file_access",
    "n_file_to_removable", "n_email_sent", "n_email_ext_recipients",
    "n_email_attachments", "n_device_connect", "n_http",
]
TEMPORAL_FEATURES = [
    "frac_after_hours", "is_weekend", "n_afterhours_logon",
    "first_activity_hour", "last_activity_hour", "activity_span_hours",
]
RELATIONAL_FEATURES = [
    "z_logon_vs_role", "z_file_vs_role", "z_email_vs_role",
    "z_device_vs_role", "z_afterhours_vs_role",
]
ALL_FEATURES = FREQUENCY_FEATURES + TEMPORAL_FEATURES + RELATIONAL_FEATURES

# Working hours boundary used for the temporal family.
WORK_START_HOUR = 7
WORK_END_HOUR = 18

# ---------------------------------------------------------------- models
RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 2,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": SEED,
}
IF_PARAMS = {
    "n_estimators": 200,
    "contamination": "auto",
    "random_state": SEED,
    "n_jobs": -1,
}

# ---------------------------------------------------------------- evaluation
# Split is by USER, never by user-day. Splitting by user-day would place the
# same malicious actor in both train and test folds and inflate every metric.
N_SPLITS = 5
TEST_SIZE = 0.30

SUCCESS_CRITERIA = {
    "f1": 0.85,
    "roc_auc": 0.90,
    "fpr": 0.05,          # upper bound
    "jaccard": 0.70,
}

# ---------------------------------------------------------------- explainability
# TreeSHAP is exact but memory-hungry: cost scales with rows x trees x depth.
# Computing it over a full 28k-row test set exhausts memory. A few thousand
# stratified rows give a stable global ranking at a fraction of the cost.
SHAP_MAX_SAMPLES = 4000
VAL_SIZE = 0.25          # carved out of train for threshold selection

LIME_NUM_SAMPLES = 5000
LIME_NUM_FEATURES = 10
STABILITY_RUNS = 10       # repeated LIME runs for the Jaccard stability metric
TOP_K = 5                 # top-k features compared for stability / agreement
