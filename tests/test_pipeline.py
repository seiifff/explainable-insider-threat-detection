"""Test suite for the insider threat detection pipeline.

Run with:  pytest -v

These tests supply the evidence for Chapter 6 (Testing) of the project
report. They are grouped by the requirement each one verifies, so the
traceability matrix in Section 6.5 can be generated directly from the test
names.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import evaluate as ev
from src import explain as ex
from src import features as F
from src import ingest
from src import models as M
from src import scoring as sc
from src import synth


@pytest.fixture(scope="module")
def dataset(tmp_path_factory, monkeypatch_module):
    """Small synthetic corpus in a temp directory.

    Generated into tmp_path, never into data/raw. Writing test fixtures into
    the real data directory previously destroyed a full CERT r4.2 extraction.
    """
    tmp = tmp_path_factory.mktemp("certdata")
    monkeypatch_module.setattr(C, "RAW", tmp)
    synth.generate(n_users=50, n_malicious=6, n_days=90, out_dir=tmp)
    data = ingest.load_all()
    df, stats = F.build(data)
    return {"data": data, "df": df, "stats": stats}


@pytest.fixture(scope="module")
def monkeypatch_module():
    """Module-scoped monkeypatch (the built-in fixture is function-scoped)."""
    from _pytest.monkeypatch import MonkeyPatch
    mp = MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def fitted(dataset):
    train_df, test_df = M.split_by_user(dataset["df"])
    f = M.train_both(train_df)
    Xte, yte, _ = M.X_y(test_df, f["features"])
    return {"train_df": train_df, "test_df": test_df, "model": f,
            "Xte": Xte, "yte": yte, "scores": M.score_rf(f["rf"], Xte)}


# ---------------------------------------------------------- FR1, FR2: ingest
class TestIngestion:
    def test_all_streams_present(self, dataset):
        for s in ("logon", "device", "file", "email"):
            assert s in dataset["data"]["streams"]

    def test_timestamps_parsed(self, dataset):
        logon = dataset["data"]["streams"]["logon"]
        assert pd.api.types.is_datetime64_any_dtype(logon["date"])

    def test_streams_sorted_chronologically(self, dataset):
        """Sorting before aggregation is what makes the pipeline deterministic."""
        logon = dataset["data"]["streams"]["logon"]
        assert logon["date"].is_monotonic_increasing

    def test_malicious_users_always_retained(self, dataset):
        insiders = set(dataset["data"]["insiders"]["user"])
        ldap = set(dataset["data"]["ldap"]["user_id"])
        assert insiders.issubset(ldap), "subsetting must never drop a malicious user"


# ------------------------------------------------------- FR2: feature building
class TestFeatures:
    def test_all_declared_features_exist(self, dataset):
        for col in C.ALL_FEATURES:
            assert col in dataset["df"].columns, f"missing feature: {col}"

    def test_one_row_per_user_day(self, dataset):
        df = dataset["df"]
        assert not df.duplicated(subset=["user", "day"]).any()

    def test_no_missing_values(self, dataset):
        assert not dataset["df"][C.ALL_FEATURES].isna().any().any()

    def test_labels_are_binary(self, dataset):
        assert set(dataset["df"]["is_malicious"].unique()).issubset({0, 1})

    def test_positive_class_present_but_rare(self, dataset):
        rate = dataset["df"]["is_malicious"].mean()
        assert 0 < rate < 0.5, "labelling produced no positives or an implausible rate"

    def test_relational_features_are_centred(self, dataset):
        """Peer z-scores should average near zero within each role."""
        df = dataset["df"]
        means = df.groupby("role")["z_logon_vs_role"].mean().abs()
        assert (means < 0.5).all()


# ---------------------------------------------- Experimental design: no leakage
class TestSplitting:
    def test_no_user_appears_in_both_partitions(self, dataset):
        """The single most important methodological control in the project."""
        train_df, test_df = M.split_by_user(dataset["df"])
        assert not (set(train_df["user"]) & set(test_df["user"]))

    def test_cv_folds_disjoint_by_user(self, dataset):
        df = dataset["df"]
        for tr, te in M.cv_folds(df):
            assert not (set(df.iloc[tr]["user"]) & set(df.iloc[te]["user"]))

    def test_split_is_deterministic(self, dataset):
        a, _ = M.split_by_user(dataset["df"])
        b, _ = M.split_by_user(dataset["df"])
        assert list(a["user"]) == list(b["user"])


# ------------------------------------------------------------ FR3, FR4: models
class TestModels:
    def test_rf_scores_in_unit_interval(self, fitted):
        s = fitted["scores"]
        assert s.min() >= 0.0 and s.max() <= 1.0

    def test_if_scores_in_unit_interval(self, fitted):
        s = M.score_if(fitted["model"]["if"], fitted["Xte"])
        assert s.min() >= 0.0 and s.max() <= 1.0

    def test_rf_beats_chance(self, fitted):
        from sklearn.metrics import roc_auc_score
        assert roc_auc_score(fitted["yte"], fitted["scores"]) > 0.5

    def test_training_is_reproducible(self, dataset):
        """NFR1: identical inputs must yield identical outputs."""
        train_df, test_df = M.split_by_user(dataset["df"])
        Xte, _, _ = M.X_y(test_df)
        a = M.score_rf(M.train_both(train_df)["rf"], Xte)
        b = M.score_rf(M.train_both(train_df)["rf"], Xte)
        np.testing.assert_array_almost_equal(a, b, decimal=10)


# ------------------------------------------------------- FR5, FR6: explanations
class TestExplanations:
    def test_shap_shape_matches_input(self, fitted):
        sv = ex.shap_values_positive(ex.build_shap(fitted["model"]["rf"]), fitted["Xte"])
        assert sv.shape == fitted["Xte"].shape

    def test_global_importance_is_ranked(self, fitted):
        sv = ex.shap_values_positive(ex.build_shap(fitted["model"]["rf"]), fitted["Xte"])
        gi = ex.global_importance(sv, fitted["model"]["features"])
        assert gi["mean_abs_shap"].is_monotonic_decreasing
        assert (gi["mean_abs_shap"] >= 0).all()

    def test_local_shap_covers_every_feature(self, fitted):
        sv = ex.shap_values_positive(ex.build_shap(fitted["model"]["rf"]), fitted["Xte"])
        loc = ex.local_shap(sv, fitted["model"]["features"], 0)
        assert len(loc) == len(fitted["model"]["features"])

    def test_lime_returns_requested_feature_count(self, fitted):
        Xtr, _, feats = M.X_y(fitted["train_df"], fitted["model"]["features"])
        expl = ex.build_lime(Xtr, feats)
        out = ex.local_lime(expl, fitted["model"]["rf"], fitted["Xte"][0], feats,
                            num_features=5)
        assert len(out) == 5

    def test_agreement_metric_bounded(self, fitted):
        sv = ex.shap_values_positive(ex.build_shap(fitted["model"]["rf"]), fitted["Xte"])
        Xtr, _, feats = M.X_y(fitted["train_df"], fitted["model"]["features"])
        loc = ex.local_shap(sv, feats, 0)
        expl = ex.build_lime(Xtr, feats)
        ll = ex.local_lime(expl, fitted["model"]["rf"], fitted["Xte"][0], feats)
        ag = ex.shap_lime_agreement(loc, ll)
        assert 0.0 <= ag["overlap_fraction"] <= 1.0


# ---------------------------------------------------- FR8, FR9: scoring/reports
class TestScoring:
    def test_severity_bands_are_ordered(self):
        assert sc.severity(0.95)[0] == "Critical"
        assert sc.severity(0.70)[0] == "High"
        assert sc.severity(0.50)[0] == "Medium"
        assert sc.severity(0.25)[0] == "Low"
        assert sc.severity(0.05)[0] == "Informational"

    def test_severity_is_monotonic(self):
        order = ["Informational", "Low", "Medium", "High", "Critical"]
        ranks = [order.index(sc.severity(v)[0]) for v in np.linspace(0, 1, 40)]
        assert all(b >= a for a, b in zip(ranks, ranks[1:]))

    def test_report_contains_required_fields(self, fitted):
        sv = ex.shap_values_positive(ex.build_shap(fitted["model"]["rf"]), fitted["Xte"])
        loc = ex.local_shap(sv, fitted["model"]["features"], 0)
        r = sc.build_alert_report("AAA1000", pd.Timestamp("2010-05-01"), 0.9,
                                  {}, loc, provenance="SYNTHETIC")
        for k in ("user", "date", "risk_score", "severity",
                  "recommended_action", "primary_drivers"):
            assert k in r

    def test_synthetic_reports_carry_warning(self, fitted):
        sv = ex.shap_values_positive(ex.build_shap(fitted["model"]["rf"]), fitted["Xte"])
        loc = ex.local_shap(sv, fitted["model"]["features"], 0)
        r = sc.build_alert_report("AAA1000", pd.Timestamp("2010-05-01"), 0.9,
                                  {}, loc, provenance="SYNTHETIC")
        assert "WARNING" in sc.report_to_text(r)


# ------------------------------------------------------------------- metrics
class TestEvaluation:
    def test_metrics_bounded(self, fitted):
        m = ev.metrics_at(fitted["yte"], fitted["scores"], 0.5)
        for k in ("precision", "recall", "f1", "fpr"):
            assert 0.0 <= m[k] <= 1.0

    def test_confusion_counts_sum_to_total(self, fitted):
        m = ev.metrics_at(fitted["yte"], fitted["scores"], 0.5)
        assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == len(fitted["yte"])

    def test_tuned_threshold_never_reduces_f1(self, fitted):
        base = ev.metrics_at(fitted["yte"], fitted["scores"], 0.5)["f1"]
        thr = ev.best_f1_threshold(fitted["yte"], fitted["scores"])
        assert ev.metrics_at(fitted["yte"], fitted["scores"], thr)["f1"] >= base - 1e-9

    def test_ablation_covers_all_families(self, fitted):
        abl = ev.ablation(fitted["train_df"], fitted["test_df"])
        assert len(abl) >= 3
        assert "All three families" in set(abl["feature_set"])


# ------------------------------------------------- real-release schema quirks
class TestSchemaRobustness:
    """Regression tests for failure modes observed in real CERT archives.

    Each of these fails silently rather than raising, which is what makes them
    dangerous: the pipeline completes and reports metrics computed on nothing.
    """

    def test_domain_prefix_stripped(self):
        s = pd.Series(["DTAA/KEE0997", "KEE0997", "dtaa.com/ABC0001"])
        out = ingest.normalise_user(s)
        assert list(out) == ["KEE0997", "KEE0997", "ABC0001"]

    def test_normalisation_is_idempotent(self):
        s = pd.Series(["DTAA/KEE0997"])
        once = ingest.normalise_user(s)
        assert list(ingest.normalise_user(once)) == list(once)

    def test_empty_data_directory_has_unknown_provenance(self, tmp_path, monkeypatch):
        monkeypatch.setattr(C, "RAW", tmp_path)
        assert ingest.data_provenance() == "UNKNOWN"

    def test_synthetic_marker_is_preserved(self, tmp_path, monkeypatch):
        monkeypatch.setattr(C, "RAW", tmp_path)
        (tmp_path / "PROVENANCE.txt").write_text("SYNTHETIC test fixture\n")
        assert ingest.data_provenance() == "SYNTHETIC"

    def test_headerless_file_detected(self, tmp_path):
        p = tmp_path / "http.csv"
        p.write_text("{M8H9-W9NL75TH-1322KOLO},01/04/2010 07:08:47,"
                     "DTAA/AMA0606,PC-1514,http://cnet.com\n")
        assert ingest._has_header(p) is False

    def test_headed_file_detected(self, tmp_path):
        p = tmp_path / "logon.csv"
        p.write_text("id,date,user,pc,activity\n{X},01/04/2010 00:10:37,U,PC,Logon\n")
        assert ingest._has_header(p) is True

    def test_removable_media_derived_without_flag_column(self):
        """r4.2 file.csv lacks to_removable_media; it must be reconstructed."""
        files = pd.DataFrame({
            "id": ["f1", "f2"],
            "user": ["U1", "U1"],
            "pc": ["PC1", "PC1"],
            "date": pd.to_datetime(["2010-01-04 10:30", "2010-01-04 18:00"]),
            "day": pd.to_datetime(["2010-01-04", "2010-01-04"]),
        })
        device = pd.DataFrame({
            "user": ["U1", "U1"],
            "pc": ["PC1", "PC1"],
            "date": pd.to_datetime(["2010-01-04 10:00", "2010-01-04 11:00"]),
            "activity": ["Connect", "Disconnect"],
        })
        out = F._files_during_device_sessions(files, device)
        assert len(out) == 1
        assert int(out["n_file_to_removable"].iloc[0]) == 1, \
            "only the file event inside the connect window should count"
