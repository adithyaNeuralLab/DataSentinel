"""Comprehensive tests for DataSentinel v0.2.0 platform capabilities."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datasentinel import (
    DataSentinelBenchmark,
    DataSentinelSklearnValidator,
    DatasetDocGenerator,
    LineageTracker,
    Modality,
    ModelMonitor,
    RecommendationAndReadinessEngine,
    RuleSuite,
    ScalableEngine,
    ScheduledMonitor,
    SlackNotifier,
    VersionRegistry,
    analyze,
    analyze_features,
    anonymize_dataframe,
    clean_dataset,
    create_rest_server,
    from_pandera_schema,
    log_report_to_mlflow,
    profile_dataset,
    to_evidently_summary,
    to_great_expectations_suite,
    to_pandera_schema_spec,
    to_whylogs_summary,
    validate_statistics,
    validate_synthetic,
)
from datasentinel.api import ReportStore, handle_analyze_payload, handle_benchmark_payload


class TestPlatformV2(unittest.TestCase):
    def test_profiling_cleaning_and_explainer(self) -> None:
        raw = pd.DataFrame(
            {
                "price": ["$100", "$200", "$300", "$400", "$500", "$150", "$250", "$350", "$450", "$550"] * 2,
                "gender": ["Male", " male ", "FEMALE", "female", "MALE"] * 4,
                "const": [1] * 20,
                "val": [10.0, np.nan, -999.0, 12.0, 11.0] * 4,
                "target": [0, 1, 0, 1, 0] * 4,
            }
        )
        raw_copy = raw.copy(deep=True)

        prof = profile_dataset(raw, target="target")
        self.assertEqual(prof.n_rows, 20)
        self.assertIn("price", prof.columns)
        self.assertLess(prof.columns["const"].health_score, 80.0)

        cleaned = clean_dataset(raw, target="target")
        # Original dataset preserved immutably
        pd.testing.assert_frame_equal(raw, raw_copy)
        self.assertNotIn("const", cleaned.cleaned_df.columns)
        self.assertEqual(cleaned.cleaned_df["val"].isna().sum(), 0)
        self.assertEqual(cleaned.cleaned_df["gender"].nunique(), 2)
        self.assertTrue(pd.api.types.is_numeric_dtype(cleaned.cleaned_df["price"]))

        rep = analyze(raw, target="target")
        self.assertTrue(len(rep.issues) > 0)
        self.assertTrue(all(iss.root_cause and iss.modeling_impact and iss.confidence > 0 for iss in rep.issues))

    def test_privacy_and_anonymization(self) -> None:
        df = pd.DataFrame(
            {
                "email": ["alice@example.com", "bob@example.org", "carol@test.net"] * 5,
                "ssn": ["123-45-6789", "987-65-4321", "555-55-5555"] * 5,
                "api_key": ["sk-abcdefghijklmnopqrstuvwx", "ok", "ok"] * 5,
                "score": np.arange(15, dtype=float),
            }
        )
        rep = analyze(df, checks=["privacy"])
        codes = {i.code for i in rep.issues}
        self.assertIn("SENSITIVE_COLUMN_NAMES", codes)
        self.assertIn("PII_EXPOSURE_DETECTED", codes)
        self.assertIn("EXPOSED_SECRETS_OR_TOKENS", codes)

        anon = anonymize_dataframe(df, strategy="mask")
        self.assertNotIn("alice@example.com", anon["email"].tolist())
        self.assertIn("alice@example.com", df["email"].tolist())

    def test_smart_features_and_statistical_validation(self) -> None:
        rng = np.random.default_rng(77)
        n = 120
        x1 = rng.normal(0, 1, size=n)
        x2 = x1 * 2.0 + rng.normal(0, 0.02, size=n)  # collinear
        noise = rng.normal(0, 1, size=n)
        y = (x1 > 0).astype(int)
        # Make imbalanced 6:1
        df = pd.DataFrame({"x1": x1, "x2": x2, "noise": noise, "const": 5, "y": y})
        df = pd.concat([df[df["y"] == 0], df[df["y"] == 1].head(10)], ignore_index=True)

        f_res = analyze_features(df, target="y")
        self.assertTrue(len(f_res.high_correlation_pairs) >= 1)
        self.assertIn("x1", f_res.multicollinear_features)
        self.assertIn("const", f_res.low_information_features)
        self.assertTrue(f_res.class_imbalance["is_imbalanced"])
        self.assertIn("x1", f_res.feature_importance)

        s_res = validate_statistics(df, target="y")
        self.assertIn("x1", s_res.normality_tests)
        self.assertIn("x1", s_res.confidence_intervals)
        self.assertIn("x1", s_res.target_hypothesis_tests)
        self.assertTrue(s_res.target_hypothesis_tests["x1"]["significant_at_alpha"])

    def test_timeseries_and_synthetic_validation(self) -> None:
        n = 60
        dates = list(pd.date_range("2025-01-01", periods=30, freq="D")) + list(
            pd.date_range("2025-03-01", periods=30, freq="D")
        )
        t = np.arange(n, dtype=float)
        y = 0.5 * t + 5.0 * np.sin(2 * np.pi * t / 7.0)
        future_leak = np.roll(y, -1)
        future_leak[-1] = y[-1]
        ts_df = pd.DataFrame({"ts": dates, "feat_leak": future_leak, "y": y})

        rep = analyze(ts_df, target="y", time_col="ts", checks=["timeseries"])
        codes = {i.code for i in rep.issues}
        self.assertIn("MISSING_TIME_INTERVALS", codes)
        self.assertIn("NON_STATIONARY_TREND", codes)
        self.assertIn("FORECASTING_LOOKAHEAD_LEAKAGE", codes)

        rng = np.random.default_rng(11)
        real_df = pd.DataFrame({"a": rng.normal(0, 1, 80), "b": rng.normal(5, 2, 80), "y": rng.integers(0, 2, 80)})
        syn_df = real_df.copy()  # Identical copy -> high fidelity, low privacy
        syn_rep = validate_synthetic(real_df, syn_df, target="y")
        self.assertGreater(syn_rep.exact_memorized_rate, 0.9)
        self.assertLess(syn_rep.privacy_preservation_score, 30.0)

    def test_additional_modalities_audio_geo_genomic_medical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Silent WAV audio file
            wav_path = tdir / "silent.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(np.zeros(1600, dtype=np.int16).tobytes())
            aud_rep = analyze(wav_path)
            self.assertEqual(aud_rep.bundle.modality, Modality.AUDIO)
            self.assertIn("SILENT_AUDIO_CLIPS", {i.code for i in aud_rep.issues})

            # GeoJSON with out-of-bounds + null island
            geo_path = tdir / "pts.geojson"
            geo_path.write_text(
                json.dumps(
                    {
                        "type": "FeatureCollection",
                        "features": [
                            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}, "properties": {"id": 1}},
                            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [250.0, 95.0]}, "properties": {"id": 2}},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            geo_rep = analyze(geo_path)
            self.assertEqual(geo_rep.bundle.modality, Modality.GEOSPATIAL)
            geo_codes = {i.code for i in geo_rep.issues}
            self.assertIn("INVALID_GEOSPATIAL_COORDINATES", geo_codes)
            self.assertIn("NULL_ISLAND_COORDINATES", geo_codes)

            # FASTQ genomic file with low Phred & N bases
            fq_path = tdir / "reads.fastq"
            fq_path.write_text("@r1\nACGTNNNNNNNNNN\n+\n##############\n@r2\nACGTACGTACGTAC\n+\nIIIIIIIIIIIIII\n", encoding="utf-8")
            gen_rep = analyze(fq_path)
            self.assertEqual(gen_rep.bundle.modality, Modality.GENOMIC)
            gen_codes = {i.code for i in gen_rep.issues}
            self.assertIn("GENOMIC_HIGH_AMBIGUOUS_BASES", gen_codes)
            self.assertIn("GENOMIC_LOW_PHRED_QUALITY", gen_codes)

    def test_scalable_chunked_streaming_and_parallel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "big.csv"
            df = pd.DataFrame({"x": np.arange(500, dtype=float), "y": np.arange(500) % 2})
            df.to_csv(csv_p, index=False)

            eng = ScalableEngine()
            s_stats, sample = eng.stream_csv_or_jsonl(csv_p, chunksize=120, reservoir_size=200)
            self.assertEqual(s_stats.total_rows, 500)
            self.assertEqual(len(sample), 200)
            summary = s_stats.summary()
            self.assertAlmostEqual(summary["columns"]["x"]["mean"], 249.5, places=1)

            par_rep = analyze(df, target="y", parallel=True)
            self.assertGreater(par_rep.overall_score, 85.0)

    def test_rules_versioning_lineage_and_monitoring(self) -> None:
        df_v1 = pd.DataFrame({"id": [1, 2, 3, 4], "age": [25, 30, 35, 40], "status": ["ok", "ok", "bad", "ok"]})
        df_v2 = pd.DataFrame({"id": [1, 1, 3, 4], "age": [25, -5, 35, 40], "status": ["ok", "ok", "unknown", "ok"], "extra": [1, 2, 3, 4]})

        suite = (
            RuleSuite()
            .required_columns(["id", "age", "status"])
            .not_null("age")
            .numeric_range("age", 0, 120)
            .unique("id")
            .allowed_values("status", ["ok", "bad"])
        )
        self.assertTrue(suite.validate(df_v1).passed)
        res_v2 = suite.validate(df_v2)
        self.assertFalse(res_v2.passed)
        self.assertEqual(res_v2.failed_rules, 3)

        with tempfile.TemporaryDirectory() as tmp:
            reg = VersionRegistry(Path(tmp) / "versions.json")
            r1 = analyze(df_v1)
            r2 = analyze(df_v2)
            reg.register("v1", r1)
            reg.register("v2", r2)
            diff = reg.compare("v1", "v2")
            self.assertTrue(diff.content_changed)
            self.assertEqual(diff.added_columns, ["extra"])

            lineage = LineageTracker(Path(tmp) / "lineage.json")
            ev1 = lineage.record_validation(r1, source_uri="mem://v1")
            cleaned = clean_dataset(df_v2)
            ev2 = lineage.record_cleaning(cleaned, parent_event_id=ev1.event_id)
            self.assertEqual(ev2.parent_event_id, ev1.event_id)

        # Monitoring & Alerts
        rng = np.random.default_rng(1)
        ref = pd.DataFrame({"x": rng.normal(0, 1, 60), "y": rng.integers(0, 2, 60)})
        drifted = pd.DataFrame({"x": rng.normal(6, 1, 60), "y": np.ones(60, dtype=int)})
        mon = ModelMonitor(ref, target="y", min_overall_score=95.0, min_shift_score=90.0)
        sched = ScheduledMonitor(mon, lambda: drifted)
        mres = sched.run_once()
        self.assertTrue(len(mres.alerts) >= 1)
        slack_payload = SlackNotifier("https://hooks.slack.test/abc").build_payload(mres)
        self.assertIn("DataSentinel Monitor Alert", slack_payload["text"])

    def test_readiness_docs_benchmark_integrations_exports_and_api(self) -> None:
        rng = np.random.default_rng(3)
        good_df = pd.DataFrame({"a": rng.normal(0, 1, 80), "b": rng.normal(1, 1, 80), "y": rng.integers(0, 2, 80)})
        bad_df = pd.DataFrame({"a": [np.inf] * 40 + [1.0] * 40, "b": [np.nan] * 70 + [1.0] * 10, "y": [0] * 80})

        rep_good = analyze(good_df, target="y")
        self.assertEqual(len(rep_good.quality_dimensions), 7)

        rec = RecommendationAndReadinessEngine().evaluate(rep_good)
        self.assertTrue(rec.task_readiness["classification"].ready)
        self.assertFalse(rec.task_readiness["nlp"].ready)

        doc_md = DatasetDocGenerator().to_markdown(rep_good)
        self.assertIn("Dataset Documentation Card", doc_md)

        bench = DataSentinelBenchmark().evaluate({"good": good_df, "bad": bad_df}, targets={"good": "y", "bad": "y"})
        self.assertEqual(bench.leaderboard[0].dataset_name, "good")
        self.assertIn(bench.leaderboard[0].readiness_tier, ("Excellent", "Good"))

        # Integrations
        sk = DataSentinelSklearnValidator(min_score=60.0, raise_on_fail=True)
        sk.fit(good_df[["a", "b"]], good_df["y"])
        self.assertIsNotNone(sk.last_report_)
        self.assertIn("metrics", log_report_to_mlflow(rep_good))
        ge = to_great_expectations_suite(rep_good)
        self.assertTrue(len(ge["expectations"]) > 0)
        pa_spec = to_pandera_schema_spec(rep_good)
        self.assertIsInstance(from_pandera_schema(pa_spec), RuleSuite)
        self.assertIn("overall_score", to_evidently_summary(rep_good))
        self.assertIn("columns", to_whylogs_summary(rep_good))

        # PDF, Excel, Interactive HTML exports
        with tempfile.TemporaryDirectory() as tmp:
            pdf_p = Path(tmp) / "rep.pdf"
            xlsx_p = Path(tmp) / "rep.xlsx"
            ihtml_p = Path(tmp) / "dash.html"
            rep_good.to_pdf(pdf_p)
            rep_good.to_excel(xlsx_p)
            rep_good.to_interactive_html(ihtml_p)
            self.assertTrue(pdf_p.exists() and pdf_p.stat().st_size > 100)
            self.assertTrue(xlsx_p.exists() and xlsx_p.stat().st_size > 100)
            self.assertIn("Missing-Value Heatmap", ihtml_p.read_text(encoding="utf-8"))
            self.assertIn("<!DOCTYPE html>", rep_good._repr_html_())

        # REST API handler & report store verification
        store = ReportStore()
        code, body = handle_analyze_payload({"data": good_df.to_dict(orient="records"), "target": "y"}, store)
        self.assertEqual(code, 200)
        self.assertIn("report_id", body)
        stored = store.get(body["report_id"])
        self.assertIsNotNone(stored)
        self.assertEqual(stored.overall_score, body["overall_score"])

        b_code, b_body = handle_benchmark_payload(
            {"datasets": {"good": good_df.to_dict(orient="records"), "bad": bad_df.to_dict(orient="records")}, "targets": {"good": "y", "bad": "y"}}
        )
        self.assertEqual(b_code, 200)
        self.assertEqual(b_body["leaderboard"][0]["dataset_name"], "good")
        self.assertTrue(callable(create_rest_server))

    def test_opensource_regression_edge_cases(self) -> None:
        from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine

        diab = load_diabetes(as_frame=True).frame
        diab_rep = analyze(diab, target="target")
        self.assertNotIn("UNEXPECTED_NEGATIVE_VALUES", {i.code for i in diab_rep.issues})

        bc = load_breast_cancer(as_frame=True).frame
        bc_rep = analyze(bc, target="target", checks=["leakage"])
        self.assertNotIn("POTENTIAL_TARGET_LEAKAGE", {i.code for i in bc_rep.issues})

        wine = load_wine(as_frame=True).frame.sample(frac=1.0, random_state=7).reset_index(drop=True)
        wine_rep = analyze(wine, target="target", checks=["leakage", "shift"])
        self.assertNotIn("POTENTIAL_TARGET_LEAKAGE", {i.code for i in wine_rep.issues})
        self.assertNotIn("NUMERIC_DISTRIBUTION_SHIFT", {i.code for i in wine_rep.issues})

        digits = load_digits()
        dig_rep = analyze((digits.images[:200], digits.target[:200]), target="target", modality="image", checks=["privacy"])
        self.assertNotIn("PII_EXPOSURE_DETECTED", {i.code for i in dig_rep.issues})


if __name__ == "__main__":
    unittest.main()
