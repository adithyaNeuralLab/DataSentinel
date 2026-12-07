# DataSentinel (`v0.2.0`)

**End-to-End Dataset Quality, Reliability, Validation, Cleaning, Explainability, and Monitoring Platform**

`datasentinel` transforms dataset inspection into a complete, extensible platform for data scientists, ML engineers, and researchers across all data modalities.

---

## Core Capabilities

### 1. Six Core Reliability Pillars + Specialized Analyzers
- **Data Quality** (`DataQualityAnalyzer`) — missingness patterns, all-empty rows, constant/near-constant features, high-cardinality columns, `+/-inf` values, sentinel placeholders (`N/A`, `?`, `-999`), skewness, zero inflation, text encoding artifacts, corrupt/blank images.
- **Distribution Shifts** (`DistributionShiftAnalyzer`) — PSI, Kolmogorov-Smirnov (KS) tests, normalized Wasserstein distance, categorical JSD & Chi-square, unseen categories, text length/vocabulary OOV drift, target prior shift, and Multivariate Adversarial Validation (ROC-AUC).
- **Outliers** (`OutlierAnalyzer`) — consensus univariate IQR + robust MAD Z-score detection, multivariate Isolation Forest tail anomaly detection, rare categorical levels, text-length outliers.
- **Duplicate Records** (`DuplicateAnalyzer`) — exact row duplicates, feature duplicates across differing IDs, conflicting-label duplicates, numeric near-duplicates, TF-IDF cosine text near-duplicates, and perceptual `dHash` / MD5 image duplicates.
- **Potential Data Leakage** (`DataLeakageAnalyzer`) — cross-split row/text/image overlap, group/entity leakage (`group_col`), temporal lookahead (`time_col`), feature-to-target correlation, single-feature ROC-AUC / CV $R^2$, deterministic target mappings, and sequential ID leakage.
- **Feature Inconsistencies** (`FeatureInconsistencyAnalyzer`) — cross-split schema & semantic role drift, mixed Python types, formatted numeric strings (`$1,200`, `45%`), casing/whitespace collisions, mixed date formats, unexpected negatives, unit/scale jumps, collinear pairs, and mixed image modes/dimensions.

### 2. Platform Capabilities (`v0.2.0`)
- **Automated Dataset Profiling (`profile_dataset`)**: Per-column statistical summaries, quantiles, Shannon entropy, health scores (0–100), dtype recommendations, and automated insights.
- **Intelligent Anomaly Explanation Engine (`AnomalyExplainer`)**: Explains *why* each issue occurred, its modeling impact, confidence level, and suggested remediation (with optional custom `llm_explainer_fn`).
- **Automated Immutable Data Cleaning (`clean_dataset`)**: Sentinel/infinity cleanup, numeric string parsing, categorical whitespace/casing normalization, constant/duplicate removal, IQR winsorization, missing-value imputation, and dtype conversion—without mutating the source DataFrame.
- **Smart Feature Analysis (`analyze_features`)**: Correlation pairs, VIF multicollinearity, low-information predictors, RandomForest feature importance, mutual information, irrelevant predictors, and class imbalance diagnostics.
- **Advanced Statistical Validation (`validate_statistics`)**: Shapiro-Wilk / D'Agostino-Pearson normality tests, confidence intervals, correlation p-values, entropy, and Mann-Whitney U / Kruskal-Wallis target hypothesis tests.
- **Advanced Time-Series Reliability (`TimeSeriesAnalyzer`)**: Missing time intervals, irregular sampling, monotonic trend detection, lag autocorrelation (`ACF`), periodicity/seasonality, temporal concept drift, and forecasting lookahead leakage.
- **Privacy & Security (`PrivacyAnalyzer`, `anonymize_dataframe`)**: Detects emails, phones, SSNs, Luhn-validated credit cards, IPv4, API keys/JWTs, and sensitive column names with hash/mask/redact anonymization.
- **Additional Data Modalities**: **Tabular**, **Time-Series**, **Text/NLP**, **Images**, **Audio** (`.wav`/`.mp3`/`.flac`), **Video** (`.mp4`/`.avi`/`.mov`), **Geospatial** (`.geojson`, lat/lon bounds, Null-Island checks), **Medical Imaging** (`.dcm`/`.nii` + PHI checks), and **Genomic** (FASTA/FASTQ/VCF GC content, `N`-rate, Phred quality).
- **Scalable Big-Data Engine (`ScalableEngine`)**: Chunked streaming CSV/JSONL analysis (Welford online stats + reservoir sampling), parallel analyzer execution, optional GPU Z-score helper, and adapters for **Polars**, **Dask**, and **PySpark**.
- **7-Dimension Quality Scoring**: Completeness, Consistency, Validity, Uniqueness, Accuracy proxies, Freshness, and Distribution Stability.
- **Declarative Validation Rules (`RuleSuite`)**: `required_columns`, `not_null`, `numeric_range`, `unique`, `regex_match`, `allowed_values`, `date_range`, and custom row predicates.
- **Dataset Versioning & Lineage (`VersionRegistry`, `LineageTracker`)**: SHA-256 content hashes, version diffs (new/resolved issues, schema changes), and reproducible provenance logs.
- **Continuous Production Monitoring & Alerts (`ModelMonitor`, `ScheduledMonitor`, `SlackNotifier`, `EmailNotifier`)**: Monitors production batches for drift/quality degradation and fires Slack/email alerts.
- **Synthetic Data Validation (`validate_synthetic`)**: Marginal similarity, correlation preservation, privacy Distance-to-Closest-Record (DCR) memorization checks, and TSTR utility.
- **Model Readiness & Recommendations (`RecommendationAndReadinessEngine`)**: Preprocessing/sampling/test suggestions and per-task readiness across Classification, Regression, Clustering, NLP, Computer Vision, and Time-Series Forecasting.
- **Automated Documentation (`DatasetDocGenerator`)**: Markdown & JSON Data Cards and Data Dictionaries.
- **Benchmarking Leaderboard (`DataSentinelBenchmark`)**: Compares datasets and assigns readiness tiers (`Excellent`, `Good`, `Needs Attention`, `Not Suitable for Modeling`).
- **Multi-Format Reports & Interactive Dashboard**: JSON, Markdown, HTML, Interactive HTML/SVG Dashboard (heatmaps, correlation matrix, histograms), PDF, Excel (`.xlsx`), and Jupyter `_repr_html_()`.
- **REST API & Ecosystem Integrations**: Built-in REST API server + FastAPI factory, Scikit-learn Pipeline validator, PyTorch/TensorFlow/HuggingFace/MLflow/Jupyter/Kaggle helpers, and Great Expectations / Pandera / Evidently / whylogs bridges.

---

## Installation

```bash
pip install datasentinel-ai
# With optional extras (Rich UI, Pillow, Parquet, Excel, FastAPI, Streamlit):
pip install "datasentinel-ai[all]"
```

Or install from source:

```bash
git clone https://github.com/adithyaNeuralLab/DataSentinel.git
cd DataSentinel
pip install -e .
```

---

## Quickstart

```python
import datasentinel as ds

# 1. Comprehensive reliability analysis with anomaly explanations & 7 quality dimensions
report = ds.analyze("train.csv", target="label", parallel=True)
report.print_summary()
print(report.quality_dimensions)

# 2. Export reports (JSON, Markdown, HTML, Interactive Dashboard, PDF, Excel)
report.to_json("report.json")
report.to_interactive_html("dashboard.html")
report.to_pdf("report.pdf")
report.to_excel("report.xlsx")

# 3. Profile, Clean (immutably), & Generate Data Card
profile = ds.profile_dataset("train.csv", target="label")
cleaned = ds.clean_dataset("train.csv", target="label")
ds.DatasetDocGenerator().to_markdown(report, path="DATA_CARD.md")

# 4. Smart feature analysis & statistical validation
feat_info = ds.analyze_features(cleaned.cleaned_df, target="label")
stats_info = ds.validate_statistics(cleaned.cleaned_df, target="label")

# 5. Benchmark multiple datasets
bench = ds.DataSentinelBenchmark().evaluate({"raw": "train.csv", "clean": cleaned.cleaned_df}, targets={"raw": "label", "clean": "label"})
print(bench.to_markdown())
```

---

## CLI Usage

```bash
datasentinel analyze data.csv --target label --format interactive-html -o dashboard.html
datasentinel analyze test.csv --ref train.csv --target label --fail-below 80 --parallel
datasentinel profile data.csv --target label -o DATA_PROFILE.md
datasentinel clean raw.csv --target label -o clean.csv
datasentinel serve --host 127.0.0.1 --port 8000
```

---

## Real-World Open-Source Validation & Accuracy

`datasentinel` was evaluated against widely used open-source Kaggle, OpenML, UCI, and Scikit-learn datasets across tabular, geospatial, NLP text, and image modalities:

| Dataset | Modality | Shape | Score (Grade) | Key Findings Detected | Runtime |
|---|---|---|---:|---|---:|
| **Titanic** (Kaggle / OpenML 40945) | `multimodal` | 1,309 × 14 | 78.0 (`C`) | High missingness (`cabin`/`body`/`boat`), class-ordered shift, fare/sibsp outliers | 1.32s |
| **Adult Census Income** (UCI / OpenML 1590) | `tabular` | 48,842 × 15 | 88.0 (`B`) | Skewed `capital-gain` outliers, conflicting-label & exact duplicates, missingness | 2.41s |
| **California Housing** | `geospatial` | 20,640 × 9 | 78.0 (`C`) | Spatial/regional order shift, target shift, income/occupancy outliers | 1.75s |
| **German Credit** (OpenML 31) | `tabular` | 1,000 × 21 | 88.0 (`B`) | Univariate & multivariate outliers, sentinel placeholders | 0.89s |
| **20 Newsgroups** (NLP corpus) | `text` | 2,368 × 2 | 65.0 (`D`) | Exposed PII in message headers (emails/phones), encoding artifacts, near-duplicates | 12.13s |
| **Breast Cancer Wisconsin** | `tabular` | 569 × 31 | 88.0 (`B`) | Collinear geometric features, tail outliers (zero false-positive leakage) | 0.86s |
| **Diabetes Regression** | `tabular` | 442 × 11 | 99.4 (`A`) | Clean standardized features (zero false-positive negative-value warnings) | 0.53s |
| **Digits 8×8 Image Batch** | `image` | 1,797 × 13 | 88.0 (`B`) | Perceptual `dHash` near-duplicates, constant border columns, outliers | 1.16s |

### Detection Accuracy & Cleaning Impact
- **Controlled Fault-Injection Benchmark** (8 trials across clean i.i.d. splits and injected missingness, infinities, covariate/prior shifts, outliers, conflicting duplicates, train/test + target leakage, and casing/unit-scale inconsistencies):
  - **Precision:** `1.000` (`TP=13`, `FP=0`)
  - **Recall:** `1.000` (`FN=0`)
  - **F1-Score:** `1.000` | **Specificity:** `1.000` (`TN=9`)
- **Downstream ML Accuracy Impact (`clean_dataset` on Kaggle Titanic, 5-fold Stratified CV RandomForest):**
  - Raw numeric-only baseline (`1,045` usable rows): **67.46%**
  - After `datasentinel.clean_dataset()` (`1,309` usable rows): **78.92%** (**+11.45%** accuracy improvement)

## License

MIT License — see [LICENSE](LICENSE).
