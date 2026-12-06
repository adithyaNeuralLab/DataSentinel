# DataSentinel

**Generalized Dataset Reliability Analyzer for Data Scientists and Researchers**

`datasentinel` automatically evaluates datasets across **six core reliability dimensions** before modeling, training, or publishing:

1. **Data Quality** — missingness patterns, all-empty rows, constant/near-constant features, infinite values, disguised sentinel placeholders (`N/A`, `?`, `-999`), extreme skewness, zero inflation, text encoding artifacts, and corrupt/blank images.
2. **Distribution Shifts** — Population Stability Index (PSI), Kolmogorov-Smirnov (KS) tests, normalized Wasserstein distance, Jensen-Shannon divergence (JSD), Chi-square tests, unseen category rates, text length/vocabulary OOV drift, target prior shift, and Multivariate Adversarial Validation (ROC-AUC).
3. **Outliers** — consensus univariate IQR + robust MAD Z-score detection, multivariate Isolation Forest tail anomaly detection, rare categorical levels, and text-length outliers.
4. **Duplicate Records** — exact row duplicates, feature duplicates across differing IDs/timestamps, conflicting-label duplicates, numeric near-duplicates, TF-IDF cosine text near-duplicates, and perceptual `dHash` / MD5 image duplicates.
5. **Potential Data Leakage** — train/evaluation row overlap, text/image hash overlap, group/entity leakage (`group_col`), temporal lookahead leakage (`time_col`), suspicious feature-to-target correlation / single-feature ROC-AUC / CV $R^2$, deterministic target mappings, and sequential ID leakage.
6. **Feature Inconsistencies** — cross-split schema & semantic role drift, mixed Python types inside object columns, numeric strings (`"$1,200"`), casing/whitespace collisions (`"Male"` vs `" male "`), mixed date string formats, unexpected negative values, cross-split unit/scale jumps, collinear pairs, time-series ordering/sampling irregularities, and mixed image modes/dimensions.

---

## Generalized Across Modalities & Sources

`datasentinel` normalizes almost any dataset source into a unified representation with automatic schema and modality inference:

- **Tabular:** `pandas.DataFrame`, `Series`, CSV, TSV, Parquet, JSON/JSONL, Excel (`.xlsx`/`.xls`), NumPy 1D/2D/structured arrays, `(X, y)` tuples, lists of dicts, column dicts.
- **Time Series:** DataFrames or files with `DatetimeIndex` or `time_col`.
- **Text / NLP:** Lists of strings, text columns, `.txt` directories, JSONL corpora.
- **Image / Vision:** Image folders (flat or class-subdirectories), lists of image paths, 3D/4D image tensor batches `(N, H, W, C)` or `(N, C, H, W)`.
- **ML Framework Datasets:** Split dicts (`{"train": ..., "test": ...}`), HuggingFace `Dataset` / `DatasetDict`, PyTorch `Dataset`, and arbitrary indexable/iterable datasets.

---

## Installation

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[all]"        # rich terminal UI, Pillow image checks, pyarrow, openpyxl
pip install -e ".[dev]"        # pytest
```

---

## Quickstart (Python API)

```python
import datasentinel as ds

# Single dataset evaluation
report = ds.analyze("data/train.csv", target="label")
report.print_summary()

# Train vs. Test / Production comparison with group & temporal checks
report = ds.analyze(
    data="data/test.parquet",
    reference="data/train.parquet",
    target="churned",
    time_col="event_timestamp",
    group_col="customer_id",
)

print(f"Score: {report.overall_score}/100 (Grade {report.grade})")
print("Reliable for modeling:", report.is_reliable(threshold=75.0))

# Export reports
report.to_json("reliability_report.json")
report.to_markdown("reliability_report.md")
report.to_html("reliability_report.html")
```

### Custom Configuration & Analyzers

```python
from datasentinel import DataSentinel, SentinelConfig, QualityConfig

config = SentinelConfig(
    quality=QualityConfig(missing_warn_rate=0.02, missing_high_rate=0.20),
    max_sample_rows=100_000,
    reliable_score_threshold=80.0,
)

sentinel = DataSentinel(config=config)
report = sentinel.analyze({"train": train_df, "test": test_df}, target="target")
```

---

## Command-Line Interface

```bash
# Analyze a CSV, Parquet, JSONL, or image directory
datasentinel analyze path/to/dataset.csv --target label

# Compare current/test data against reference/train split and export HTML
datasentinel analyze test.csv --ref train.csv --target label --time-col ts --group-col user_id --format html -o report.html

# CI/CD pipeline reliability gate (exits with code 2 if score < 80 or critical issues exist)
datasentinel analyze data.parquet --target y --fail-below 80
```

You can also invoke via module:

```bash
python -m datasentinel analyze dataset.csv
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT License — see [LICENSE](LICENSE).
