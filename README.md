# tl-boost

Zero-dependency histogram-based **Gradient Boosted Decision Trees (GBDT)** in pure Rust (`std` only — no `rayon`, no `ndarray`, no C++ FFI).

Extracted from [tinyllm](https://github.com/rozinanime-sketch/tinyllm) as a standalone crate.

## Features

* **Zero external dependencies by default (`default = []`):** builds in seconds on Linux, macOS, and Windows; optional `--features rayon` enables work-stealing parallelism.
* **Six objectives:**
  * `Objective::Logistic` (binary classification)
  * `Objective::Regression` (MSE / L2)
  * `Objective::Huber` (Pseudo-Huber loss, outlier-resistant)
  * `Objective::Quantile` (Pinball / quantile loss with configurable `Params::quantile`, default `0.5`)
  * `Objective::Multiclass` (Softmax with Friedman $(K-1)/K$ hessian and class-prior logits)
  * `Objective::LambdaRank` (group-wise Learning-to-Rank optimizing $\Delta\text{NDCG}$, with precomputed `IDCG`/discount tables)
* **Tree growth modes:** level-wise (`depth`), **leaf-wise** (`max_leaves`), **symmetric / oblivious trees** (`symmetric: true`), and **multi-output vector leaves** (`vector_leaf: true` for `Objective::Multiclass`, building 1 tree per iteration instead of `n_classes`).
* **Histogram binning + LightGBM-style subtraction + EFB:** builds compact `(f32, f32)` histograms (8B/bin, matching `Bin<f32>`, with `f64` split-gain accumulation) only for the smaller child node (`parent - smaller_child`) with pre-allocated scratch arena and Exclusive Feature Bundling (`EFB`), plus compact 16-byte tree nodes for cache-friendly AVX2 `predict_batch` (including mixed numeric + categorical trees).
* **Missing value (`NaN`) & categorical features:** learns optimal `default_left` direction and optimal subset splits (`g / (h + λ)` ordering) per split.
* **Sample weights, monotone constraints & regularization:** `TrainOptions { weights, categorical, monotone_constraints }`, L2 (`lambda`), L1 (`alpha` soft-thresholding), `min_split_gain` ($\gamma$), `min_child_hessian`, `subsample`, `colsample`, `colsample_bynode`, `path_smoothing`, **GOSS** (`goss_top`, `goss_other`), and **MVS** (`mvs: true`, `mvs_reg`, with `p >= 0.05` stability clamp).
* **Exact TreeSHAP:** `Model::predict_contribs` / `predict_contribs_batch` (and `shap_values` in Python) returning per-feature contributions + bias summing to `predict(row)`.
* **Python bindings (`py/`):** optional `PyO3` / `maturin` package (`pip install ./py`) returning `numpy.ndarray` directly while keeping the core Rust crate 100% dependency-free.
* **Early stopping:** `train_with_early_stopping` with validation dataset and `patience`.
* **Deterministic multithreading:** `std::thread::scope` with fixed reduction order for bit-exact reproducibility by `seed` (or optional `--features rayon`).
* **Human-readable serialization & XGBoost JSON export:** `Model::save()` / `Model::load()` and `Model::export_xgboost_json()` (`to_xgboost_json()` in Python).

## Benchmark vs LightGBM / XGBoost / CatBoost

Measured on the same machine and datasets under matched settings (`8 threads`, `max_bin = 64`, `300 trees`, `max_depth = 5`, `lr = 0.1`, `lambda = 1.0`):

**Ranking (`LambdaRank`, 264,627 train rows / 22,085 queries, 16 features):**

| Engine | top-1 | top-3 | NDCG@3 | Train time |
|---|---|---|---|---|
| **`tl-boost`** (`8 threads, 64 bins`) | 96.6% | 99.2% | 0.9759 | **1.6 s** |
| `LightGBM` (`8 threads, 64 bins`) | 96.7% | 99.4% | 0.9762 | 1.79 s |
| `XGBoost` (`8 threads, 64 bins`) | 96.7% | 99.4% | 0.9760 | 3.55 s |
| `CatBoost (YetiRank)` (default bins) | 96.7% | 99.5% | 0.9775 | 17.3 s |

**Binary classification (30,187 train rows, 49 features):**

| Engine | Accuracy | Logloss | Train time |
|---|---|---|---|
| `LightGBM` (`8 threads, 64 bins`) | 96.6% | 0.0871 | **0.23 s** |
| `XGBoost` (`8 threads, 64 bins`) | 96.2% | 0.0923 | **0.31 s** |
| **`tl-boost` (default)** | 96.28% | 0.0942 | **0.45 s** |
| **`tl-boost` (GOSS 0.2/0.1)** | 96.58% | 0.0911 | **0.4 s** |
| `CatBoost` (default bins) | 96.5% | 0.0968 | 0.8 s |

### Pure-Rust GBDT Comparison (`gate`: 30,187 train / 2,017 test, 49 features, 300 trees, `depth = 5`)

Measured on the same machine with `RUSTFLAGS="-C target-cpu=native"` (`--release`):

| Crate | External deps | Accuracy | Logloss | Train time | Predict (2,017 rows) |
|---|---|---|---|---|---|
| **`tl-boost`** (`0.1.0`) | **0 (`std` only)** | **96.73%** | 0.0897 | **0.480 s** | 1.65 ms |
| `forust-ml` (`0.8.1`) | 6 (`rayon`, `serde`, …) | 96.43% | **0.0884** | 0.508 s | 7.33 ms |
| `hessboost` (`0.4.9`) | 11 (`rayon`, `zstd`, …) | 96.33% | 0.0901 | 0.536 s | **0.96 ms** |
| `nanogbm` (`0.7.0`) | 7 (`rayon`, `gxhash`, …) | 96.53% | 0.0924 | 1.067 s | 11.21 ms |
| `gbt-quantile` (`0.2.0`, L2) | 4 (`rayon`, `serde`, …) | 96.38% | 0.1183 | 30.121 s | 13.90 ms |

### Reproducible Open-Dataset Benchmarks (`python py/bench_open.py`)

**Environment:** AMD Ryzen 5 5600H (6C/12T, 8 threads used), 7.2 GiB RAM, Linux 7.3.8, `rustc 1.100.1`, `lightgbm 4.7.0`, `xgboost 3.4.1`, `scikit-learn 1.10.0`, `numpy 2.5.5`.  
Measured under matched settings (`8 threads`, `max_bin = 64`, `lr = 0.1`, `lambda = 1.0`).

**Trade-off summary:** On medium tabular datasets (20k–100k rows), `LightGBM` is faster to train (`0.60 s`–`1.12 s` vs `1.05 s`–`3.64 s`) thanks to its C++ / OpenMP runtime. `tl-boost` trades that medium-scale training speed for **zero external dependencies in pure Rust**, beating `LightGBM` by **3.8–11.4×** on batch `predict` (`15.4 ms` vs `59.3 ms` on California Housing — faster than `XGBoost` `18.7 ms`; `11.5 ms` with `vector_leaf = true` vs `130.6 ms` on Covertype — faster than `XGBoost` `40.5 ms`), and outperforming `XGBoost` in accuracy and training speed on both `California Housing` and `Covertype`.

**California Housing (20,640 rows, 8 features, 5-fold CV, `Regression`, 300 trees, `depth = 5`):**

| Engine | 5-fold RMSE | Train time (5 folds) | Predict time (5 folds) |
|---|---|---|---|
| **`tl-boost`** | **0.4598 ± 0.0110** | 1.05 s | **15.4 ms** |
| `LightGBM` | 0.4615 ± 0.0116 | **0.60 s** | 59.3 ms |
| `XGBoost` | 0.4619 ± 0.0112 | 2.04 s | 18.7 ms |

**Covertype (100,000 train / 25,000 test, 54 features, 7 classes, `Multiclass`, 100 trees):**

| Engine & growth settings | Accuracy | Logloss | Train time | Predict time |
|---|---|---|---|---|
| `LightGBM` (`num_leaves = 31`, `max_depth = -1`) | **85.24%** | **0.3703** | **1.12 s** | 123.8 ms |
| **`tl-boost` (`max_leaves = 31`, `depth = 0`)** | 83.80% | 0.4005 | 3.64 s | 62.2 ms |
| `LightGBM` (`num_leaves = 31`, `max_depth = 5`) | 81.19% | 0.4507 | **0.96 s** | 130.6 ms |
| **`tl-boost` (`vector_leaf = true`, `depth = 5`)** | 79.39% | 0.4947 | 1.51 s | **11.5 ms** |
| **`tl-boost` (`depth = 5`)** | 79.25% | 0.4854 | 2.02 s | 40.3 ms |
| `XGBoost` (`max_depth = 5`) | 78.68% | 0.4970 | 2.07 s | 40.5 ms |

## Quick Start

```rust
use tl_boost::{train, Dataset, Objective, Params};

let data = Dataset {
    x: vec![0.1, 0.2, 0.9, 0.1, 0.2, 0.8, 0.8, 0.9],
    d: 2,
    y: vec![0.0, 1.0, 1.0, 0.0],
    groups: Vec::new(),
};

let params = Params {
    trees: 60,
    depth: 3,
    min_child_hessian: 0.1,
    ..Default::default()
};

let model = train(&data, Objective::Logistic, &params, &["x0", "x1"]);
let prob = model.probability(&[0.85, 0.15]);
```

Run tests and example:

```sh
cargo test
cargo run --example quickstart
```

## License

[MIT](LICENSE)
