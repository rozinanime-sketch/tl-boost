# tl-boost

Zero-dependency histogram-based **Gradient Boosted Decision Trees (GBDT)** in pure Rust (`std` only — no `rayon`, no `ndarray`, no C++ FFI).

Extracted from [tinyllm](https://github.com/rozinanime-sketch/tinyllm) as a standalone crate.

## Features

* **Zero external dependencies:** builds in seconds on Linux, macOS, and Windows.
* **Three objectives:**
  * `Objective::Logistic` (binary classification)
  * `Objective::Regression` (MSE / L2)
  * `Objective::LambdaRank` (group-wise Learning-to-Rank optimizing $\Delta\text{NDCG}$, with precomputed `IDCG`/discount tables)
* **Histogram binning + LightGBM-style subtraction:** builds histograms only for the smaller child node (`parent - smaller_child`).
* **Missing value (`NaN`) support:** learns optimal `default_left` direction per split.
* **Regularization & sampling:** L2 (`lambda`), L1 (`alpha` soft-thresholding), `min_split_gain` ($\gamma$), `min_child_hessian`, `subsample`, `colsample`, and **GOSS** (`goss_top`, `goss_other`).
* **Early stopping:** `train_with_early_stopping` with validation dataset and `patience`.
* **Deterministic multithreading:** `std::thread::scope` with fixed reduction order for bit-exact reproducibility by `seed`.
* **Human-readable serialization:** `Model::save()` / `Model::load()`.

## Benchmark vs LightGBM / XGBoost / CatBoost

Measured on the same datasets (300 trees, depth 5, `lr = 0.1`):

**Ranking (`LambdaRank`, 264,627 train rows / 22,085 queries, 16 features):**

| Engine | top-1 | top-3 | NDCG@3 | Train time |
|---|---|---|---|---|
| `LightGBM` | 96.7% | 99.4% | 0.9762 | **1.3 s** |
| **`tl-boost`** | **96.9%** | 99.3% | 0.9759 | **2.0 s** |
| `XGBoost` | 96.7% | 99.4% | 0.9760 | 3.3 s |
| `CatBoost (YetiRank)` | 96.7% | 99.5% | 0.9775 | 17.3 s |

**Binary classification (30,187 train rows, 49 features):**

| Engine | Accuracy | Logloss | Train time |
|---|---|---|---|
| `LightGBM` | 96.6% | 0.0871 | **0.3 s** |
| `XGBoost` | 96.2% | 0.0923 | **0.3 s** |
| **`tl-boost` (GOSS 0.2/0.1)** | **96.78%** | 0.0882 | 0.7 s |
| **`tl-boost` (default)** | 96.33% | 0.0925 | 0.6 s |
| `CatBoost` | 96.5% | 0.0968 | 0.8 s |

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
