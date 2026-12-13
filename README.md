# tl-boost

Zero-dependency histogram-based **Gradient Boosted Decision Trees (GBDT)** in pure Rust (`std` only — no `rayon`, no `ndarray`, no C++ FFI).

Extracted from [tinyllm](https://github.com/rozinanime-sketch/tinyllm) as a standalone crate.

## Features

* **Zero external dependencies:** builds in seconds on Linux, macOS, and Windows.
* **Four objectives:**
  * `Objective::Logistic` (binary classification)
  * `Objective::Regression` (MSE / L2)
  * `Objective::Multiclass` (Softmax)
  * `Objective::LambdaRank` (group-wise Learning-to-Rank optimizing $\Delta\text{NDCG}$, with precomputed `IDCG`/discount tables)
* **Histogram binning + LightGBM-style subtraction:** builds histograms only for the smaller child node (`parent - smaller_child`) with reusable scratch arena.
* **Missing value (`NaN`) & categorical features:** learns optimal `default_left` direction and optimal subset splits (`g / (h + λ)` ordering) per split.
* **Sample weights & regularization:** `TrainOptions { weights, categorical }`, L2 (`lambda`), L1 (`alpha` soft-thresholding), `min_split_gain` ($\gamma$), `min_child_hessian`, `subsample`, `colsample`, and **GOSS** (`goss_top`, `goss_other`).
* **Python bindings (`py/`):** optional `PyO3` / `maturin` package (`pip install ./py`) keeping the core Rust crate 100% dependency-free.
* **Early stopping:** `train_with_early_stopping` with validation dataset and `patience`.
* **Deterministic multithreading:** `std::thread::scope` with fixed reduction order for bit-exact reproducibility by `seed`.
* **Human-readable serialization:** `Model::save()` / `Model::load()`.

## Benchmark vs LightGBM / XGBoost / CatBoost

Measured on the same machine and datasets under matched settings (`8 threads`, `max_bin = 64`, `300 trees`, `max_depth = 5`, `lr = 0.1`, `lambda = 1.0`):

**Ranking (`LambdaRank`, 264,627 train rows / 22,085 queries, 16 features):**

| Engine | top-1 | top-3 | NDCG@3 | Train time |
|---|---|---|---|---|
| `LightGBM` (`8 threads, 64 bins`) | 96.7% | 99.4% | 0.9762 | **1.79 s** |
| **`tl-boost`** (`8 threads, 64 bins`) | **96.8%** | **99.5%** | 0.9759 | **1.9 s** |
| `XGBoost` (`8 threads, 64 bins`) | 96.7% | 99.4% | 0.9760 | 3.55 s |
| `CatBoost (YetiRank)` (default bins) | 96.7% | 99.5% | 0.9775 | 17.3 s |

**Binary classification (30,187 train rows, 49 features):**

| Engine | Accuracy | Logloss | Train time |
|---|---|---|---|
| `LightGBM` (`8 threads, 64 bins`) | 96.6% | 0.0871 | **0.23 s** |
| `XGBoost` (`8 threads, 64 bins`) | 96.2% | 0.0923 | **0.31 s** |
| **`tl-boost` (default)** | 96.33% | 0.0925 | **0.5 s** |
| **`tl-boost` (GOSS 0.2/0.1)** | **96.78%** | 0.0882 | 0.7 s |
| `CatBoost` (default bins) | 96.5% | 0.0968 | 0.8 s |
| `forust-ml 0.4.8` (pure Rust) | 96.53% | — | 1.80 s |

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
