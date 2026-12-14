"""Reproducible open-dataset benchmark: tl-boost vs LightGBM vs XGBoost."""

import time
import numpy as np
from sklearn.datasets import fetch_california_housing, fetch_covtype
from sklearn.metrics import accuracy_score, log_loss, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
import lightgbm as lgb
import xgboost as xgb
import tl_boost


def bench_california_housing():
    print("\n=== California Housing (20,640 rows, 8 features, 5-fold CV, Regression) ===")
    data = fetch_california_housing()
    X, y = data.data.astype(np.float32), data.target.astype(np.float32)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    trees, depth, lr, bins, threads = 300, 5, 0.1, 64, 8

    for name in ("tl-boost", "LightGBM", "XGBoost"):
        rmses, train_t, pred_t = [], 0.0, 0.0
        for tr_idx, te_idx in kf.split(X):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_te, y_te = X[te_idx], y[te_idx]
            t0 = time.perf_counter()
            if name == "tl-boost":
                X_tr_c = np.ascontiguousarray(X_tr, dtype=np.float32)
                y_tr_c = np.ascontiguousarray(y_tr, dtype=np.float32)
                X_te_c = np.ascontiguousarray(X_te, dtype=np.float32)
                t0 = time.perf_counter()
                m = tl_boost.TLBooster(
                    objective="regression", trees=trees, depth=depth,
                    learning_rate=lr, l2=1.0, bins=bins, seed=42,
                )
                m.fit(X_tr_c, y_tr_c)
                train_t += time.perf_counter() - t0
                t1 = time.perf_counter()
                preds = np.array(m.predict(X_te_c), dtype=np.float32)
                pred_t += time.perf_counter() - t1
            elif name == "LightGBM":
                m = lgb.LGBMRegressor(
                    n_estimators=trees, max_depth=depth, num_leaves=31,
                    learning_rate=lr, reg_lambda=1.0, max_bin=bins,
                    n_jobs=threads, random_state=42, verbosity=-1,
                )
                m.fit(X_tr, y_tr)
                train_t += time.perf_counter() - t0
                t1 = time.perf_counter()
                preds = m.predict(X_te)
                pred_t += time.perf_counter() - t1
            else:
                m = xgb.XGBRegressor(
                    n_estimators=trees, max_depth=depth, learning_rate=lr,
                    reg_lambda=1.0, max_bin=bins, tree_method="hist",
                    n_jobs=threads, random_state=42,
                )
                m.fit(X_tr, y_tr)
                train_t += time.perf_counter() - t0
                t1 = time.perf_counter()
                preds = m.predict(X_te)
                pred_t += time.perf_counter() - t1
            rmses.append(root_mean_squared_error(y_te, preds))
        print(f"  {name:<10} | 5-fold RMSE: {np.mean(rmses):.4f} ± {np.std(rmses):.4f} | train: {train_t:.2f}s | pred: {pred_t*1000:.1f}ms")


def bench_covtype():
    print("\n=== Covertype (100k train / 25k test, 54 features, 7 classes, Multiclass) ===")
    data = fetch_covtype()
    X_all = data.data.astype(np.float32)
    y_all = (data.target - 1).astype(np.int32)
    X_sub, _, y_sub, _ = train_test_split(
        X_all, y_all, train_size=125_000, stratify=y_all, random_state=42
    )
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sub, y_sub, train_size=100_000, stratify=y_sub, random_state=42
    )
    trees, depth, lr, bins, threads = 100, 5, 0.1, 64, 8

    for name in ("tl-boost", "tl-boost-lw", "tl-boost-vec", "LightGBM", "LightGBM-lw", "XGBoost"):
        t0 = time.perf_counter()
        if name in ("tl-boost", "tl-boost-lw", "tl-boost-vec"):
            X_tr_c = np.ascontiguousarray(X_tr, dtype=np.float32)
            y_tr_c = np.ascontiguousarray(y_tr, dtype=np.float32)
            X_te_c = np.ascontiguousarray(X_te, dtype=np.float32)
            t0 = time.perf_counter()
            m = tl_boost.TLBooster(
                objective="multiclass", trees=trees,
                depth=0 if name == "tl-boost-lw" else depth,
                max_leaves=31 if name == "tl-boost-lw" else 0,
                learning_rate=lr, l2=1.0, bins=bins, seed=42,
                min_child_hessian=0.01 if name == "tl-boost-vec" else 1.0,
                vector_leaf=(name == "tl-boost-vec"),
            )
            m.fit(X_tr_c, y_tr_c)
            train_t = time.perf_counter() - t0
            t1 = time.perf_counter()
            probs = np.array(m.predict_proba(X_te_c), dtype=np.float64)
            probs /= probs.sum(axis=1, keepdims=True)
            pred_t = time.perf_counter() - t1
        elif name in ("LightGBM", "LightGBM-lw"):
            m = lgb.LGBMClassifier(
                n_estimators=trees,
                max_depth=depth if name == "LightGBM" else -1,
                num_leaves=31,
                learning_rate=lr, reg_lambda=1.0, max_bin=bins,
                n_jobs=threads, random_state=42, verbosity=-1,
            )
            m.fit(X_tr, y_tr)
            train_t = time.perf_counter() - t0
            t1 = time.perf_counter()
            probs = m.predict_proba(X_te)
            pred_t = time.perf_counter() - t1
        else:
            m = xgb.XGBClassifier(
                n_estimators=trees, max_depth=depth, learning_rate=lr,
                reg_lambda=1.0, max_bin=bins, tree_method="hist",
                n_jobs=threads, random_state=42,
            )
            m.fit(X_tr, y_tr)
            train_t = time.perf_counter() - t0
            t1 = time.perf_counter()
            probs = m.predict_proba(X_te)
            pred_t = time.perf_counter() - t1
        acc = accuracy_score(y_te, np.argmax(probs, axis=1))
        ll = log_loss(y_te, probs)
        print(f"  {name:<10} | acc: {acc*100:.2f}% | logloss: {ll:.4f} | train: {train_t:.2f}s | pred: {pred_t*1000:.1f}ms")


if __name__ == "__main__":
    bench_california_housing()
    bench_covtype()
