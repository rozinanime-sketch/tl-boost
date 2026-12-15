use tl_boost::{ndcg_at, train, train_with_early_stopping, train_with_options, Dataset, Model, Objective, Params, TrainOptions};

/// Простой генератор (LCG), чтобы тесты не зависели от других крейтов.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// y = XOR(x0 > 0.5, x1 > 0.5); x2 — шум. Одно разбиение тут ничего не даёт — нужны деревья глубже 1.
fn xor(n: usize, seed: u64) -> Dataset {
    let mut r = Lcg(seed);
    let mut x = Vec::new();
    let mut y = Vec::new();
    for _ in 0..n {
        let (a, b, c) = (r.next(), r.next(), r.next());
        x.extend([a, b, c]);
        y.push(((a > 0.5) != (b > 0.5)) as u8 as f32);
    }
    Dataset { x, d: 3, y, groups: Vec::new() }
}

#[test]
fn logistic_learns_xor_and_ignores_noise() {
    let (tr, te) = (xor(2000, 1), xor(500, 2));
    let p = Params { trees: 60, depth: 3, ..Params::default() };
    let m = train(&tr, Objective::Logistic, &p, &["a", "b", "noise"]);
    let acc = (0..te.n()).filter(|&i| (m.probability(te.row(i)) > 0.5) == (te.y[i] > 0.5)).count() as f32 / te.n() as f32;
    assert!(acc > 0.95, "accuracy {acc}");
    let imp = m.importance();
    assert!(imp[2].0 == "noise" && imp[2].1 < 0.05, "{imp:?}");
}

/// Группы по 8 кандидатов; нужный (метка 1) — тот, у кого x0 + x1 больше всех, x2 — шум.
fn ranking(groups: usize, seed: u64) -> Dataset {
    let mut r = Lcg(seed);
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for _ in 0..groups {
        let rows: Vec<[f32; 3]> = (0..8).map(|_| [r.next(), r.next(), r.next()]).collect();
        let best = (0..8).max_by(|&a, &b| (rows[a][0] + rows[a][1]).total_cmp(&(rows[b][0] + rows[b][1]))).unwrap();
        for (i, row) in rows.iter().enumerate() {
            x.extend(row);
            y.push((i == best) as u8 as f32);
        }
    }
    Dataset { x, d: 3, y, groups: vec![8; groups] }
}

#[test]
fn lambdarank_puts_the_right_candidate_first() {
    let (tr, te) = (ranking(400, 3), ranking(200, 4));
    let p = Params { trees: 100, depth: 4, ..Params::default() };
    let m = train(&tr, Objective::LambdaRank, &p, &["a", "b", "noise"]);
    let scores: Vec<f32> = (0..te.n()).map(|i| m.predict(te.row(i))).collect();
    let random: Vec<f32> = (0..te.n()).map(|i| te.row(i)[2]).collect();
    let (ndcg, base) = (ndcg_at(&scores, &te.y, &te.groups, 1), ndcg_at(&random, &te.y, &te.groups, 1));
    assert!(ndcg > 0.8 && base < 0.3, "top-1 hit rate: model {ndcg}, noise {base}");
}

#[test]
fn saved_model_predicts_the_same() {
    let tr = xor(500, 5);
    let m = train(&tr, Objective::Logistic, &Params { trees: 10, ..Params::default() }, &["a", "b", "c"]);
    let back = Model::load(&m.save()).unwrap();
    assert_eq!(back.n_trees(), 10);
    assert_eq!(back.feature_names, m.feature_names);
    for i in 0..tr.n() {
        assert_eq!(back.predict(tr.row(i)), m.predict(tr.row(i)));
    }
}

#[test]
fn subsampling_still_learns_and_repeats_with_the_seed() {
    let (tr, te) = (ranking(400, 6), ranking(200, 7));
    let p = Params { trees: 100, depth: 4, subsample: 0.6, colsample: 0.7, seed: 3, ..Params::default() };
    let m = train(&tr, Objective::LambdaRank, &p, &["a", "b", "noise"]);
    let scores: Vec<f32> = (0..te.n()).map(|i| m.predict(te.row(i))).collect();
    let ndcg = ndcg_at(&scores, &te.y, &te.groups, 1);
    assert!(ndcg > 0.8, "top-1 hit rate {ndcg}");
    // та же затравка — та же модель; первые 40 деревьев — та же модель, что обученная на 40
    // (так проверяется и пересчёт предсказаний у строк вне подвыборки: от них зависят градиенты)
    let again = train(&tr, Objective::LambdaRank, &p, &["a", "b", "noise"]);
    let short = train(&tr, Objective::LambdaRank, &Params { trees: 40, ..p.clone() }, &["a", "b", "noise"]);
    for i in 0..te.n() {
        assert_eq!(again.predict(te.row(i)), m.predict(te.row(i)));
        assert_eq!(short.predict(te.row(i)), m.truncated(40).predict(te.row(i)));
    }
}

#[test]
fn regression_learns_nonlinear_function_and_roundtrips() {
    let mut r = Lcg(42);
    let mut make = |n: usize| -> Dataset {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let (a, b) = (r.next(), r.next());
            x.extend([a, b]);
            y.push(2.0 * a + (b > 0.5) as u8 as f32 * 3.0);
        }
        Dataset { x, d: 2, y, groups: Vec::new() }
    };
    let (tr, te) = (make(1500), make(300));
    let p = Params { trees: 80, depth: 4, alpha: 0.05, min_split_gain: 1e-3, ..Params::default() };
    let m = train(&tr, Objective::Regression, &p, &["a", "b"]);
    let mse: f32 = (0..te.n()).map(|i| (m.predict(te.row(i)) - te.y[i]).powi(2)).sum::<f32>() / te.n() as f32;
    assert!(mse < 0.05, "mse {mse}");
    let back = Model::load(&m.save()).unwrap();
    assert_eq!(back.predict(te.row(0)), m.predict(te.row(0)));
}

#[test]
fn goss_learns_xor_and_ranking() {
    let (tr, te) = (xor(2000, 10), xor(500, 11));
    let p = Params { trees: 80, depth: 3, goss_top: 0.3, goss_other: 0.2, seed: 7, ..Params::default() };
    let m = train(&tr, Objective::Logistic, &p, &["a", "b", "noise"]);
    let acc = (0..te.n()).filter(|&i| (m.probability(te.row(i)) > 0.5) == (te.y[i] > 0.5)).count() as f32 / te.n() as f32;
    assert!(acc > 0.92, "goss accuracy {acc}");

    let (rtr, rte) = (ranking(400, 12), ranking(200, 13));
    let rp = Params { trees: 100, depth: 4, goss_top: 0.3, goss_other: 0.2, seed: 8, ..Params::default() };
    let rm = train(&rtr, Objective::LambdaRank, &rp, &["a", "b", "noise"]);
    let scores: Vec<f32> = (0..rte.n()).map(|i| rm.predict(rte.row(i))).collect();
    let ndcg = ndcg_at(&scores, &rte.y, &rte.groups, 1);
    assert!(ndcg > 0.8, "goss ndcg {ndcg}");
}

#[test]
fn missing_values_nan_learn_default_direction_and_save() {
    let mut r = Lcg(99);
    let mut make = |n: usize| -> Dataset {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..n {
            let a = r.next();
            let v = if i % 4 == 0 { f32::NAN } else { a };
            // Когда NaN, цель = 1.0 (как при a > 0.7), иначе 0 при a <= 0.7
            let label = if v.is_nan() || v > 0.7 { 1.0 } else { 0.0 };
            x.extend([v, r.next()]);
            y.push(label);
        }
        Dataset { x, d: 2, y, groups: Vec::new() }
    };
    let (tr, te) = (make(1200), make(300));
    let p = Params { trees: 40, depth: 3, ..Params::default() };
    let m = train(&tr, Objective::Logistic, &p, &["x0", "noise"]);
    let acc = (0..te.n()).filter(|&i| (m.probability(te.row(i)) > 0.5) == (te.y[i] > 0.5)).count() as f32 / te.n() as f32;
    assert!(acc > 0.95, "nan accuracy {acc}");

    let back = Model::load(&m.save()).unwrap();
    for i in 0..te.n() {
        assert_eq!(back.predict(te.row(i)), m.predict(te.row(i)));
    }
}

#[test]
fn early_stopping_truncates_before_max_trees() {
    let (tr, val) = (xor(1000, 21), xor(400, 22));
    let p = Params { trees: 200, depth: 3, ..Params::default() };
    let m = train_with_early_stopping(&tr, &val, Objective::Logistic, &p, &["a", "b", "noise"], 10);
    assert!(m.n_trees() <= 200);
    let acc = (0..val.n()).filter(|&i| (m.probability(val.row(i)) > 0.5) == (val.y[i] > 0.5)).count() as f32 / val.n() as f32;
    assert!(acc > 0.94, "early stopping acc {acc}");
}

#[test]
fn multiclass_learns_three_classes_and_roundtrips() {
    let mut r = Lcg(77);
    let mut make = |n: usize| -> Dataset {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let (a, b) = (r.next(), r.next());
            x.extend([a, b]);
            let cls = if a + b < 0.7 { 0.0 } else if a > b { 1.0 } else { 2.0 };
            y.push(cls);
        }
        Dataset { x, d: 2, y, groups: Vec::new() }
    };
    let (tr, te) = (make(1500), make(300));
    let p = Params { trees: 60, depth: 3, ..Params::default() };
    let m = train(&tr, Objective::Multiclass, &p, &["a", "b"]);
    assert_eq!(m.n_classes(), 3);
    let acc = (0..te.n()).filter(|&i| m.predict_class(te.row(i)) == te.y[i] as usize).count() as f32 / te.n() as f32;
    assert!(acc > 0.90, "multiclass acc {acc}");

    let back = Model::load(&m.save()).unwrap();
    assert_eq!(back.n_classes(), 3);
    for i in 0..20 {
        assert_eq!(back.predict_proba(te.row(i)), m.predict_proba(te.row(i)));
    }
}

#[test]
fn categorical_split_and_sample_weights_work() {
    let mut r = Lcg(55);
    let mut make = |n: usize| -> (Dataset, Vec<f32>) {
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut w = Vec::new();
        for _ in 0..n {
            // Категория 0 и 3 -> класс 1; категория 1, 2, 4 -> класс 0 (немонотонная зависимость!)
            let cat = ((r.next() * 5.0) as usize).min(4);
            let label = if cat == 0 || cat == 3 { 1.0 } else { 0.0 };
            x.extend([cat as f32, r.next()]);
            y.push(label);
            w.push(if label > 0.5 { 2.0 } else { 1.0 });
        }
        (Dataset { x, d: 2, y, groups: Vec::new() }, w)
    };
    let ((tr, w), (te, _)) = (make(1200), make(300));
    let p = Params { trees: 20, depth: 2, ..Params::default() };
    let opts = TrainOptions { weights: &w, categorical: &[true, false], ..Default::default() };
    let m = train_with_options(&tr, Objective::Logistic, &p, &["cat", "noise"], opts);
    let acc = (0..te.n()).filter(|&i| (m.probability(te.row(i)) > 0.5) == (te.y[i] > 0.5)).count() as f32 / te.n() as f32;
    assert!(acc > 0.98, "categorical acc {acc}");

    let batch = m.predict_batch(&te.x, te.d);
    let back = Model::load(&m.save()).unwrap();
    for (i, &b) in batch.iter().enumerate() {
        assert!((b - m.predict(te.row(i))).abs() < 1e-5, "batch mismatch at {i}");
    }
    for i in 0..20 {
        assert_eq!(back.predict(te.row(i)), m.predict(te.row(i)));
    }
}

#[test]
fn efb_bundles_sparse_one_hot_features() {
    // 40 разреженных признаков (один активный индекс из 40 на строку -> 0 конфликтов -> EFB склеит в 1 бандл)
    let mut r = Lcg(123);
    let d = 40;
    let mut make = |n: usize| -> Dataset {
        let mut x = vec![0.0f32; n * d];
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let active = ((r.next() * d as f32) as usize).min(d - 1);
            x[i * d + active] = 1.0;
            y.push(if active < 10 { 1.0 } else { 0.0 });
        }
        Dataset { x, d, y, groups: Vec::new() }
    };
    let (tr, te) = (make(1600), make(400));
    let names: Vec<String> = (0..d).map(|i| format!("oh_{i}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let p = Params { trees: 60, depth: 3, ..Params::default() };
    let m = train(&tr, Objective::Logistic, &p, &refs);
    let acc = (0..te.n()).filter(|&i| (m.probability(te.row(i)) > 0.5) == (te.y[i] > 0.5)).count() as f32 / te.n() as f32;
    assert!(acc > 0.95, "efb accuracy {acc}");
}

#[test]
fn categorical_127_category_does_not_collide_with_nan_bin() {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..400 {
        let cat = if i % 2 == 0 { 127.0 } else { 0.0 };
        x.extend([cat, (i % 7) as f32]);
        y.push(if cat > 100.0 { 1.0 } else { 0.0 });
    }
    let ds = Dataset { x, d: 2, y, groups: Vec::new() };
    let p = Params { trees: 10, depth: 2, min_child_hessian: 0.1, ..Params::default() };
    let m = train_with_options(&ds, Objective::Logistic, &p, &["cat", "num"], TrainOptions { weights: &[], categorical: &[true, false], ..Default::default() });
    assert!(m.probability(&[127.0, 1.0]) > 0.7);
    assert!(m.probability(&[0.0, 1.0]) < 0.3);
}

#[test]
fn symmetric_trees_learn_xor_and_roundtrip() {
    let (tr, te) = (xor(2000, 31), xor(500, 32));
    let p = Params { trees: 80, depth: 3, symmetric: true, ..Params::default() };
    let m = train(&tr, Objective::Logistic, &p, &["a", "b", "noise"]);
    let acc = (0..te.n()).filter(|&i| (m.probability(te.row(i)) > 0.5) == (te.y[i] > 0.5)).count() as f32 / te.n() as f32;
    assert!(acc > 0.95, "symmetric acc {acc}");
    let back = Model::load(&m.save()).unwrap();
    for i in 0..te.n() {
        assert_eq!(back.predict(te.row(i)), m.predict(te.row(i)));
    }
}

#[test]
fn huber_regression_resists_outliers() {
    let mut r = Lcg(88);
    let mut make = |n: usize, with_outliers: bool| -> Dataset {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..n {
            let a = r.next();
            let mut val = 2.0 * a + 1.0;
            if with_outliers && i % 20 == 0 {
                val += 50.0;
            }
            x.push(a);
            y.push(val);
        }
        Dataset { x, d: 1, y, groups: Vec::new() }
    };
    let (tr, te) = (make(800, true), make(200, false));
    let p = Params { trees: 80, depth: 3, huber_delta: 0.5, ..Params::default() };
    let mh = train(&tr, Objective::Huber, &p, &["x"]);
    let mae: f32 = (0..te.n()).map(|i| (mh.predict(te.row(i)) - te.y[i]).abs()).sum::<f32>() / te.n() as f32;
    assert!(mae < 0.25, "huber mae {mae}");
}

#[test]
fn mvs_sampling() {
    let (tr, te) = (xor(2000, 10), xor(500, 11));
    let p = Params { trees: 80, depth: 3, mvs: true, subsample: 0.4, seed: 7, ..Params::default() };
    let m = train(&tr, Objective::Logistic, &p, &["a", "b", "noise"]);
    let acc = (0..te.n()).filter(|&i| (m.probability(te.row(i)) > 0.5) == (te.y[i] > 0.5)).count() as f32 / te.n() as f32;
    assert!(acc > 0.92, "mvs accuracy {acc}");

    let (rtr, rte) = (ranking(400, 12), ranking(200, 13));
    let rp = Params { trees: 100, depth: 4, mvs: true, subsample: 0.4, seed: 8, ..Params::default() };
    let rm = train(&rtr, Objective::LambdaRank, &rp, &["a", "b", "noise"]);
    let scores: Vec<f32> = (0..rte.n()).map(|i| rm.predict(rte.row(i))).collect();
    let ndcg = ndcg_at(&scores, &rte.y, &rte.groups, 1);
    assert!(ndcg > 0.8, "mvs ndcg {ndcg}");
}

#[test]
fn leafwise_learns_xor_and_roundtrips() {
    let (tr, te) = (xor(2000, 31), xor(500, 32));
    let p = Params { trees: 60, depth: 0, max_leaves: 15, ..Params::default() };
    let m = train(&tr, Objective::Logistic, &p, &["a", "b", "noise"]);
    let acc = (0..te.n()).filter(|&i| (m.probability(te.row(i)) > 0.5) == (te.y[i] > 0.5)).count() as f32 / te.n() as f32;
    assert!(acc > 0.94, "leafwise accuracy {acc}");
    let back = Model::load(&m.save()).unwrap();
    assert_eq!(back.probability(te.row(0)), m.probability(te.row(0)));
}

#[test]
fn quantile_regression_orders_p10_and_p90() {
    let mut r = Lcg(77);
    let mut x = Vec::new();
    let mut y = Vec::new();
    for _ in 0..1000 {
        let a = r.next();
        let noise = r.next() - 0.5;
        x.push(a);
        y.push(2.0 * a + noise);
    }
    let ds = Dataset { x, d: 1, y, groups: Vec::new() };
    let p10 = train(&ds, Objective::Quantile, &Params { trees: 80, depth: 3, quantile: 0.1, ..Params::default() }, &["x"]);
    let p90 = train(&ds, Objective::Quantile, &Params { trees: 80, depth: 3, quantile: 0.9, ..Params::default() }, &["x"]);
    let q10 = p10.predict(&[0.5]);
    let q90 = p90.predict(&[0.5]);
    assert!(q10 < 1.0 && q90 > 1.0 && q90 - q10 > 0.5, "q10={q10}, q90={q90}");
    let back = Model::load(&p10.save()).unwrap();
    assert_eq!(back.predict(&[0.5]), q10);
}

#[test]
fn predict_batch_matches_predict_with_categorical_and_nan() {
    let mut r = Lcg(99);
    let n = 600;
    let d = 3;
    let mut x = Vec::with_capacity(n * d);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let cat = (i % 6) as f32;
        let num = r.next() * 2.0 - 1.0;
        let sparse = if i % 5 == 0 { f32::NAN } else { r.next() };
        let label = if (cat == 1.0 || cat == 4.0) && num > -0.2 { 1.0 } else { 0.0 };
        x.extend_from_slice(&[if i % 11 == 0 { f32::NAN } else { cat }, num, sparse]);
        y.push(label);
    }
    let ds = Dataset { x: x.clone(), d, y, groups: Vec::new() };
    let opts = tl_boost::TrainOptions {
        weights: &[],
        categorical: &[true, false, false],
        ..Default::default()
    };
    let m = tl_boost::train_with_options(
        &ds,
        Objective::Logistic,
        &Params { trees: 40, depth: 4, ..Params::default() },
        &["cat", "num", "sparse"],
        opts,
    );
    let batch = m.predict_batch(&x, d);
    assert_eq!(batch.len(), n);
    for i in 0..n {
        let single = m.predict(&x[i * d..(i + 1) * d]);
        assert!((batch[i] - single).abs() < 1e-5, "row {i}: batch={} single={single}", batch[i]);
    }
}

#[test]
fn edge_cases_single_row_constant_and_all_nan_features() {
    // 1 строка
    let ds1 = Dataset { x: vec![1.0, 2.0], d: 2, y: vec![3.0], groups: Vec::new() };
    let m1 = train(&ds1, Objective::Regression, &Params { trees: 5, ..Params::default() }, &["a", "b"]);
    assert!(m1.predict(&[1.0, 2.0]).is_finite());

    // Константный столбец + полностью NaN столбец
    let ds2 = Dataset {
        x: vec![
            5.0, f32::NAN, 0.1,
            5.0, f32::NAN, 0.2,
            5.0, f32::NAN, 0.8,
            5.0, f32::NAN, 0.9,
        ],
        d: 3,
        y: vec![0.0, 0.0, 1.0, 1.0],
        groups: Vec::new(),
    };
    let m2 = train(&ds2, Objective::Logistic, &Params { trees: 10, min_child_hessian: 0.1, ..Params::default() }, &["const", "all_nan", "sig"]);
    let p_low = m2.probability(&[5.0, f32::NAN, 0.1]);
    let p_high = m2.probability(&[5.0, f32::NAN, 0.9]);
    assert!(p_low.is_finite() && p_high.is_finite() && p_high > p_low, "p_low={p_low} p_high={p_high}");
}

#[test]
fn efb_categorical_mvs_nan_combination() {
    let mut r = Lcg(123);
    let n = 800;
    let d = 6; // 4 разреженных one-hot + 1 категориальный + 1 числовой с NaN
    let mut x = vec![0.0f32; n * d];
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let oh = i % 4;
        x[i * d + oh] = 1.0;
        let cat = (i % 5) as f32;
        let num = if i % 9 == 0 { f32::NAN } else { r.next() };
        x[i * d + 4] = cat;
        x[i * d + 5] = num;
        y.push(if oh < 2 || cat == 3.0 { 1.0 } else { 0.0 });
    }
    let ds = Dataset { x: x.clone(), d, y, groups: Vec::new() };
    let opts = tl_boost::TrainOptions {
        weights: &[],
        categorical: &[false, false, false, false, true, false],
        ..Default::default()
    };
    let p = Params {
        trees: 35,
        depth: 4,
        subsample: 0.7,
        mvs: true,
        ..Params::default()
    };
    let m = tl_boost::train_with_options(&ds, Objective::Logistic, &p, &["o0", "o1", "o2", "o3", "cat", "num"], opts);
    let batch = m.predict_batch(&x, d);
    for i in 0..n {
        let single = m.predict(&x[i * d..(i + 1) * d]);
        assert!((batch[i] - single).abs() < 1e-5);
    }
}

#[test]
fn concurrent_predict_batch_on_shared_model() {
    let ds = xor(1000, 55);
    let m = std::sync::Arc::new(train(&ds, Objective::Logistic, &Params { trees: 80, depth: 4, ..Params::default() }, &["a", "b", "c"]));
    let te = xor(400, 56);
    let expected: Vec<f32> = (0..te.n()).map(|i| m.predict(te.row(i))).collect();
    std::thread::scope(|s| {
        for _ in 0..4 {
            let m = std::sync::Arc::clone(&m);
            let x = &te.x;
            let expected = &expected;
            s.spawn(move || {
                let got = m.predict_batch(x, te.d);
                assert_eq!(got.len(), expected.len());
                for (a, b) in got.iter().zip(expected.iter()) {
                    assert!((a - b).abs() < 1e-5, "{a} vs {b}");
                }
            });
        }
    });
}

#[test]
fn model_load_rejects_corrupted_trees() {
    let base_hdr = "tl-boost 1\nobjective regression\nfeatures a\tb\ngain 1.0 0.5\nbase 0.0\n";
    // Выход за границы дочернего узла
    assert!(Model::load(&format!("{base_hdr}tree S0,0.5,1,9 L1.0\n")).is_err());
    // Выход за границы признака
    assert!(Model::load(&format!("{base_hdr}tree S5,0.5,1,2 L1.0 L2.0\n")).is_err());
    // Выход за границы cat_mask
    assert!(Model::load(&format!("{base_hdr}tree S0,0.5,1,2 L1.0 L2.0\n")).is_ok());
    assert!(Model::load("tl-boost 1\nobjective regression\nfeatures a\tb\ngain 1.0 0.5\nbase 0.0\ntree C0,3,1,2,1 L1.0 L2.0\n").is_ok());
    // Цикл в дереве (0 -> 1 -> 2 -> 1)
    assert!(Model::load(&format!("{base_hdr}tree S0,0.5,1,3 S1,0.5,2,3 S0,0.5,1,3 L1.0\n")).is_err());
    // Неверное число листьев в symmetric tree
    assert!(Model::load(&format!("{base_hdr}sym S0,0.5,1 | 1.0\n")).is_err());
}

#[test]
fn weighted_quantile_uses_sample_weights() {
    let ds = Dataset {
        x: vec![0.0, 0.0, 0.0, 1.0],
        d: 1,
        y: vec![0.0, 0.0, 0.0, 100.0],
        groups: Vec::new(),
    };
    let unweighted = train(&ds, Objective::Quantile, &Params { trees: 1, depth: 1, quantile: 0.5, min_child_hessian: 100.0, ..Params::default() }, &["x"]);
    let opts = tl_boost::TrainOptions { weights: &[1.0, 1.0, 1.0, 10.0], categorical: &[], ..Default::default() };
    let weighted = tl_boost::train_with_options(
        &ds,
        Objective::Quantile,
        &Params { trees: 1, depth: 1, quantile: 0.5, min_child_hessian: 100.0, ..Params::default() },
        &["x"],
        opts,
    );
    assert!(unweighted.predict(&[0.0]) < 1.0);
    assert!(weighted.predict(&[0.0]) > 50.0);
}

#[test]
fn huber_early_stopping_and_feature_importance_truncation() {
    let mut r = Lcg(333);
    let make = |n: usize, r: &mut Lcg| {
        let mut x = Vec::with_capacity(n * 2);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let a = r.next() * 10.0;
            let b = r.next();
            x.extend_from_slice(&[a, b]);
            y.push(if i % 25 == 0 { 200.0 } else { 3.0 * a });
        }
        Dataset { x, d: 2, y, groups: Vec::new() }
    };
    let tr = make(400, &mut r);
    let val = make(150, &mut r);
    let p = Params { trees: 120, depth: 3, huber_delta: 5.0, ..Params::default() };
    let m = tl_boost::train_with_early_stopping(&tr, &val, Objective::Huber, &p, &["sig", "noise"], 10);
    let used_trees = m.n_trees();
    assert!(used_trees > 0 && used_trees <= 120);
    // Важность признаков после truncate должна точно совпадать с моделью, обученной ровно на used_trees.
    let m_exact = train(&tr, Objective::Huber, &Params { trees: used_trees, ..p }, &["sig", "noise"]);
    assert_eq!(m.importance(), m_exact.importance());
}

#[test]
fn deterministic_training_on_large_dataset() {
    let ds = xor(12_000, 777);
    let p = Params { trees: 25, depth: 5, seed: 42, ..Params::default() };
    let m1 = train(&ds, Objective::Logistic, &p, &["a", "b", "c"]);
    let m2 = train(&ds, Objective::Logistic, &p, &["a", "b", "c"]);
    assert_eq!(m1.save(), m2.save());
}

#[test]
fn colsample_bynode_and_path_smoothing_work() {
    let (tr, te) = (xor(1500, 91), xor(400, 92));
    let p = Params {
        trees: 60,
        depth: 4,
        colsample_bynode: 0.7,
        path_smoothing: 5.0,
        ..Params::default()
    };
    let m = train(&tr, Objective::Logistic, &p, &["a", "b", "c"]);
    let acc = (0..te.n()).filter(|&i| (m.probability(te.row(i)) > 0.5) == (te.y[i] > 0.5)).count() as f32 / te.n() as f32;
    assert!(acc > 0.90, "acc={acc}");
}

#[test]
fn monotone_constraints_enforced() {
    let mut r = Lcg(404);
    let n = 600;
    let mut x = Vec::with_capacity(n * 2);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let a = r.next() * 10.0;
        let b = r.next() * 10.0;
        let noise = (r.next() - 0.5) * 4.0;
        x.extend_from_slice(&[a, b]);
        y.push(2.0 * a - b + noise);
    }
    let ds = Dataset { x, d: 2, y, groups: Vec::new() };
    let opts = TrainOptions { monotone_constraints: &[1, -1], ..Default::default() };
    let m = train_with_options(&ds, Objective::Regression, &Params { trees: 50, depth: 4, ..Params::default() }, &["inc", "dec"], opts);
    // При фиксированном b предсказание не убывает с ростом a, и не возрастает с ростом b при фиксированном a.
    let mut prev_a = f32::NEG_INFINITY;
    for step in 0..=20 {
        let a = step as f32 * 0.5;
        let p = m.predict(&[a, 5.0]);
        assert!(p >= prev_a - 1e-5, "non-monotone inc at a={a}: {p} < {prev_a}");
        prev_a = p;
    }
    let mut prev_b = f32::INFINITY;
    for step in 0..=20 {
        let b = step as f32 * 0.5;
        let p = m.predict(&[5.0, b]);
        assert!(p <= prev_b + 1e-5, "non-monotone dec at b={b}: {p} > {prev_b}");
        prev_b = p;
    }
}

#[test]
fn tree_shap_contribs_sum_to_prediction() {
    let ds = xor(800, 606);
    for symmetric in [false, true] {
        let m = train(&ds, Objective::Logistic, &Params { trees: 20, depth: 3, symmetric, ..Params::default() }, &["a", "b", "c"]);
        for i in 0..20 {
            let row = ds.row(i);
            let pred = m.predict(row);
            let contribs = m.predict_contribs(row);
            assert_eq!(contribs.len(), 4);
            let sum: f32 = contribs.iter().sum();
            assert!((sum - pred).abs() < 1e-4, "sym={symmetric} sum={sum} pred={pred}");
        }
        let batch = m.predict_contribs_batch(&ds.x[..30], 3);
        assert_eq!(batch.len(), 10 * 4);
        assert_eq!(&batch[..4], m.predict_contribs(ds.row(0)).as_slice());
    }
}

#[test]
fn export_xgboost_json_contains_valid_structure() {
    let ds = xor(400, 808);
    let m = train(&ds, Objective::Logistic, &Params { trees: 5, depth: 3, ..Params::default() }, &["a", "b", "c"]);
    let json = m.export_xgboost_json();
    assert!(json.contains("\"version\":[2,0,0]"));
    assert!(json.contains("\"binary:logistic\""));
    assert!(json.contains("\"left_children\""));
    assert!(json.contains("\"split_conditions\""));

    let ms = train(&ds, Objective::Logistic, &Params { trees: 2, depth: 2, symmetric: true, ..Params::default() }, &["a", "b", "c"]);
    let jsons = ms.export_xgboost_json();
    assert!(jsons.contains("\"num_nodes\":\"7\""));
}

#[test]
fn vector_leaf_multiclass_learns_and_roundtrips() {
    let mut r = Lcg(909);
    let n = 600;
    let mut x = Vec::with_capacity(n * 2);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let a = r.next();
        let b = r.next();
        x.extend_from_slice(&[a, b]);
        y.push(if a + b < 0.7 { 0.0 } else if a > b { 1.0 } else { 2.0 });
    }
    let ds = Dataset { x: x.clone(), d: 2, y, groups: Vec::new() };
    let p = Params { trees: 40, depth: 4, vector_leaf: true, ..Params::default() };
    let m = train(&ds, Objective::Multiclass, &p, &["a", "b"]);
    assert_eq!(m.n_trees(), 40);
    let acc = (0..n).filter(|&i| m.predict_class(ds.row(i)) == ds.y[i] as usize).count() as f32 / n as f32;
    assert!(acc > 0.90, "vector_leaf acc={acc}");

    let batch_p = m.predict_proba_batch(&x, 2);
    for i in 0..10 {
        let single_p = m.predict_proba(ds.row(i));
        for c in 0..3 {
            assert!((batch_p[i * 3 + c] - single_p[c]).abs() < 1e-5);
        }
    }
    let back = Model::load(&m.save()).unwrap();
    assert_eq!(back.predict_proba(ds.row(0)), m.predict_proba(ds.row(0)));

    let mlw = train(&ds, Objective::Multiclass, &Params { trees: 40, depth: 0, max_leaves: 15, vector_leaf: true, ..Params::default() }, &["a", "b"]);
    let acc_lw = (0..n).filter(|&i| mlw.predict_class(ds.row(i)) == ds.y[i] as usize).count() as f32 / n as f32;
    assert!(acc_lw > 0.90, "vector_leaf leafwise acc={acc_lw}");
}

#[test]
fn high_cardinality_categorical_above_128_learns_and_roundtrips() {
    let n = 1000;
    let mut x = Vec::with_capacity(n * 2);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let cat = (i % 200) as f32; // 200 категорий (> 128)
        let num = (i as f32) * 0.001;
        x.extend_from_slice(&[cat, num]);
        y.push(if cat >= 150.0 { 1.0 } else { 0.0 });
    }
    let ds = Dataset { x: x.clone(), d: 2, y, groups: Vec::new() };
    let opts = TrainOptions { categorical: &[true, false], ..Default::default() };
    let m = train_with_options(
        &ds,
        Objective::Logistic,
        &Params { trees: 20, depth: 3, ..Params::default() },
        &["cat200", "num"],
        opts,
    );
    let acc = (0..n).filter(|&i| (m.probability(ds.row(i)) >= 0.5) == (ds.y[i] >= 0.5)).count() as f32 / n as f32;
    assert!(acc > 0.95, "high-card cat acc={acc}");

    let batch = m.predict_batch(&x, 2);
    assert!((batch[160] - m.predict(ds.row(160))).abs() < 1e-5);

    let back = Model::load(&m.save()).unwrap();
    for i in [10, 140, 160, 195] {
        assert!((back.predict(ds.row(i)) - m.predict(ds.row(i))).abs() < 1e-5);
    }
}
