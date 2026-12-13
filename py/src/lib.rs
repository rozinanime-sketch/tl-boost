use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tl_boost::{train_with_options, Dataset, Model, Objective, Params, TrainOptions};

fn parse_objective(s: &str) -> PyResult<Objective> {
    match s.to_ascii_lowercase().as_str() {
        "logistic" | "binary" => Ok(Objective::Logistic),
        "regression" | "l2" | "mse" => Ok(Objective::Regression),
        "huber" => Ok(Objective::Huber),
        "lambdarank" | "rank" => Ok(Objective::LambdaRank),
        "multiclass" | "softmax" => Ok(Objective::Multiclass),
        other => Err(PyValueError::new_err(format!("unknown objective: {other}"))),
    }
}

#[pyclass]
struct TLBooster {
    objective: Objective,
    params: Params,
    model: Option<Model>,
    n_features: usize,
}

#[pymethods]
impl TLBooster {
    #[new]
    #[pyo3(signature = (
        objective = "logistic",
        trees = 200,
        depth = 5,
        learning_rate = 0.1,
        l2 = 1.0,
        alpha = 0.0,
        min_split_gain = 0.0,
        min_child_hessian = 1.0,
        bins = 64,
        subsample = 1.0,
        colsample = 1.0,
        goss_top = 1.0,
        goss_other = 1.0,
        seed = 1
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        objective: &str,
        trees: usize,
        depth: usize,
        learning_rate: f32,
        l2: f32,
        alpha: f32,
        min_split_gain: f32,
        min_child_hessian: f32,
        bins: usize,
        subsample: f32,
        colsample: f32,
        goss_top: f32,
        goss_other: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let obj = parse_objective(objective)?;
        let params = Params {
            trees,
            depth,
            learning_rate,
            lambda: l2,
            alpha,
            min_split_gain,
            min_child_hessian,
            bins,
            subsample,
            colsample,
            goss_top,
            goss_other,
            seed,
            ..Params::default()
        };
        Ok(TLBooster {
            objective: obj,
            params,
            model: None,
            n_features: 0,
        })
    }

    #[pyo3(signature = (x, y, groups = None, weights = None, categorical = None, feature_names = None))]
    fn fit(
        &mut self,
        x: Vec<Vec<f32>>,
        y: Vec<f32>,
        groups: Option<Vec<usize>>,
        weights: Option<Vec<f32>>,
        categorical: Option<Vec<bool>>,
        feature_names: Option<Vec<String>>,
    ) -> PyResult<()> {
        if x.is_empty() || x.len() != y.len() {
            return Err(PyValueError::new_err("x and y must be non-empty and have the same length"));
        }
        let d = x[0].len();
        if d == 0 || x.iter().any(|r| r.len() != d) {
            return Err(PyValueError::new_err("all rows in x must have equal non-zero length"));
        }
        let mut flat = Vec::with_capacity(x.len() * d);
        for row in x {
            flat.extend_from_slice(&row);
        }
        let ds = Dataset {
            x: flat,
            d,
            y,
            groups: groups.unwrap_or_default(),
        };
        let names_owned: Vec<String> = feature_names.unwrap_or_else(|| (0..d).map(|i| format!("f{i}")).collect());
        if names_owned.len() != d {
            return Err(PyValueError::new_err("feature_names length must match number of columns"));
        }
        let name_refs: Vec<&str> = names_owned.iter().map(String::as_str).collect();
        let w = weights.unwrap_or_default();
        if !w.is_empty() && w.len() != ds.n() {
            return Err(PyValueError::new_err("weights length must match y length"));
        }
        let cat = categorical.unwrap_or_default();
        if !cat.is_empty() && cat.len() != d {
            return Err(PyValueError::new_err("categorical length must match number of columns"));
        }
        let opts = TrainOptions {
            weights: &w,
            categorical: &cat,
        };
        self.n_features = d;
        self.model = Some(train_with_options(&ds, self.objective, &self.params, &name_refs, opts));
        Ok(())
    }

    fn predict(&self, x: Vec<Vec<f32>>) -> PyResult<Vec<f32>> {
        let m = self.model.as_ref().ok_or_else(|| PyValueError::new_err("model is not fitted"))?;
        if x.iter().any(|r| r.len() != self.n_features) {
            return Err(PyValueError::new_err("feature count mismatch"));
        }
        Ok(x.iter().map(|r| m.predict(r)).collect())
    }

    fn predict_proba(&self, x: Vec<Vec<f32>>) -> PyResult<Vec<Vec<f32>>> {
        let m = self.model.as_ref().ok_or_else(|| PyValueError::new_err("model is not fitted"))?;
        if x.iter().any(|r| r.len() != self.n_features) {
            return Err(PyValueError::new_err("feature count mismatch"));
        }
        Ok(x.iter().map(|r| m.predict_proba(r)).collect())
    }

    fn save(&self) -> PyResult<String> {
        let m = self.model.as_ref().ok_or_else(|| PyValueError::new_err("model is not fitted"))?;
        Ok(m.save())
    }

    #[classmethod]
    fn load(_cls: &Bound<'_, pyo3::types::PyType>, text: &str) -> PyResult<Self> {
        let m = Model::load(text).map_err(PyValueError::new_err)?;
        let n_features = m.feature_names.len();
        let objective = m.objective;
        Ok(TLBooster {
            objective,
            params: Params::default(),
            model: Some(m),
            n_features,
        })
    }

    fn importance(&self) -> PyResult<Vec<(String, f64)>> {
        let m = self.model.as_ref().ok_or_else(|| PyValueError::new_err("model is not fitted"))?;
        Ok(m.importance())
    }
}

#[pymodule(name = "tl_boost")]
fn tl_boost_mod(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TLBooster>()?;
    Ok(())
}
