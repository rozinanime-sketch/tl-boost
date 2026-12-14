use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tl_boost::{train_with_options, Dataset, Model, Objective, Params, TrainOptions};

fn extract_x(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f32>, usize)> {
    if let Ok(buf) = PyBuffer::<f32>::get(obj) {
        if buf.dimensions() == 2 && buf.is_c_contiguous() {
            let shape = buf.shape();
            let (n, d) = (shape[0], shape[1]);
            if n == 0 || d == 0 {
                return Err(PyValueError::new_err("x must be non-empty 2D array"));
            }
            let mut flat = vec![0.0f32; n * d];
            buf.copy_to_slice(py, &mut flat)?;
            return Ok((flat, d));
        }
    }
    let rows: Vec<Vec<f32>> = obj.extract()?;
    if rows.is_empty() {
        return Err(PyValueError::new_err("x must be non-empty"));
    }
    let d = rows[0].len();
    if d == 0 || rows.iter().any(|r| r.len() != d) {
        return Err(PyValueError::new_err("all rows in x must have equal non-zero length"));
    }
    let mut flat = Vec::with_capacity(rows.len() * d);
    for row in rows {
        flat.extend_from_slice(&row);
    }
    Ok((flat, d))
}

fn extract_1d_f32(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if let Ok(buf) = PyBuffer::<f32>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            let mut out = vec![0.0f32; buf.item_count()];
            buf.copy_to_slice(py, &mut out)?;
            return Ok(out);
        }
    }
    obj.extract()
}

fn parse_objective(s: &str) -> PyResult<Objective> {
    match s.to_ascii_lowercase().as_str() {
        "logistic" | "binary" => Ok(Objective::Logistic),
        "regression" | "l2" | "mse" => Ok(Objective::Regression),
        "huber" => Ok(Objective::Huber),
        "quantile" | "pinball" => Ok(Objective::Quantile),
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
        colsample_bynode = 1.0,
        path_smoothing = 0.0,
        goss_top = 1.0,
        goss_other = 1.0,
        max_leaves = 0,
        quantile = 0.5,
        vector_leaf = false,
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
        colsample_bynode: f32,
        path_smoothing: f32,
        goss_top: f32,
        goss_other: f32,
        max_leaves: usize,
        quantile: f32,
        vector_leaf: bool,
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
            colsample_bynode,
            path_smoothing,
            goss_top,
            goss_other,
            max_leaves,
            quantile,
            vector_leaf,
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

    #[pyo3(signature = (x, y, groups = None, weights = None, categorical = None, monotone_constraints = None, feature_names = None))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        groups: Option<Vec<usize>>,
        weights: Option<Vec<f32>>,
        categorical: Option<Vec<bool>>,
        monotone_constraints: Option<Vec<i8>>,
        feature_names: Option<Vec<String>>,
    ) -> PyResult<()> {
        let (flat, d) = extract_x(py, x)?;
        let y_vec = extract_1d_f32(py, y)?;
        let n = flat.len() / d;
        if n != y_vec.len() {
            return Err(PyValueError::new_err("x and y must have the same length"));
        }
        let ds = Dataset {
            x: flat,
            d,
            y: y_vec,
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
        let mono = monotone_constraints.unwrap_or_default();
        if !mono.is_empty() && mono.len() != d {
            return Err(PyValueError::new_err("monotone_constraints length must match number of columns"));
        }
        let opts = TrainOptions {
            weights: &w,
            categorical: &cat,
            monotone_constraints: &mono,
        };
        self.n_features = d;
        self.model = Some(train_with_options(&ds, self.objective, &self.params, &name_refs, opts));
        Ok(())
    }

    fn predict<'py>(&self, py: Python<'py>, x: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let m = self.model.as_ref().ok_or_else(|| PyValueError::new_err("model is not fitted"))?;
        let (flat, d) = extract_x(py, x)?;
        if d != self.n_features {
            return Err(PyValueError::new_err("feature count mismatch"));
        }
        Ok(PyArray1::from_vec(py, m.predict_batch(&flat, d)))
    }

    fn predict_proba<'py>(&self, py: Python<'py>, x: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let m = self.model.as_ref().ok_or_else(|| PyValueError::new_err("model is not fitted"))?;
        let (flat, d) = extract_x(py, x)?;
        if d != self.n_features {
            return Err(PyValueError::new_err("feature count mismatch"));
        }
        let flat_p = m.predict_proba_batch(&flat, d);
        let n = flat.len() / d;
        let nc = flat_p.len().checked_div(n).unwrap_or(0);
        PyArray1::from_vec(py, flat_p)
            .reshape([n, nc])
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn shap_values<'py>(&self, py: Python<'py>, x: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let m = self.model.as_ref().ok_or_else(|| PyValueError::new_err("model is not fitted"))?;
        let (flat, d) = extract_x(py, x)?;
        if d != self.n_features {
            return Err(PyValueError::new_err("feature count mismatch"));
        }
        let flat_s = m.predict_contribs_batch(&flat, d);
        let n = flat.len() / d;
        let stride = flat_s.len().checked_div(n).unwrap_or(0);
        PyArray1::from_vec(py, flat_s)
            .reshape([n, stride])
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn save(&self) -> PyResult<String> {
        let m = self.model.as_ref().ok_or_else(|| PyValueError::new_err("model is not fitted"))?;
        Ok(m.save())
    }

    fn to_xgboost_json(&self) -> PyResult<String> {
        let m = self.model.as_ref().ok_or_else(|| PyValueError::new_err("model is not fitted"))?;
        Ok(m.export_xgboost_json())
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
