//! tl-boost: градиентный бустинг на деревьях решений (как XGBoost / LightGBM / CatBoost,
//! только маленький и свой).
//!
//! Модель — сумма деревьев: каждое следующее дерево исправляет ошибку суммы предыдущих.
//! Для каждого примера берутся градиент g и вторая производная h функции потерь по текущему
//! предсказанию; дерево ищет разбиения, где сумма (g, h) делится выгоднее всего:
//!
//! ```text
//! выигрыш = G_L² / (H_L + λ) + G_R² / (H_R + λ) − G² / (H + λ),   лист = −G / (H + λ)
//! ```
//!
//! Признаки заранее раскладываются по корзинам (до 64 значений-порогов на признак), поэтому
//! поиск разбиения — проход по гистограмме корзин, а не по всем значениям. Гистограмма всех
//! признаков узла строится одним проходом по его строкам (большие узлы — в несколько потоков),
//! а у одного из двух детей она получается вычитанием: родитель − меньший ребёнок (как
//! в LightGBM). Градиенты LambdaRank и предсказания тоже считаются по потокам; суммы потоков
//! складываются в одном порядке, так что результат не зависит от расписания.
//!
//! Цели:
//! - [`Objective::Logistic`] — да/нет (метка 0 или 1), предсказание — логит;
//! - [`Objective::LambdaRank`] — порядок внутри групп (например, фрагменты на один запрос):
//!   градиент пары «более нужный ниже менее нужного» взвешивается тем, насколько
//!   перестановка этой пары изменила бы NDCG (Burges, 2010, «From RankNet to LambdaRank
//!   to LambdaMART»).

use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objective {
    Logistic,
    LambdaRank,
    Regression,
}

/// Обучающие данные: `x` — n строк по `d` признаков подряд, `y` — метки,
/// `groups` — размеры групп подряд идущих строк (нужны для LambdaRank).
pub struct Dataset {
    pub x: Vec<f32>,
    pub d: usize,
    pub y: Vec<f32>,
    pub groups: Vec<usize>,
}

impl Dataset {
    pub fn n(&self) -> usize {
        self.y.len()
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.x[i * self.d..(i + 1) * self.d]
    }
}

#[derive(Clone, Debug)]
pub struct Params {
    pub trees: usize,
    pub depth: usize,
    pub learning_rate: f32,
    /// L2-регуляризация листа (λ в формулах выше).
    pub lambda: f32,
    /// L1-регуляризация листа (α: soft-thresholding на сумме градиентов).
    pub alpha: f32,
    /// Минимальный выигрыш разбиения (γ), ниже которого сплит не делается.
    pub min_split_gain: f32,
    /// Минимальная сумма h в каждой половине разбиения: не дробить на почти пустые листья.
    pub min_child_hessian: f32,
    pub bins: usize,
    /// Доля строк (у LambdaRank — групп) на каждое дерево; 1 — все.
    pub subsample: f32,
    /// Доля признаков, среди которых ищется разбиение у каждого дерева; 1 — все.
    pub colsample: f32,
    /// GOSS: доля строк (или групп) с наибольшим |g|, оставляемых целиком (1.0 — выключен).
    pub goss_top: f32,
    /// GOSS: доля остальных строк (или групп), домножаемых на (1 - goss_top) / goss_other.
    pub goss_other: f32,
    /// Затравка для выбора строк и признаков.
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            trees: 200,
            depth: 5,
            learning_rate: 0.1,
            lambda: 1.0,
            alpha: 0.0,
            min_split_gain: 0.0,
            min_child_hessian: 1.0,
            bins: 64,
            subsample: 1.0,
            colsample: 1.0,
            goss_top: 1.0,
            goss_other: 1.0,
            seed: 1,
        }
    }
}

#[derive(Clone, Debug)]
enum Node {
    /// x[feature] <= threshold (или NaN при default_left) → left, иначе right.
    Split { feature: usize, threshold: f32, left: usize, right: usize, default_left: bool },
    Leaf(f32),
}

#[derive(Clone, Debug)]
struct Tree {
    nodes: Vec<Node>,
}

impl Tree {
    fn predict(&self, row: &[f32]) -> f32 {
        let mut i = 0;
        loop {
            match self.nodes[i] {
                Node::Leaf(v) => return v,
                Node::Split { feature, threshold, left, right, default_left } => {
                    let v = row[feature];
                    let go_left = if v.is_nan() { default_left } else { v <= threshold };
                    i = if go_left { left } else { right };
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct Model {
    pub objective: Objective,
    pub feature_names: Vec<String>,
    base: f32,
    trees: Vec<Tree>,
    /// Суммарный выигрыш разбиений по каждому признаку — его «важность».
    pub gain: Vec<f64>,
}

impl Model {
    /// Сырое предсказание: логит для Logistic, оценка для LambdaRank.
    pub fn predict(&self, row: &[f32]) -> f32 {
        self.base + self.trees.iter().map(|t| t.predict(row)).sum::<f32>()
    }

    /// Вероятность для Logistic.
    pub fn probability(&self, row: &[f32]) -> f32 {
        sigmoid(self.predict(row))
    }

    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// Та же модель из первых `k` деревьев: число деревьев можно подобрать после одного обучения.
    pub fn truncated(&self, k: usize) -> Model {
        let mut m = self.clone();
        m.trees.truncate(k);
        m
    }

    /// Признаки по убыванию важности: (имя, доля суммарного выигрыша).
    pub fn importance(&self) -> Vec<(String, f64)> {
        let total: f64 = self.gain.iter().sum::<f64>().max(1e-12);
        let mut v: Vec<(String, f64)> =
            self.feature_names.iter().zip(&self.gain).map(|(n, g)| (n.clone(), g / total)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    pub fn save(&self) -> String {
        let mut s = String::from("tl-boost 1\n");
        let obj = match self.objective {
            Objective::Logistic => "logistic",
            Objective::LambdaRank => "lambdarank",
            Objective::Regression => "regression",
        };
        writeln!(s, "objective {obj}").unwrap();
        writeln!(s, "features {}", self.feature_names.join("\t")).unwrap();
        writeln!(s, "gain {}", self.gain.iter().map(|g| g.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
        writeln!(s, "base {}", self.base).unwrap();
        for t in &self.trees {
            let nodes: Vec<String> = t
                .nodes
                .iter()
                .map(|n| match n {
                    Node::Leaf(v) => format!("L{v}"),
                    Node::Split { feature, threshold, left, right, default_left } => {
                        format!("S{feature},{threshold},{left},{right},{}", *default_left as u8)
                    }
                })
                .collect();
            writeln!(s, "tree {}", nodes.join(" ")).unwrap();
        }
        s
    }

    pub fn load(text: &str) -> Result<Model, String> {
        let mut lines = text.lines();
        if lines.next() != Some("tl-boost 1") {
            return Err("not a tl-boost model".into());
        }
        let mut field = |name: &str| -> Result<String, String> {
            let l = lines.next().ok_or(format!("missing {name}"))?;
            l.strip_prefix(&format!("{name} ")).or_else(|| (l == name).then_some("")).map(String::from).ok_or(format!("expected {name}"))
        };
        let objective = match field("objective")?.as_str() {
            "logistic" => Objective::Logistic,
            "lambdarank" => Objective::LambdaRank,
            "regression" => Objective::Regression,
            o => return Err(format!("unknown objective {o}")),
        };
        let feature_names: Vec<String> = field("features")?.split('\t').filter(|s| !s.is_empty()).map(String::from).collect();
        let gain = field("gain")?.split_whitespace().map(|g| g.parse().map_err(|_| "bad gain")).collect::<Result<_, _>>()?;
        let base = field("base")?.parse().map_err(|_| "bad base")?;
        let bad = |l: &str| format!("bad node in {l}");
        let mut trees = Vec::new();
        for l in lines.filter(|l| !l.is_empty()) {
            let body = l.strip_prefix("tree ").ok_or_else(|| bad(l))?;
            let mut nodes = Vec::new();
            for tok in body.split_whitespace() {
                nodes.push(if let Some(v) = tok.strip_prefix('L') {
                    Node::Leaf(v.parse().map_err(|_| bad(l))?)
                } else {
                    let p: Vec<&str> = tok.strip_prefix('S').ok_or_else(|| bad(l))?.split(',').collect();
                    if p.len() != 4 && p.len() != 5 {
                        return Err(bad(l));
                    }
                    Node::Split {
                        feature: p[0].parse().map_err(|_| bad(l))?,
                        threshold: p[1].parse().map_err(|_| bad(l))?,
                        left: p[2].parse().map_err(|_| bad(l))?,
                        right: p[3].parse().map_err(|_| bad(l))?,
                        default_left: p.get(4).is_none_or(|&v| v != "0"),
                    }
                });
            }
            trees.push(Tree { nodes });
        }
        Ok(Model { objective, feature_names, base, trees, gain })
    }
}

/// Сколько потоков брать (не больше 8: дальше упираемся в память).
fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)
}

struct PoolState {
    gen: usize,
    active: usize,
    used: usize,
    stop: bool,
    job: Option<&'static (dyn Fn(usize) + Sync)>,
}

/// Постоянный пул потоков на время одного `train()`, чтобы не создавать OS-потоки на каждом узле.
struct ThreadPool {
    shared: std::sync::Arc<(std::sync::Mutex<PoolState>, std::sync::Condvar, std::sync::Condvar)>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl ThreadPool {
    fn new(n_threads: usize) -> Self {
        let state = PoolState { gen: 0, active: 0, used: 0, stop: false, job: None };
        let shared = std::sync::Arc::new((
            std::sync::Mutex::new(state),
            std::sync::Condvar::new(),
            std::sync::Condvar::new(),
        ));
        let n_workers = n_threads.saturating_sub(1);
        let mut workers = Vec::with_capacity(n_workers);
        for wid in 1..=n_workers {
            let sh = std::sync::Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                let (lock, cv_work, cv_done) = &*sh;
                let mut seen_gen = 0usize;
                loop {
                    let func = {
                        let mut st = lock.lock().unwrap();
                        while !st.stop && st.gen == seen_gen {
                            st = cv_work.wait(st).unwrap();
                        }
                        if st.stop {
                            return;
                        }
                        seen_gen = st.gen;
                        if wid < st.used { st.job } else { None }
                    };
                    if let Some(f) = func {
                        f(wid);
                        let mut st = lock.lock().unwrap();
                        st.active -= 1;
                        if st.active == 0 {
                            cv_done.notify_one();
                        }
                    }
                }
            }));
        }
        ThreadPool { shared, workers }
    }

    fn run<F: Fn(usize) + Sync>(&self, n_threads: usize, f: &F) {
        let used = n_threads.min(self.workers.len() + 1).max(1);
        if used <= 1 {
            f(0);
            return;
        }
        let dyn_f: &(dyn Fn(usize) + Sync) = f;
        // SAFETY: главный поток ждёт завершения всех воркеров (`st.active == 0`) и обнуляет `st.job`
        // до выхода из `run`, поэтому ссылка `dyn_f` гарантированно валидна всё время работы воркеров.
        let static_f: &'static (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(dyn_f) };
        let (lock, cv_work, cv_done) = &*self.shared;
        {
            let mut st = lock.lock().unwrap();
            st.job = Some(static_f);
            st.used = used;
            st.active = used - 1;
            st.gen += 1;
            cv_work.notify_all();
        }
        f(0);
        let mut st = lock.lock().unwrap();
        while st.active > 0 {
            st = cv_done.wait(st).unwrap();
        }
        st.job = None;
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        let (lock, cv_work, _) = &*self.shared;
        {
            let mut st = lock.lock().unwrap();
            st.stop = true;
            cv_work.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// xorshift64*: случайные числа для выбора строк и признаков, воспроизводимые по затравке.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// Равномерно в [0, 1).
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Пороги корзин признака: значения ≤ edges[0] — корзина 0, и т. д.; последняя обычная — все
/// конечные значения выше, а `edges.len() + 1` зарезервирована под `NaN`.
fn bin_edges(values: &mut Vec<f32>, bins: usize) -> Vec<f32> {
    values.retain(|v| !v.is_nan());
    values.sort_by(f32::total_cmp);
    values.dedup();
    if values.len() <= 1 {
        return Vec::new();
    }
    if values.len() <= bins {
        return values.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    }
    let mut edges: Vec<f32> = (1..bins).map(|i| values[i * values.len() / bins]).collect();
    edges.dedup();
    edges
}

fn bin_of(edges: &[f32], v: f32) -> u8 {
    if v.is_nan() {
        (edges.len() + 1) as u8
    } else {
        edges.partition_point(|&e| e < v) as u8
    }
}

/// Предвычисленные таблицы для LambdaRank (зависят только от y и groups).
struct RankTables {
    gains: Vec<f32>,
    discs: Vec<f32>,
    meta: Vec<(f32, f32)>, // (idcg, lowest) на каждую группу
}

impl RankTables {
    fn new(y: &[f32], groups: &[usize]) -> Self {
        let gains: Vec<f32> = y.iter().map(|&v| 2f32.powf(v) - 1.0).collect();
        let max_len = groups.iter().copied().max().unwrap_or(0);
        let discs: Vec<f32> = (0..max_len).map(|r| 1.0 / ((r + 2) as f32).log2()).collect();
        let mut meta = Vec::with_capacity(groups.len());
        let mut ideal = Vec::with_capacity(max_len);
        let mut start = 0;
        for &len in groups {
            let l = &y[start..start + len];
            ideal.clear();
            ideal.extend_from_slice(l);
            ideal.sort_by(|a: &f32, b| b.total_cmp(a));
            let idcg: f32 = ideal.iter().enumerate().map(|(r, &v)| (2f32.powf(v) - 1.0) * discs[r]).sum();
            let lowest = if len > 0 { ideal[len - 1] } else { 0.0 };
            meta.push((idcg, lowest));
            start += len;
        }
        RankTables { gains, discs, meta }
    }
}

/// Градиенты LambdaRank по потокам: группы делятся на куски подряд, у каждого куска — свой
/// отрезок g и h.
fn lambdarank_grads(pool: &ThreadPool, scores: &[f32], y: &[f32], groups: &[usize], rt: &RankTables, g: &mut [f32], h: &mut [f32]) {
    let t = threads().min(groups.len() / 256).max(1);
    if t == 1 {
        return lambdarank_part(scores, y, groups, &rt.gains, &rt.discs, &rt.meta, g, h);
    }
    let per = groups.len().div_ceil(t);
    let mut chunks = Vec::with_capacity(t);
    let (mut g_rem, mut h_rem, mut row, mut g0) = (g, h, 0usize, 0usize);
    for part in groups.chunks(per) {
        let rows: usize = part.iter().sum();
        let (gp, gr) = std::mem::take(&mut g_rem).split_at_mut(rows);
        let (hp, hr) = std::mem::take(&mut h_rem).split_at_mut(rows);
        chunks.push(std::sync::Mutex::new((part, row, g0, rows, gp, hp)));
        (g_rem, h_rem, row, g0) = (gr, hr, row + rows, g0 + part.len());
    }
    pool.run(chunks.len(), &|wid| {
        let mut guard = chunks[wid].lock().unwrap();
        let (part, row, g0, rows, gp, hp) = &mut *guard;
        let (s, l) = (&scores[*row..*row + *rows], &y[*row..*row + *rows]);
        let gains_p = &rt.gains[*row..*row + *rows];
        let meta_p = &rt.meta[*g0..*g0 + part.len()];
        lambdarank_part(s, l, part, gains_p, &rt.discs, meta_p, gp, hp);
    });
}

/// Градиенты LambdaRank (со знаком «плюс — предсказание надо уменьшить», как у Logistic).
#[allow(clippy::too_many_arguments)]
fn lambdarank_part(
    scores: &[f32],
    y: &[f32],
    groups: &[usize],
    gains_all: &[f32],
    disc_table: &[f32],
    meta: &[(f32, f32)],
    g: &mut [f32],
    h: &mut [f32],
) {
    // буферы на все группы куска: группы маленькие, выделять память на каждую дороже счёта
    let (mut order, mut discs) = (Vec::new(), Vec::new());
    let mut start = 0;
    for (&len, &(idcg, lowest)) in groups.iter().zip(meta.iter()) {
        if idcg > 0.0 {
            let (s, l) = (&scores[start..start + len], &y[start..start + len]);
            let gains = &gains_all[start..start + len];
            // место каждого примера в текущем порядке по убыванию оценки -> его скидка
            order.clear();
            order.extend(0..len);
            order.sort_by(|&a: &usize, &b| s[b].total_cmp(&s[a]));
            discs.clear();
            discs.resize(len, 0.0);
            for (r, &i) in order.iter().enumerate() {
                discs[i] = disc_table[r];
            }
            for i in 0..len {
                // у примера с наименьшей меткой нет пар, где он нужнее
                if l[i] <= lowest {
                    continue;
                }
                for j in 0..len {
                    if l[i] <= l[j] {
                        continue;
                    }
                    // i нужнее j: хотим s_i > s_j
                    let delta = ((gains[i] - gains[j]) * (discs[i] - discs[j])).abs() / idcg;
                    let rho = sigmoid(-(s[i] - s[j]));
                    g[start + i] -= rho * delta;
                    g[start + j] += rho * delta;
                    let w = (rho * (1.0 - rho) * delta).max(1e-6);
                    h[start + i] += w;
                    h[start + j] += w;
                }
            }
        }
        start += len;
    }
}

/// Обучает модель. `feature_names` — для важности и сохранения.
pub fn train(data: &Dataset, objective: Objective, params: &Params, feature_names: &[&str]) -> Model {
    train_inner(data, None, objective, params, feature_names, 0)
}

/// Обучает модель с ранней остановкой (`patience` деревьев без улучшения на `val`).
pub fn train_with_early_stopping(
    data: &Dataset,
    val: &Dataset,
    objective: Objective,
    params: &Params,
    feature_names: &[&str],
    patience: usize,
) -> Model {
    train_inner(data, Some(val), objective, params, feature_names, patience.max(1))
}

fn eval_loss(objective: Objective, val: &Dataset, pred: &[f32]) -> f32 {
    match objective {
        Objective::Logistic => {
            let eps = 1e-7f32;
            let sum: f32 = val
                .y
                .iter()
                .zip(pred.iter())
                .map(|(&y, &s)| {
                    let p = sigmoid(s);
                    -(y * (p + eps).ln() + (1.0 - y) * (1.0 - p + eps).ln())
                })
                .sum();
            sum / val.n().max(1) as f32
        }
        Objective::Regression => {
            let sum: f32 = val.y.iter().zip(pred.iter()).map(|(&y, &p)| (p - y).powi(2)).sum();
            sum / val.n().max(1) as f32
        }
        Objective::LambdaRank => -ndcg_at(pred, &val.y, &val.groups, 3),
    }
}

fn train_inner(
    data: &Dataset,
    val: Option<&Dataset>,
    objective: Objective,
    params: &Params,
    feature_names: &[&str],
    patience: usize,
) -> Model {
    let (n, d) = (data.n(), data.d);
    assert_eq!(data.x.len(), n * d, "x must hold n × d values");
    assert_eq!(feature_names.len(), d, "one name per feature");
    if objective == Objective::LambdaRank {
        assert_eq!(data.groups.iter().sum::<usize>(), n, "group sizes must add up to n");
    }

    // корзины: x_bin[i * d + f] — номер корзины признака f у примера i (последняя корзина — NaN)
    let max_bins = params.bins.min(254);
    let edges: Vec<Vec<f32>> = if d >= 4 && n >= 4096 {
        let mut out: Vec<Option<Vec<f32>>> = vec![None; d];
        let t = threads().min(d);
        let chunk = d.div_ceil(t);
        std::thread::scope(|sc| {
            let mut f0 = 0;
            for slot in out.chunks_mut(chunk) {
                let count = slot.len();
                let start_f = f0;
                f0 += count;
                sc.spawn(move || {
                    for (k, dst) in slot.iter_mut().enumerate() {
                        let f = start_f + k;
                        let mut col: Vec<f32> = (0..n).map(|i| data.x[i * d + f]).collect();
                        *dst = Some(bin_edges(&mut col, max_bins));
                    }
                });
            }
        });
        out.into_iter().map(|e| e.unwrap()).collect()
    } else {
        (0..d)
            .map(|f| bin_edges(&mut (0..n).map(|i| data.x[i * d + f]).collect(), max_bins))
            .collect()
    };
    let mut x_bin = vec![0u8; n * d];
    if n >= 8192 {
        let t = threads();
        let rows_per = n.div_ceil(t);
        std::thread::scope(|sc| {
            for (c_idx, chunk) in x_bin.chunks_mut(rows_per * d).enumerate() {
                let row0 = c_idx * rows_per;
                let x_slice = &data.x[row0 * d..row0 * d + chunk.len()];
                let edges_ref = &edges;
                sc.spawn(move || {
                    for (k, dst) in chunk.iter_mut().enumerate() {
                        *dst = bin_of(&edges_ref[k % d], x_slice[k]);
                    }
                });
            }
        });
    } else {
        for (k, dst) in x_bin.iter_mut().enumerate() {
            *dst = bin_of(&edges[k % d], data.x[k]);
        }
    }
    // то же по столбцам: разбиение узла читает один признак у его строк
    let mut x_col = vec![0u8; n * d];
    if d >= 4 && n >= 8192 {
        let t = threads().min(d);
        let f_per = d.div_ceil(t);
        std::thread::scope(|sc| {
            let x_bin_ref = &x_bin;
            for (c_idx, chunk) in x_col.chunks_mut(f_per * n).enumerate() {
                let f0 = c_idx * f_per;
                sc.spawn(move || {
                    for (df, col_dst) in chunk.chunks_mut(n).enumerate() {
                        let f = f0 + df;
                        for (i, dst) in col_dst.iter_mut().enumerate() {
                            *dst = x_bin_ref[i * d + f];
                        }
                    }
                });
            }
        });
    } else {
        for (k, dst) in x_col.iter_mut().enumerate() {
            *dst = x_bin[(k % n) * d + k / n];
        }
    }
    let n_bins: Vec<usize> = edges.iter().map(|e| e.len() + 2).collect();
    let bins = Bins::new(&n_bins);

    let base = match objective {
        Objective::Logistic => {
            let p = (data.y.iter().sum::<f32>() / n.max(1) as f32).clamp(1e-4, 1.0 - 1e-4);
            (p / (1.0 - p)).ln()
        }
        Objective::LambdaRank => 0.0,
        Objective::Regression => data.y.iter().sum::<f32>() / n.max(1) as f32,
    };
    let mut pred = vec![base; n];
    let (mut g, mut h) = (vec![0f32; n], vec![0f32; n]);
    let mut trees = Vec::with_capacity(params.trees);
    let mut gain_by_feature = vec![0f64; d];
    let mut rng = Rng::new(params.seed);
    // начало каждой группы: подвыборка у LambdaRank — целыми группами (пары — внутри групп)
    let units: Vec<(usize, usize)> = match objective {
        Objective::LambdaRank => data.groups.iter().scan(0, |s, &len| { *s += len; Some((*s - len, *s)) }).collect(),
        Objective::Logistic | Objective::Regression => (0..n).map(|i| (i, i + 1)).collect(),
    };
    let mut in_sample = vec![true; n];
    let use_goss = params.goss_top < 1.0 && params.goss_other > 0.0 && units.len() >= 16;
    let mut unit_order: Vec<usize> = (0..units.len()).collect();
    let mut unit_scores: Vec<f32> = vec![0.0; units.len()];
    let rank_tables = (objective == Objective::LambdaRank).then(|| RankTables::new(&data.y, &data.groups));
    let pool = ThreadPool::new(threads());
    let mut val_pred = val.map(|v| vec![base; v.n()]);
    let mut best_loss = f32::INFINITY;
    let mut best_trees = 0usize;
    let mut stale = 0usize;

    for _ in 0..params.trees {
        match objective {
            Objective::Logistic => {
                for i in 0..n {
                    let p = sigmoid(pred[i]);
                    g[i] = p - data.y[i];
                    h[i] = (p * (1.0 - p)).max(1e-6);
                }
            }
            Objective::LambdaRank => {
                g.fill(0.0);
                h.fill(0.0);
                lambdarank_grads(&pool, &pred, &data.y, &data.groups, rank_tables.as_ref().unwrap(), &mut g, &mut h);
            }
            Objective::Regression => {
                for i in 0..n {
                    g[i] = pred[i] - data.y[i];
                    h[i] = 1.0;
                }
            }
        }
        let rows: Vec<u32> = if use_goss {
            in_sample.fill(false);
            let top_k = ((units.len() as f32 * params.goss_top).round() as usize).clamp(1, units.len() - 1);
            let other_rate = params.goss_other.clamp(1e-4, 1.0);
            let weight = (1.0 - params.goss_top) / other_rate;
            for (u, &(a, b)) in units.iter().enumerate() {
                unit_scores[u] = g[a..b].iter().map(|v| v.abs()).sum();
            }
            unit_order.select_nth_unstable_by(top_k - 1, |&u1, &u2| unit_scores[u2].total_cmp(&unit_scores[u1]));
            let mut rows = Vec::with_capacity(n);
            for &u in &unit_order[..top_k] {
                let (a, b) = units[u];
                in_sample[a..b].fill(true);
                rows.extend(a as u32..b as u32);
            }
            for &u in &unit_order[top_k..] {
                if rng.next() < other_rate {
                    let (a, b) = units[u];
                    in_sample[a..b].fill(true);
                    for i in a..b {
                        g[i] *= weight;
                        h[i] *= weight;
                    }
                    rows.extend(a as u32..b as u32);
                }
            }
            rows
        } else if params.subsample < 1.0 {
            let mut rows = Vec::new();
            for &(a, b) in &units {
                let take = rng.next() < params.subsample;
                in_sample[a..b].fill(take);
                if take {
                    rows.extend(a as u32..b as u32);
                }
            }
            rows
        } else {
            (0..n as u32).collect()
        };
        let mut features: Vec<bool> = (0..d).map(|_| params.colsample >= 1.0 || rng.next() < params.colsample).collect();
        if !features.contains(&true) {
            features[(rng.next() * d as f32) as usize % d.max(1)] = true;
        }
        let cols = Columns { x_bin: &x_bin, x_col: &x_col, d, bins: &bins, edges: &edges };
        let tree = grow(&pool, &cols, &g, &h, params, rows, &features, &mut gain_by_feature, &mut pred);
        // строки вне подвыборки — обычным проходом по дереву (для больших данных — параллельно)
        if use_goss || params.subsample < 1.0 {
            if n >= 8192 {
                let t = threads();
                let chunk = n.div_ceil(t);
                std::thread::scope(|sc| {
                    for (c_idx, pred_chunk) in pred.chunks_mut(chunk).enumerate() {
                        let row0 = c_idx * chunk;
                        let in_slice = &in_sample[row0..row0 + pred_chunk.len()];
                        let x_slice = &data.x[row0 * d..(row0 + pred_chunk.len()) * d];
                        let tree_ref = &tree;
                        sc.spawn(move || {
                            for (k, p_dst) in pred_chunk.iter_mut().enumerate() {
                                if !in_slice[k] {
                                    *p_dst += tree_ref.predict(&x_slice[k * d..(k + 1) * d]);
                                }
                            }
                        });
                    }
                });
            } else {
                for i in (0..n).filter(|&i| !in_sample[i]) {
                    pred[i] += tree.predict(data.row(i));
                }
            }
        }
        trees.push(tree);
        if let (Some(vdata), Some(vp)) = (val, val_pred.as_mut()) {
            let last_tree = trees.last().unwrap();
            for (i, p_dst) in vp.iter_mut().enumerate() {
                *p_dst += last_tree.predict(vdata.row(i));
            }
            let loss = eval_loss(objective, vdata, vp);
            if loss < best_loss - 1e-6 {
                best_loss = loss;
                best_trees = trees.len();
                stale = 0;
            } else {
                stale += 1;
                if stale >= patience {
                    trees.truncate(best_trees.max(1));
                    break;
                }
            }
        }
    }
    if val.is_some() && best_trees > 0 && trees.len() > best_trees {
        trees.truncate(best_trees);
    }
    Model {
        objective,
        feature_names: feature_names.iter().map(|s| s.to_string()).collect(),
        base,
        trees,
        gain: gain_by_feature,
    }
}

/// Где в общей гистограмме узла начинаются корзины каждого признака.
struct Bins {
    n_bins: Vec<usize>,
    offset: Vec<usize>,
    total: usize,
}

impl Bins {
    fn new(n_bins: &[usize]) -> Bins {
        let mut offset = Vec::with_capacity(n_bins.len());
        let mut total = 0;
        for &b in n_bins {
            offset.push(total);
            total += b;
        }
        Bins { n_bins: n_bins.to_vec(), offset, total }
    }
}

/// Гистограмма (Σg, Σh) по корзинам всех признаков по строкам `rows` (строка x_bin лежит подряд).
fn histogram_into(x_bin: &[u8], d: usize, bins: &Bins, g: &[f32], h: &[f32], rows: &[u32], hist: &mut [(f64, f64)]) {
    let offsets = &bins.offset;
    for &i in rows {
        let i = i as usize;
        let (gi, hi) = (g[i] as f64, h[i] as f64);
        let row_bins = &x_bin[i * d..(i + 1) * d];
        for (&off, &b) in offsets.iter().zip(row_bins.iter()) {
            let c = &mut hist[off + b as usize];
            c.0 += gi;
            c.1 += hi;
        }
    }
}

fn histogram(x_bin: &[u8], d: usize, bins: &Bins, g: &[f32], h: &[f32], rows: &[u32]) -> Vec<(f64, f64)> {
    let mut hist = vec![(0f64, 0f64); bins.total];
    histogram_into(x_bin, d, bins, g, h, rows, &mut hist);
    hist
}

type Hist = Vec<(f64, f64)>;

/// Гистограммы нескольких узлов сразу: строки всех узлов режутся на куски, каждый поток
/// накапливает свой локальный буфер на узел без пересоздания OS-потоков.
fn histograms(pool: &ThreadPool, c: &Columns, g: &[f32], h: &[f32], jobs: &[&[u32]]) -> Vec<Hist> {
    let total: usize = jobs.iter().map(|j| j.len()).sum();
    let t = threads().min(total / 2048).max(1);
    if t == 1 {
        return jobs.iter().map(|j| histogram(c.x_bin, c.d, c.bins, g, h, j)).collect();
    }
    let piece = (total / (t * 4)).max(1024);
    let tasks: Vec<(usize, &[u32])> =
        jobs.iter().enumerate().flat_map(|(k, j)| j.chunks(piece).map(move |p| (k, p))).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let partials: Vec<std::sync::Mutex<Vec<Hist>>> =
        (0..t).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    pool.run(t, &|wid| {
        let mut local: Vec<Vec<(f64, f64)>> = Vec::new();
        loop {
            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(&(job, rows)) = tasks.get(k) else { break };
            if local.is_empty() {
                local = (0..jobs.len()).map(|_| vec![(0.0, 0.0); c.bins.total]).collect();
            }
            histogram_into(c.x_bin, c.d, c.bins, g, h, rows, &mut local[job]);
        }
        *partials[wid].lock().unwrap() = local;
    });
    let mut out: Vec<Vec<(f64, f64)>> = (0..jobs.len()).map(|_| vec![(0.0, 0.0); c.bins.total]).collect();
    for slot in partials {
        let local = slot.into_inner().unwrap();
        for (dst, src) in out.iter_mut().zip(local) {
            for (o, v) in dst.iter_mut().zip(src) {
                o.0 += v.0;
                o.1 += v.1;
            }
        }
    }
    out
}

/// Корзины примеров по строкам (для гистограмм) и по столбцам (для разбиения узла).
struct Columns<'a> {
    x_bin: &'a [u8],
    x_col: &'a [u8],
    d: usize,
    bins: &'a Bins,
    edges: &'a [Vec<f32>],
}

/// Одно дерево по уровням: у каждого узла — свой отрезок общего списка строк и гистограмма
/// (g, h) по корзинам. Гистограмму строим только меньшему ребёнку, у большего она — родитель
/// минус меньший. Значение листа сразу прибавляется к `pred` его строк.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn grow(
    pool: &ThreadPool,
    c: &Columns,
    g: &[f32],
    h: &[f32],
    p: &Params,
    mut rows: Vec<u32>,
    features: &[bool],
    gain_by_feature: &mut [f64],
    pred: &mut [f32],
) -> Tree {
    let (bins, n, len) = (c.bins, g.len(), rows.len());
    let leaf = |gs: f64, hs: f64| (-soft_thresh(gs, p.alpha as f64) / (hs + p.lambda as f64)) as f32 * p.learning_rate;
    let mut nodes = vec![Node::Leaf(0.0)];
    let mut spare = vec![0u32; len];
    let root = histograms(pool, c, g, h, &[&rows]).pop().expect("one job");
    let add = |pred: &mut [f32], rows: &[u32], v: f32| rows.iter().for_each(|&i| pred[i as usize] += v);
    // (номер узла, отрезок rows, гистограмма)
    let mut frontier: Vec<(usize, usize, usize, Vec<(f64, f64)>)> = vec![(0, 0, len, root)];
    for level in 0..p.depth {
        let last = level + 1 == p.depth;
        // (левый, правый, a, m, b, гистограмма родителя, меньший ли левый)
        let mut split = Vec::new();
        for (node, a, b, hist) in frontier {
            let (gt, ht) = totals(bins, &hist);
            let Some((f, bin, default_left, gain)) = best_split(bins, &hist, gt, ht, p, features) else {
                let v = leaf(gt, ht);
                nodes[node] = Node::Leaf(v);
                add(pred, &rows[a..b], v);
                continue;
            };
            gain_by_feature[f] += gain;
            // устойчивое разбиение отрезка: левые — в начало rows, правые — через spare
            let col = &c.x_col[f * n..(f + 1) * n];
            let nan_bin = bins.n_bins[f] - 1;
            let (mut m, mut k) = (a, 0);
            for t in a..b {
                let i = rows[t];
                let cb = col[i as usize] as usize;
                let go_left = if cb == nan_bin { default_left } else { cb <= bin };
                if go_left {
                    rows[m] = i;
                    m += 1;
                } else {
                    spare[k] = i;
                    k += 1;
                }
            }
            rows[m..b].copy_from_slice(&spare[..k]);
            // суммы детей — из гистограммы родителя по признаку разбиения
            let row = &hist[bins.offset[f]..bins.offset[f] + bins.n_bins[f]];
            let (mut gl, mut hl) = row[..=bin].iter().fold((0.0, 0.0), |(a, b), c| (a + c.0, b + c.1));
            if default_left {
                gl += row[nan_bin].0;
                hl += row[nan_bin].1;
            }
            let (li, ri) = (nodes.len(), nodes.len() + 1);
            let (vl, vr) = (leaf(gl, hl), leaf(gt - gl, ht - hl));
            nodes.push(Node::Leaf(vl));
            nodes.push(Node::Leaf(vr));
            nodes[node] = Node::Split { feature: f, threshold: c.edges[f][bin], left: li, right: ri, default_left };
            if last {
                add(pred, &rows[a..m], vl);
                add(pred, &rows[m..b], vr);
                continue;
            }
            split.push((li, ri, a, m, b, hist, m - a <= b - m));
        }
        let small: Vec<&[u32]> =
            split.iter().map(|&(_, _, a, m, b, _, left)| if left { &rows[a..m] } else { &rows[m..b] }).collect();
        let small = histograms(pool, c, g, h, &small);
        frontier = Vec::new();
        for ((li, ri, a, m, b, hist, left), hs) in split.into_iter().zip(small) {
            let hb: Vec<(f64, f64)> = hist.iter().zip(&hs).map(|(a, b)| (a.0 - b.0, a.1 - b.1)).collect();
            let (hl_, hr_) = if left { (hs, hb) } else { (hb, hs) };
            frontier.push((li, a, m, hl_));
            frontier.push((ri, m, b, hr_));
        }
    }
    // глубина 0: один лист без разбиений
    for (node, a, b, hist) in frontier {
        let (gt, ht) = totals(bins, &hist);
        let v = leaf(gt, ht);
        nodes[node] = Node::Leaf(v);
        add(pred, &rows[a..b], v);
    }
    Tree { nodes }
}

/// Σg и Σh узла — по корзинам первого признака (каждая строка лежит ровно в одной).
fn totals(bins: &Bins, hist: &[(f64, f64)]) -> (f64, f64) {
    hist[..bins.n_bins[0]].iter().fold((0.0, 0.0), |(a, b), c| (a + c.0, b + c.1))
}

#[inline]
fn soft_thresh(g: f64, alpha: f64) -> f64 {
    if alpha <= 0.0 {
        g
    } else if g > alpha {
        g - alpha
    } else if g < -alpha {
        g + alpha
    } else {
        0.0
    }
}

/// Лучшее разбиение узла по его гистограмме: (признак, последняя корзина левой части, default_left, выигрыш).
fn best_split(
    bins: &Bins,
    hist: &[(f64, f64)],
    gt: f64,
    ht: f64,
    p: &Params,
    features: &[bool],
) -> Option<(usize, usize, bool, f64)> {
    let (lambda, alpha, gamma) = (p.lambda as f64, p.alpha as f64, p.min_split_gain as f64);
    let min_h = p.min_child_hessian as f64;
    let gt_s = soft_thresh(gt, alpha);
    let parent = gt_s * gt_s / (ht + lambda);
    let mut best: Option<(usize, usize, bool, f64)> = None;
    for f in 0..bins.n_bins.len() {
        let nb = bins.n_bins[f];
        // nb - 1 — корзина NaN, поэтому для сплита нужно минимум 2 обычных корзины (nb >= 3)
        if nb < 3 || !features[f] {
            continue;
        }
        let row = &hist[bins.offset[f]..bins.offset[f] + nb];
        let (nan_g, nan_h) = row[nb - 1];
        let (mut gl_base, mut hl_base) = (0f64, 0f64);
        for (bin, &(bg, bh)) in row.iter().enumerate().take(nb - 2) {
            gl_base += bg;
            hl_base += bh;
            // Проверяем NaN -> лево (и если NaN есть в узле, также NaN -> право)
            let dirs: &[bool] = if nan_h > 0.0 { &[true, false] } else { &[true] };
            for &def_left in dirs {
                let (gl, hl) = if def_left { (gl_base + nan_g, hl_base + nan_h) } else { (gl_base, hl_base) };
                let (gr, hr) = (gt - gl, ht - hl);
                if hl < min_h || hr < min_h {
                    continue;
                }
                let (gls, grs) = (soft_thresh(gl, alpha), soft_thresh(gr, alpha));
                let gain = gls * gls / (hl + lambda) + grs * grs / (hr + lambda) - parent - gamma;
                if gain > 1e-9 && best.is_none_or(|(_, _, _, b)| gain > b) {
                    best = Some((f, bin, def_left, gain));
                }
            }
        }
    }
    best
}

/// NDCG@k по группам (метки — степени нужности, 0 — не нужен).
pub fn ndcg_at(scores: &[f32], y: &[f32], groups: &[usize], k: usize) -> f32 {
    let (mut total, mut counted, mut start) = (0.0, 0, 0);
    for &len in groups {
        let (s, l) = (&scores[start..start + len], &y[start..start + len]);
        let mut order: Vec<usize> = (0..len).collect();
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
        let mut ideal = l.to_vec();
        ideal.sort_by(|a, b| b.total_cmp(a));
        let dcg = |vals: &mut dyn Iterator<Item = f32>| -> f32 {
            vals.take(k).enumerate().map(|(r, v)| (2f32.powf(v) - 1.0) / ((r + 2) as f32).log2()).sum()
        };
        let idcg = dcg(&mut ideal.iter().copied());
        if idcg > 0.0 {
            total += dcg(&mut order.iter().map(|&i| l[i])) / idcg;
            counted += 1;
        }
        start += len;
    }
    if counted == 0 {
        0.0
    } else {
        total / counted as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_split_between_values() {
        assert_eq!(bin_edges(&mut vec![3.0, 1.0, 2.0, 1.0], 64), vec![1.5, 2.5]);
        assert_eq!(bin_of(&[1.5, 2.5], 1.0), 0);
        assert_eq!(bin_of(&[1.5, 2.5], 2.0), 1);
        assert_eq!(bin_of(&[1.5, 2.5], 9.0), 2);
        assert!(bin_edges(&mut vec![5.0; 10], 64).is_empty());
    }
}
