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
    Huber,
    Quantile,
    Multiclass,
}

/// Дополнительные опции обучения: веса примеров, категориальные признаки и монотонные ограничения.
#[derive(Clone, Copy, Default)]
pub struct TrainOptions<'a> {
    pub weights: &'a [f32],
    pub categorical: &'a [bool],
    /// Монотонные ограничения по признакам: `1` (не убывает), `-1` (не возрастает), `0` (без ограничений).
    pub monotone_constraints: &'a [i8],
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
    /// Доля признаков, среди которых ищется разбиение в каждом узле (per-node); 1 — все.
    pub colsample_bynode: f32,
    /// Сглаживание листьев к родителю (LightGBM `path_smoothing`, 0.0 — выкл.).
    pub path_smoothing: f32,
    /// GOSS: доля строк (или групп) с наибольшим |g|, оставляемых целиком (1.0 — выключен; для single-output задач, не Multiclass).
    pub goss_top: f32,
    /// GOSS: доля остальных строк (или групп), домножаемых на (1 - goss_top) / goss_other.
    pub goss_other: f32,
    /// Порог δ для Pseudo-Huber loss (при Objective::Huber).
    pub huber_delta: f32,
    /// Целевой квантиль `q ∈ (0, 1)` для Pinball loss (при `Objective::Quantile`, по умолчанию `0.5` — медиана).
    pub quantile: f32,
    /// Leaf-wise рост (как в LightGBM): при `max_leaves >= 2` на каждом шаге делится лист с
    /// максимальным выигрышем (до `max_leaves` листьев); `depth == 0` снимает ограничение глубины.
    pub max_leaves: usize,
    /// Симметричные деревья (Oblivious Trees, как в CatBoost): один сплит на весь уровень,
    /// branchless инференс по булевой битовой маске.
    pub symmetric: bool,
    /// MVS (Minimal Variance Sampling): при `subsample < 1.0` (для single-output задач, не Multiclass)
    /// сэмплирует строки с вероятностью `p = max(min(1, s / tau), 0.05)` (где `s = sqrt(g^2 + mvs_reg * h^2)`)
    /// и весом `1 / p` (ограничение `p >= 0.05` / вес `<= 20x` защищает от численной нестабильности).
    pub mvs: bool,
    /// Коэффициент регуляризации μ при гессиане в MVS (`sqrt(g^2 + μ * h^2)`).
    pub mvs_reg: f32,
    /// Многовыходные (векторные) листья для `Objective::Multiclass`: 1 дерево на итерацию вместо `n_classes`.
    pub vector_leaf: bool,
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
            colsample_bynode: 1.0,
            path_smoothing: 0.0,
            goss_top: 1.0,
            goss_other: 1.0,
            huber_delta: 1.0,
            quantile: 0.5,
            max_leaves: 0,
            symmetric: false,
            mvs: false,
            mvs_reg: 0.1,
            vector_leaf: false,
            seed: 1,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
union NodeVal {
    threshold_or_leaf: f32,
    cat_idx: u32,
}

/// Компактный 16-байтовый узел дерева (4 узла на 64B кэш-линию).
/// `left == 0` означает лист со значением `payload.threshold_or_leaf`; иначе `feature` хранит
/// индекс (биты 0..30), `is_cat` (бит 30) и `default_left` (бит 31).
#[derive(Clone, Copy)]
struct Node {
    payload: NodeVal,
    feature: u32,
    left: u32,
    right: u32,
}

impl std::fmt::Debug for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_leaf() {
            f.debug_tuple("Leaf").field(&self.val()).finish()
        } else if self.is_cat() {
            f.debug_struct("CatSplit").field("feature", &self.feature_idx()).field("cat_idx", &self.cat_idx()).finish()
        } else {
            f.debug_struct("Split").field("feature", &self.feature_idx()).field("threshold", &self.val()).finish()
        }
    }
}

impl Node {
    #[inline]
    fn leaf(v: f32) -> Self {
        Node { payload: NodeVal { threshold_or_leaf: v }, feature: 0, left: 0, right: 0 }
    }

    #[inline]
    fn split(feature: usize, threshold: f32, cat_idx: Option<usize>, left: usize, right: usize, default_left: bool) -> Self {
        let (payload, cat_bit) = match cat_idx {
            Some(ci) => (NodeVal { cat_idx: ci as u32 }, 1u32 << 30),
            None => (NodeVal { threshold_or_leaf: threshold }, 0),
        };
        let def_bit = if default_left { 1u32 << 31 } else { 0 };
        Node { payload, feature: (feature as u32) | cat_bit | def_bit, left: left as u32, right: right as u32 }
    }

    #[inline]
    fn is_leaf(self) -> bool {
        self.left == 0
    }

    #[inline]
    fn feature_idx(self) -> usize {
        (self.feature & 0x3fff_ffff) as usize
    }

    #[inline]
    fn is_cat(self) -> bool {
        (self.feature & (1 << 30)) != 0
    }

    #[inline]
    fn default_left(self) -> bool {
        (self.feature >> 31) != 0
    }

    /// Значение листа или числовой порог сплита (не вызывать для категориальных узлов).
    #[inline]
    fn val(self) -> f32 {
        debug_assert!(!self.is_cat());
        // SAFETY: `threshold_or_leaf` всегда инициализировано для листьев и числовых сплитов.
        unsafe { self.payload.threshold_or_leaf }
    }

    /// Индекс в `cat_masks` (только для категориальных узлов).
    #[inline]
    fn cat_idx(self) -> usize {
        debug_assert!(self.is_cat());
        // SAFETY: `cat_idx` всегда инициализировано когда установлен бит `is_cat`.
        unsafe { self.payload.cat_idx as usize }
    }
}

/// 256-битная маска категориальных значений (до 254 категорий в `u8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct CatMask([u128; 2]);

impl CatMask {
    const ZERO: Self = CatMask([0, 0]);
    #[inline]
    fn is_zero(self) -> bool {
        self.0[0] == 0 && self.0[1] == 0
    }
    #[inline]
    fn contains(self, bit: u32) -> bool {
        if bit < 128 {
            ((self.0[0] >> bit) & 1) != 0
        } else if bit < 256 {
            ((self.0[1] >> (bit - 128)) & 1) != 0
        } else {
            false
        }
    }
    #[inline]
    fn set(&mut self, bit: u32) {
        if bit < 128 {
            self.0[0] |= 1u128 << bit;
        } else if bit < 256 {
            self.0[1] |= 1u128 << (bit - 128);
        }
    }
}

impl std::fmt::Display for CatMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0[1] == 0 {
            write!(f, "{}", self.0[0])
        } else {
            write!(f, "{:x}:{:x}", self.0[1], self.0[0])
        }
    }
}

impl std::str::FromStr for CatMask {
    type Err = std::num::ParseIntError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Some((hi, lo)) = s.split_once(':') {
            Ok(CatMask([u128::from_str_radix(lo, 16)?, u128::from_str_radix(hi, 16)?]))
        } else {
            Ok(CatMask([s.parse::<u128>()?, 0]))
        }
    }
}

#[derive(Clone, Debug)]
struct SymSplit {
    feature: usize,
    threshold: f32,
    cat_mask: CatMask,
    default_left: bool,
}

#[inline]
fn split_go_left(v: f32, threshold: f32, cat_mask: CatMask, default_left: bool) -> bool {
    if v.is_nan() {
        default_left
    } else if !cat_mask.is_zero() {
        let c = v as i64;
        if (0..256).contains(&c) {
            cat_mask.contains(c as u32)
        } else {
            default_left
        }
    } else {
        v <= threshold
    }
}

#[derive(Clone, Debug)]
enum Tree {
    Standard { nodes: Vec<Node>, cat_masks: Vec<CatMask> },
    Symmetric { levels: Vec<SymSplit>, leaves: Vec<f32> },
    VectorLeaf { nodes: Vec<Node>, cat_masks: Vec<CatMask>, k: usize, leaves: Vec<f32> },
}

#[inline]
fn std_predict(nodes: &[Node], cat_masks: &[CatMask], row: &[f32]) -> f32 {
    let mut i = 0usize;
    if cat_masks.is_empty() {
        loop {
            let n = nodes[i];
            if n.left == 0 {
                return n.val();
            }
            let v = row[n.feature_idx()];
            let go_left = if v.is_nan() { n.default_left() } else { v <= n.val() };
            i = if go_left { n.left } else { n.right } as usize;
        }
    }
    loop {
        let n = nodes[i];
        if n.is_leaf() {
            return n.val();
        }
        let v = row[n.feature_idx()];
        let (thr, mask) = if n.is_cat() {
            (0.0, cat_masks[n.cat_idx()])
        } else {
            (n.val(), CatMask::ZERO)
        };
        let go_left = split_go_left(v, thr, mask, n.default_left());
        i = if go_left { n.left } else { n.right } as usize;
    }
}

impl Tree {
    #[inline]
    fn predict(&self, row: &[f32]) -> f32 {
        match self {
            Tree::Standard { nodes, cat_masks } => std_predict(nodes, cat_masks, row),
            Tree::Symmetric { levels, leaves } => {
                let mut idx = 0usize;
                for lv in levels {
                    let go_left = split_go_left(row[lv.feature], lv.threshold, lv.cat_mask, lv.default_left);
                    idx = (idx << 1) | usize::from(!go_left);
                }
                leaves[idx]
            }
            Tree::VectorLeaf { nodes, cat_masks, k, leaves } => {
                let leaf_idx = std_predict(nodes, cat_masks, row) as usize;
                leaves[leaf_idx * k]
            }
        }
    }

    #[inline]
    fn predict_vec(&self, row: &[f32], dst: &mut [f32]) {
        if let Tree::VectorLeaf { nodes, cat_masks, k, leaves } = self {
            let leaf_idx = std_predict(nodes, cat_masks, row) as usize;
            let src = &leaves[leaf_idx * k..(leaf_idx + 1) * k];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += s;
            }
        }
    }

    /// 8-строчный ILP-обход дерева (с AVX2-ускорением на x86_64 и поддержкой категориальных сплитов).
    #[inline]
    fn predict_8(&self, xc: &[f32], d: usize) -> [f32; 8] {
        let r = |k: usize| &xc[k * d..(k + 1) * d];
        match self {
            Tree::Standard { nodes, cat_masks } => {
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") {
                    // SAFETY: проверен `is_x86_feature_detected!("avx2")`, длины `xc >= 8 * d` гарантированы вызывающим.
                    return unsafe { predict_8_avx2(nodes, cat_masks, xc, d) };
                }
                predict_8_scalar(nodes, cat_masks, xc, d)
            }
            Tree::VectorLeaf { nodes, cat_masks, .. } => {
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") {
                    // SAFETY: проверен `is_x86_feature_detected!("avx2")`, длины `xc >= 8 * d` гарантированы вызывающим.
                    return unsafe { predict_8_avx2(nodes, cat_masks, xc, d) };
                }
                predict_8_scalar(nodes, cat_masks, xc, d)
            }
            Tree::Symmetric { .. } => [
                self.predict(r(0)), self.predict(r(1)), self.predict(r(2)), self.predict(r(3)),
                self.predict(r(4)), self.predict(r(5)), self.predict(r(6)), self.predict(r(7)),
            ],
        }
    }

    fn shap_values(&self, row: &[f32], phi: &mut [f64]) -> f64 {
        #[derive(Clone, Copy)]
        struct PathElem {
            feature: usize,
            zero_frac: f64,
            one_frac: f64,
            pweight: f64,
        }
        fn extend(path: &mut Vec<PathElem>, zero_frac: f64, one_frac: f64, feature: usize) {
            let depth = path.len();
            path.push(PathElem {
                feature,
                zero_frac,
                one_frac,
                pweight: if depth == 0 { 1.0 } else { 0.0 },
            });
            for i in (0..depth).rev() {
                path[i + 1].pweight += one_frac * path[i].pweight * (i + 1) as f64 / (depth + 1) as f64;
                path[i].pweight = zero_frac * path[i].pweight * (depth - i) as f64 / (depth + 1) as f64;
            }
        }
        fn unwind(path: &mut Vec<PathElem>, idx: usize) {
            let n = path.len() - 1;
            let (one_frac, zero_frac) = (path[idx].one_frac, path[idx].zero_frac);
            let mut next_one = path[n].pweight;
            if one_frac != 0.0 {
                for i in (0..n).rev() {
                    let tmp = path[i].pweight;
                    path[i].pweight = next_one * (n + 1) as f64 / ((i + 1) as f64 * one_frac);
                    next_one = tmp - path[i].pweight * zero_frac * (n - i) as f64 / (n + 1) as f64;
                }
            } else {
                for i in (0..n).rev() {
                    path[i].pweight = path[i].pweight * (n + 1) as f64 / (zero_frac * (n - i) as f64);
                }
            }
            for i in idx..n {
                path[i].feature = path[i + 1].feature;
                path[i].zero_frac = path[i + 1].zero_frac;
                path[i].one_frac = path[i + 1].one_frac;
            }
            path.pop();
        }
        fn unwound_sum(path: &[PathElem], idx: usize) -> f64 {
            let n = path.len() - 1;
            let (one_frac, zero_frac) = (path[idx].one_frac, path[idx].zero_frac);
            let mut next_one = path[n].pweight;
            let mut total = 0.0;
            if one_frac != 0.0 {
                for i in (0..n).rev() {
                    let tmp = next_one * (n + 1) as f64 / ((i + 1) as f64 * one_frac);
                    total += tmp;
                    next_one = path[i].pweight - tmp * zero_frac * (n - i) as f64 / (n + 1) as f64;
                }
            } else {
                for i in (0..n).rev() {
                    total += path[i].pweight * (n + 1) as f64 / (zero_frac * (n - i) as f64);
                }
            }
            total
        }
        struct ShapCtx<'a> {
            row: &'a [f32],
            phi: &'a mut [f64],
            expected: f64,
        }
        fn walk_std(
            nodes: &[Node],
            cat_masks: &[CatMask],
            u: usize,
            cover: f64,
            path: &[PathElem],
            ctx: &mut ShapCtx<'_>,
        ) {
            let n = nodes[u];
            if n.left == 0 {
                let v = n.val() as f64;
                ctx.expected += cover * v;
                for i in 1..path.len() {
                    let w = unwound_sum(path, i);
                    ctx.phi[path[i].feature] += w * (path[i].one_frac - path[i].zero_frac) * v;
                }
                return;
            }
            let f = n.feature_idx();
            let (thr, mask) = if n.is_cat() { (0.0, cat_masks[n.cat_idx()]) } else { (n.val(), CatMask::ZERO) };
            let go_left = split_go_left(ctx.row[f], thr, mask, n.default_left());
            let (hot, cold) = if go_left { (n.left as usize, n.right as usize) } else { (n.right as usize, n.left as usize) };
            let mut base_path = path.to_vec();
            let (mut prev_z, mut prev_o) = (1.0, 1.0);
            if let Some(pos) = base_path.iter().enumerate().skip(1).find(|(_, e)| e.feature == f).map(|(i, _)| i) {
                prev_z = base_path[pos].zero_frac;
                prev_o = base_path[pos].one_frac;
                unwind(&mut base_path, pos);
            }
            let mut hot_path = base_path.clone();
            extend(&mut hot_path, prev_z * 0.5, prev_o, f);
            walk_std(nodes, cat_masks, hot, cover * 0.5, &hot_path, ctx);
            let mut cold_path = base_path;
            extend(&mut cold_path, prev_z * 0.5, 0.0, f);
            walk_std(nodes, cat_masks, cold, cover * 0.5, &cold_path, ctx);
        }
        fn walk_sym(
            levels: &[SymSplit],
            leaves: &[f32],
            depth: usize,
            leaf_idx: usize,
            cover: f64,
            path: &[PathElem],
            ctx: &mut ShapCtx<'_>,
        ) {
            if depth == levels.len() {
                let v = leaves[leaf_idx] as f64;
                ctx.expected += cover * v;
                for i in 1..path.len() {
                    let w = unwound_sum(path, i);
                    ctx.phi[path[i].feature] += w * (path[i].one_frac - path[i].zero_frac) * v;
                }
                return;
            }
            let sp = &levels[depth];
            let f = sp.feature;
            let go_left = split_go_left(ctx.row[f], sp.threshold, sp.cat_mask, sp.default_left);
            let (hot_idx, cold_idx) = if go_left {
                (leaf_idx << 1, (leaf_idx << 1) | 1)
            } else {
                ((leaf_idx << 1) | 1, leaf_idx << 1)
            };
            let mut base_path = path.to_vec();
            let (mut prev_z, mut prev_o) = (1.0, 1.0);
            if let Some(pos) = base_path.iter().enumerate().skip(1).find(|(_, e)| e.feature == f).map(|(i, _)| i) {
                prev_z = base_path[pos].zero_frac;
                prev_o = base_path[pos].one_frac;
                unwind(&mut base_path, pos);
            }
            let mut hot_path = base_path.clone();
            extend(&mut hot_path, prev_z * 0.5, prev_o, f);
            walk_sym(levels, leaves, depth + 1, hot_idx, cover * 0.5, &hot_path, ctx);
            let mut cold_path = base_path;
            extend(&mut cold_path, prev_z * 0.5, 0.0, f);
            walk_sym(levels, leaves, depth + 1, cold_idx, cover * 0.5, &cold_path, ctx);
        }
        let mut init_path = Vec::with_capacity(16);
        extend(&mut init_path, 1.0, 1.0, usize::MAX);
        let mut ctx = ShapCtx { row, phi, expected: 0.0 };
        match self {
            Tree::Standard { nodes, cat_masks } => walk_std(nodes, cat_masks, 0, 1.0, &init_path, &mut ctx),
            Tree::Symmetric { levels, leaves } => walk_sym(levels, leaves, 0, 0, 1.0, &init_path, &mut ctx),
            Tree::VectorLeaf { nodes, cat_masks, k, leaves } => {
                // Проекция на класс 0; для всех классов используется `shap_values_vec`.
                let mut proj = nodes.clone();
                for n in &mut proj {
                    if n.left == 0 {
                        let li = n.val() as usize;
                        *n = Node::leaf(leaves[li * k]);
                    }
                }
                walk_std(&proj, cat_masks, 0, 1.0, &init_path, &mut ctx);
            }
        }
        ctx.expected
    }
}

#[inline]
fn predict_8_scalar(nodes: &[Node], cat_masks: &[CatMask], xc: &[f32], d: usize) -> [f32; 8] {
    let r = |k: usize| &xc[k * d..(k + 1) * d];
    let mut idx = [0usize; 8];
    if cat_masks.is_empty() {
        loop {
            let ns = [
                nodes[idx[0]], nodes[idx[1]], nodes[idx[2]], nodes[idx[3]],
                nodes[idx[4]], nodes[idx[5]], nodes[idx[6]], nodes[idx[7]],
            ];
            if (ns[0].left | ns[1].left | ns[2].left | ns[3].left | ns[4].left | ns[5].left | ns[6].left | ns[7].left) == 0 {
                return [ns[0].val(), ns[1].val(), ns[2].val(), ns[3].val(), ns[4].val(), ns[5].val(), ns[6].val(), ns[7].val()];
            }
            for k in 0..8 {
                let n = ns[k];
                if n.left != 0 {
                    let v = r(k)[n.feature_idx()];
                    let go_left = if v.is_nan() { n.default_left() } else { v <= n.val() };
                    idx[k] = if go_left { n.left as usize } else { n.right as usize };
                }
            }
        }
    }
    loop {
        let ns = [
            nodes[idx[0]], nodes[idx[1]], nodes[idx[2]], nodes[idx[3]],
            nodes[idx[4]], nodes[idx[5]], nodes[idx[6]], nodes[idx[7]],
        ];
        if (ns[0].left | ns[1].left | ns[2].left | ns[3].left | ns[4].left | ns[5].left | ns[6].left | ns[7].left) == 0 {
            return [ns[0].val(), ns[1].val(), ns[2].val(), ns[3].val(), ns[4].val(), ns[5].val(), ns[6].val(), ns[7].val()];
        }
        for k in 0..8 {
            let n = ns[k];
            if n.left != 0 {
                let v = r(k)[n.feature_idx()];
                let (thr, mask) = if n.is_cat() { (0.0, cat_masks[n.cat_idx()]) } else { (n.val(), CatMask::ZERO) };
                let go_left = split_go_left(v, thr, mask, n.default_left());
                idx[k] = if go_left { n.left as usize } else { n.right as usize };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn predict_8_avx2_num(nodes: &[Node], xc: &[f32], d: usize) -> [f32; 8] {
    use std::arch::x86_64::*;
    let base = xc.as_ptr();
    let n0 = *nodes.get_unchecked(0);
    if n0.left == 0 {
        return [n0.val(); 8];
    }
    let f0 = n0.feature_idx();
    let thr0 = _mm256_set1_ps(n0.val());
    let vs0 = _mm256_set_ps(
        *base.add(7 * d + f0),
        *base.add(6 * d + f0),
        *base.add(5 * d + f0),
        *base.add(4 * d + f0),
        *base.add(3 * d + f0),
        *base.add(2 * d + f0),
        *base.add(d + f0),
        *base.add(f0),
    );
    let mut go0 = _mm256_movemask_ps(_mm256_cmp_ps(vs0, thr0, _CMP_LE_OQ)) as u32;
    if n0.default_left() {
        go0 |= _mm256_movemask_ps(_mm256_cmp_ps(vs0, vs0, _CMP_UNORD_Q)) as u32;
    }
    let (l0, r0) = (n0.left as usize, n0.right as usize);
    let mut idx = [
        if (go0 & 1) != 0 { l0 } else { r0 },
        if (go0 & 2) != 0 { l0 } else { r0 },
        if (go0 & 4) != 0 { l0 } else { r0 },
        if (go0 & 8) != 0 { l0 } else { r0 },
        if (go0 & 16) != 0 { l0 } else { r0 },
        if (go0 & 32) != 0 { l0 } else { r0 },
        if (go0 & 64) != 0 { l0 } else { r0 },
        if (go0 & 128) != 0 { l0 } else { r0 },
    ];
    loop {
        let ns = [
            *nodes.get_unchecked(idx[0]),
            *nodes.get_unchecked(idx[1]),
            *nodes.get_unchecked(idx[2]),
            *nodes.get_unchecked(idx[3]),
            *nodes.get_unchecked(idx[4]),
            *nodes.get_unchecked(idx[5]),
            *nodes.get_unchecked(idx[6]),
            *nodes.get_unchecked(idx[7]),
        ];
        if (ns[0].left | ns[1].left | ns[2].left | ns[3].left | ns[4].left | ns[5].left | ns[6].left | ns[7].left) == 0 {
            return [ns[0].val(), ns[1].val(), ns[2].val(), ns[3].val(), ns[4].val(), ns[5].val(), ns[6].val(), ns[7].val()];
        }
        let thrs = _mm256_set_ps(
            ns[7].val(), ns[6].val(), ns[5].val(), ns[4].val(),
            ns[3].val(), ns[2].val(), ns[1].val(), ns[0].val(),
        );
        let vs = _mm256_set_ps(
            *base.add(7 * d + ns[7].feature_idx()),
            *base.add(6 * d + ns[6].feature_idx()),
            *base.add(5 * d + ns[5].feature_idx()),
            *base.add(4 * d + ns[4].feature_idx()),
            *base.add(3 * d + ns[3].feature_idx()),
            *base.add(2 * d + ns[2].feature_idx()),
            *base.add(d + ns[1].feature_idx()),
            *base.add(ns[0].feature_idx()),
        );
        let le = _mm256_movemask_ps(_mm256_cmp_ps(vs, thrs, _CMP_LE_OQ)) as u32;
        let nan = _mm256_movemask_ps(_mm256_cmp_ps(vs, vs, _CMP_UNORD_Q)) as u32;
        let mut go_left = le;
        if nan != 0 {
            for (k, &n) in ns.iter().enumerate() {
                if ((nan >> k) & 1) != 0 && n.default_left() {
                    go_left |= 1 << k;
                }
            }
        }
        for (k, &n) in ns.iter().enumerate() {
            let nxt = if ((go_left >> k) & 1) != 0 { n.left } else { n.right } as usize;
            idx[k] = if n.left != 0 { nxt } else { idx[k] };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn predict_8_avx2(nodes: &[Node], cat_masks: &[CatMask], xc: &[f32], d: usize) -> [f32; 8] {
    if cat_masks.is_empty() {
        return predict_8_avx2_num(nodes, xc, d);
    }
    use std::arch::x86_64::*;
    let mut idx = [0usize; 8];
    let base = xc.as_ptr();
    loop {
        let ns = [
            *nodes.get_unchecked(idx[0]),
            *nodes.get_unchecked(idx[1]),
            *nodes.get_unchecked(idx[2]),
            *nodes.get_unchecked(idx[3]),
            *nodes.get_unchecked(idx[4]),
            *nodes.get_unchecked(idx[5]),
            *nodes.get_unchecked(idx[6]),
            *nodes.get_unchecked(idx[7]),
        ];
        if (ns[0].left | ns[1].left | ns[2].left | ns[3].left | ns[4].left | ns[5].left | ns[6].left | ns[7].left) == 0 {
            return [ns[0].val(), ns[1].val(), ns[2].val(), ns[3].val(), ns[4].val(), ns[5].val(), ns[6].val(), ns[7].val()];
        }
        let tv = |n: Node| if n.is_cat() { 0.0 } else { n.val() };
        let thrs = _mm256_set_ps(
            tv(ns[7]), tv(ns[6]), tv(ns[5]), tv(ns[4]),
            tv(ns[3]), tv(ns[2]), tv(ns[1]), tv(ns[0]),
        );
        let vs = _mm256_set_ps(
            *base.add(7 * d + ns[7].feature_idx()),
            *base.add(6 * d + ns[6].feature_idx()),
            *base.add(5 * d + ns[5].feature_idx()),
            *base.add(4 * d + ns[4].feature_idx()),
            *base.add(3 * d + ns[3].feature_idx()),
            *base.add(2 * d + ns[2].feature_idx()),
            *base.add(d + ns[1].feature_idx()),
            *base.add(ns[0].feature_idx()),
        );
        let le = _mm256_movemask_ps(_mm256_cmp_ps(vs, thrs, _CMP_LE_OQ)) as u32;
        let nan = _mm256_movemask_ps(_mm256_cmp_ps(vs, vs, _CMP_UNORD_Q)) as u32;
        let mut go_left = le;
        if nan != 0 {
            for (k, &n) in ns.iter().enumerate() {
                if ((nan >> k) & 1) != 0 && n.default_left() {
                    go_left |= 1 << k;
                }
            }
        }
        if !cat_masks.is_empty() {
            for (k, &n) in ns.iter().enumerate() {
                if n.left != 0 && n.is_cat() {
                    let v = *base.add(k * d + n.feature_idx());
                    let cat_go = split_go_left(v, 0.0, *cat_masks.get_unchecked(n.cat_idx()), n.default_left());
                    if cat_go {
                        go_left |= 1 << k;
                    } else {
                        go_left &= !(1 << k);
                    }
                }
            }
        }
        for (k, &n) in ns.iter().enumerate() {
            if n.left != 0 {
                idx[k] = if ((go_left >> k) & 1) != 0 { n.left } else { n.right } as usize;
            }
        }
    }
}

/// Компактный 8-байтный узел для быстрого батчевого инференса (вдвое меньше в L1/L2, `right == left + 1`).
#[repr(C)]
#[derive(Clone, Copy)]
struct FlatNode {
    val: f32,
    meta: u32,
}

impl FlatNode {
    #[inline]
    fn left(self) -> usize {
        (self.meta & 0xFFFF) as usize
    }
    #[inline]
    fn feat(self) -> usize {
        ((self.meta >> 16) & 0x7FFF) as usize
    }
    #[inline]
    fn default_left(self) -> bool {
        (self.meta >> 31) != 0
    }
}

fn build_flat_trees(trees: &[Tree]) -> (Vec<FlatNode>, Vec<(u32, u32)>) {
    let mut pool = Vec::new();
    let mut ranges = Vec::with_capacity(trees.len());
    for t in trees {
        let (nodes, cat_masks) = match t {
            Tree::Standard { nodes, cat_masks } | Tree::VectorLeaf { nodes, cat_masks, .. } => (nodes, cat_masks),
            _ => return (Vec::new(), Vec::new()),
        };
        if !cat_masks.is_empty() || nodes.len() > 65_534 {
            return (Vec::new(), Vec::new());
        }
        let start = pool.len() as u32;
        for &n in nodes {
            if n.left == 0 {
                pool.push(FlatNode { val: n.val(), meta: 0 });
            } else {
                if n.is_cat() || n.feature_idx() >= 32_768 || n.left >= 65_536 || n.right != n.left + 1 {
                    return (Vec::new(), Vec::new());
                }
                let meta = (n.left & 0xFFFF)
                    | (((n.feature_idx() as u32) & 0x7FFF) << 16)
                    | (if n.default_left() { 1u32 << 31 } else { 0 });
                pool.push(FlatNode { val: n.val(), meta });
            }
        }
        ranges.push((start, pool.len() as u32));
    }
    (pool, ranges)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn predict_8_avx2_flat(nodes: &[FlatNode], xc: &[f32], d: usize) -> [f32; 8] {
    use std::arch::x86_64::*;
    // SAFETY: `nodes` непуст, `xc` вмещает `8 * d`, все индексы в `nodes` провалидированы в `build_flat_trees`.
    unsafe {
        let base = xc.as_ptr();
        let n0 = *nodes.get_unchecked(0);
        let l0 = n0.left();
        if l0 == 0 {
            return [n0.val; 8];
        }
        let f0 = n0.feat();
        let thr0 = _mm256_set1_ps(n0.val);
        let vs0 = _mm256_set_ps(
            *base.add(7 * d + f0), *base.add(6 * d + f0), *base.add(5 * d + f0), *base.add(4 * d + f0),
            *base.add(3 * d + f0), *base.add(2 * d + f0), *base.add(d + f0), *base.add(f0),
        );
        let mut go0 = _mm256_movemask_ps(_mm256_cmp_ps(vs0, thr0, _CMP_LE_OQ)) as u32;
        if n0.default_left() {
            go0 |= _mm256_movemask_ps(_mm256_cmp_ps(vs0, vs0, _CMP_UNORD_Q)) as u32;
        }
        let mut idx = [
            l0 + ((go0 & 1) ^ 1) as usize,
            l0 + (((go0 >> 1) & 1) ^ 1) as usize,
            l0 + (((go0 >> 2) & 1) ^ 1) as usize,
            l0 + (((go0 >> 3) & 1) ^ 1) as usize,
            l0 + (((go0 >> 4) & 1) ^ 1) as usize,
            l0 + (((go0 >> 5) & 1) ^ 1) as usize,
            l0 + (((go0 >> 6) & 1) ^ 1) as usize,
            l0 + (((go0 >> 7) & 1) ^ 1) as usize,
        ];
        loop {
            let ns = [
                *nodes.get_unchecked(idx[0]), *nodes.get_unchecked(idx[1]), *nodes.get_unchecked(idx[2]), *nodes.get_unchecked(idx[3]),
                *nodes.get_unchecked(idx[4]), *nodes.get_unchecked(idx[5]), *nodes.get_unchecked(idx[6]), *nodes.get_unchecked(idx[7]),
            ];
            if ((ns[0].meta | ns[1].meta | ns[2].meta | ns[3].meta | ns[4].meta | ns[5].meta | ns[6].meta | ns[7].meta) & 0xFFFF) == 0 {
                return [ns[0].val, ns[1].val, ns[2].val, ns[3].val, ns[4].val, ns[5].val, ns[6].val, ns[7].val];
            }
            let thrs = _mm256_set_ps(
                ns[7].val, ns[6].val, ns[5].val, ns[4].val,
                ns[3].val, ns[2].val, ns[1].val, ns[0].val,
            );
            let vs = _mm256_set_ps(
                *base.add(7 * d + ns[7].feat()), *base.add(6 * d + ns[6].feat()),
                *base.add(5 * d + ns[5].feat()), *base.add(4 * d + ns[4].feat()),
                *base.add(3 * d + ns[3].feat()), *base.add(2 * d + ns[2].feat()),
                *base.add(d + ns[1].feat()), *base.add(ns[0].feat()),
            );
            let mut go_left = _mm256_movemask_ps(_mm256_cmp_ps(vs, thrs, _CMP_LE_OQ)) as u32;
            let nan = _mm256_movemask_ps(_mm256_cmp_ps(vs, vs, _CMP_UNORD_Q)) as u32;
            if nan != 0 {
                for (k, &n) in ns.iter().enumerate() {
                    if ((nan >> k) & 1) != 0 && n.default_left() {
                        go_left |= 1 << k;
                    }
                }
            }
            for (k, &n) in ns.iter().enumerate() {
                let left = n.left();
                let nxt = left + (((go_left >> k) & 1) ^ 1) as usize;
                idx[k] = if left != 0 { nxt } else { idx[k] };
            }
        }
    }
}

#[derive(Clone)]
pub struct Model {
    pub objective: Objective,
    pub feature_names: Vec<String>,
    base: f32,
    class_base: Vec<f32>,
    n_classes: usize,
    trees: Vec<Tree>,
    flat_pool: Vec<FlatNode>,
    flat_ranges: Vec<(u32, u32)>,
    /// Суммарный выигрыш разбиений по каждому признаку — его «важность».
    pub gain: Vec<f64>,
    pool: std::sync::Arc<std::sync::OnceLock<ThreadPool>>,
}

impl Model {
    /// Сырое предсказание: логит для Logistic, оценка для LambdaRank/Regression (для Multiclass — логит класса 0).
    pub fn predict(&self, row: &[f32]) -> f32 {
        if self.n_classes <= 1 {
            self.base + self.trees.iter().map(|t| t.predict(row)).sum::<f32>()
        } else {
            let b0 = self.class_base.first().copied().unwrap_or(self.base);
            let step = self.tree_stride();
            b0 + self.trees.iter().step_by(step).map(|t| t.predict(row)).sum::<f32>()
        }
    }

    /// Вероятность для Logistic.
    pub fn probability(&self, row: &[f32]) -> f32 {
        sigmoid(self.predict(row))
    }

    /// Вероятности классов (для Multiclass — вектор длины `n_classes`, для Logistic — `[1-p, p]`).
    pub fn predict_proba(&self, row: &[f32]) -> Vec<f32> {
        if self.n_classes <= 1 {
            let p = self.probability(row);
            return vec![1.0 - p, p];
        }
        let mut logits = if self.class_base.len() == self.n_classes {
            self.class_base.clone()
        } else {
            vec![0.0f32; self.n_classes]
        };
        for (idx, t) in self.trees.iter().enumerate() {
            if matches!(t, Tree::VectorLeaf { .. }) {
                t.predict_vec(row, &mut logits);
            } else {
                logits[idx % self.n_classes] += t.predict(row);
            }
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs64 = vec![0.0f64; self.n_classes];
        let mut sum = 0.0f64;
        for (dst, &v) in probs64.iter_mut().zip(&logits) {
            let e = ((v - max_l) as f64).exp();
            *dst = e;
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-12);
        probs64.into_iter().map(|e| (e * inv) as f32).collect()
    }

    /// Быстрое батчевое предсказание: дерево во внешнем цикле, блок из 64 строк внутри (дерево остаётся в L1).
    pub fn predict_batch(&self, x: &[f32], d: usize) -> Vec<f32> {
        let n = x.len().checked_div(d).unwrap_or(0);
        let base_v = if self.n_classes <= 1 {
            self.base
        } else {
            self.class_base.first().copied().unwrap_or(self.base)
        };
        let mut out = vec![base_v; n];
        let step = self.tree_stride();
        let all_std = self
            .trees
            .iter()
            .step_by(step)
            .all(|t| matches!(t, Tree::Standard { .. }));
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = all_std && is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        let _ = all_std;

        let run_block = |x_blk: &[f32], o_blk: &mut [f32]| {
            const BLK: usize = 64;
            for (xc, oc) in x_blk.chunks(BLK * d).zip(o_blk.chunks_mut(BLK)) {
                let (o8, o_rem) = oc.as_chunks_mut::<8>();
                let rem_off = o8.len() * 8;
                for (ti, t) in self.trees.iter().step_by(step).enumerate() {
                    if use_avx2 {
                        #[cfg(target_arch = "x86_64")]
                        if !self.flat_ranges.is_empty() {
                            let (s, e) = self.flat_ranges[ti * step];
                            let fnodes = &self.flat_pool[s as usize..e as usize];
                            for (k, o_arr) in o8.iter_mut().enumerate() {
                                // SAFETY: `use_avx2` проверен выше, `xc` вмещает `8 * d`.
                                let p = unsafe { predict_8_avx2_flat(fnodes, &xc[k * 8 * d..(k + 1) * 8 * d], d) };
                                for j in 0..8 {
                                    o_arr[j] += p[j];
                                }
                            }
                            for (k, o) in o_rem.iter_mut().enumerate() {
                                *o += t.predict(&xc[(rem_off + k) * d..(rem_off + k + 1) * d]);
                            }
                            continue;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if let Tree::Standard { nodes, cat_masks } = t {
                            for (k, o_arr) in o8.iter_mut().enumerate() {
                                // SAFETY: `use_avx2` проверен выше, `xc` вмещает `8 * d`.
                                let p = unsafe { predict_8_avx2(nodes, cat_masks, &xc[k * 8 * d..(k + 1) * 8 * d], d) };
                                for j in 0..8 {
                                    o_arr[j] += p[j];
                                }
                            }
                            for (k, o) in o_rem.iter_mut().enumerate() {
                                *o += t.predict(&xc[(rem_off + k) * d..(rem_off + k + 1) * d]);
                            }
                            continue;
                        }
                    }
                    for (k, o_arr) in o8.iter_mut().enumerate() {
                        let p = t.predict_8(&xc[k * 8 * d..(k + 1) * 8 * d], d);
                        for j in 0..8 {
                            o_arr[j] += p[j];
                        }
                    }
                    for (k, o) in o_rem.iter_mut().enumerate() {
                        *o += t.predict(&xc[(rem_off + k) * d..(rem_off + k + 1) * d]);
                    }
                }
            }
        };
        if n >= 256 && n * (self.trees.len() / step) >= 32_768 {
            let t = threads();
            #[derive(Clone, Copy)]
            struct OutPtr(*mut f32);
            // SAFETY: каждый поток пишет только в непересекающийся срез `out`.
            unsafe impl Send for OutPtr {}
            // SAFETY: каждый поток пишет только в непересекающийся срез `out`.
            unsafe impl Sync for OutPtr {}
            let chunk = n.div_ceil(t);
            let used = n.div_ceil(chunk);
            let out_ptr = OutPtr(out.as_mut_ptr());
            let pool = self.pool.get_or_init(|| ThreadPool::new(t));
            pool.run(used, &|wid| {
                let p = out_ptr;
                let row0 = wid * chunk;
                let len = (n - row0).min(chunk);
                // SAFETY: потоки работают со строго непересекающимися диапазонами `out[row0..row0 + len]`.
                let o_chunk = unsafe { std::slice::from_raw_parts_mut(p.0.add(row0), len) };
                let x_chunk = &x[row0 * d..(row0 + len) * d];
                run_block(x_chunk, o_chunk);
            });
        } else {
            run_block(x, &mut out);
        }
        out
    }

    /// Быстрое батчевое предсказание вероятностей (плоский выход `n * max(n_classes, 2)`).
    pub fn predict_proba_batch(&self, x: &[f32], d: usize) -> Vec<f32> {
        let n = x.len().checked_div(d).unwrap_or(0);
        if self.n_classes <= 1 {
            let raw = self.predict_batch(x, d);
            let mut out = Vec::with_capacity(n * 2);
            for z in raw {
                let p = sigmoid(z);
                out.push(1.0 - p);
                out.push(p);
            }
            return out;
        }
        let nc = self.n_classes;
        let mut out = vec![0.0f32; n * nc];
        let is_vec_leaf = self.trees.first().is_some_and(|t| matches!(t, Tree::VectorLeaf { .. }));
        let all_std = self.trees.iter().all(|t| matches!(t, Tree::Standard { .. } | Tree::VectorLeaf { .. }));
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = all_std && is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        let _ = all_std;

        let run_block = |x_blk: &[f32], o_blk: &mut [f32]| {
            const BLK: usize = 64;
            let m = o_blk.len() / nc;
            for r in 0..m {
                if self.class_base.len() == nc {
                    o_blk[r * nc..(r + 1) * nc].copy_from_slice(&self.class_base);
                }
            }
            for (xc, oc) in x_blk.chunks(BLK * d).zip(o_blk.chunks_mut(BLK * nc)) {
                let rows_in_blk = oc.len() / nc;
                let n8 = rows_in_blk / 8;
                let rem_off = n8 * 8;
                if is_vec_leaf {
                    for (ti, t) in self.trees.iter().enumerate() {
                        if let Tree::VectorLeaf { nodes, cat_masks, k, leaves } = t {
                            if use_avx2 {
                                #[cfg(target_arch = "x86_64")]
                                if !self.flat_ranges.is_empty() {
                                    let (s, e) = self.flat_ranges[ti];
                                    let fnodes = &self.flat_pool[s as usize..e as usize];
                                    for g in 0..n8 {
                                        // SAFETY: `use_avx2` проверен выше, `xc` вмещает `8 * d`.
                                        let p = unsafe { predict_8_avx2_flat(fnodes, &xc[g * 8 * d..(g + 1) * 8 * d], d) };
                                        for (j, &pj) in p.iter().enumerate() {
                                            let li = pj as usize;
                                            let dst = &mut oc[(g * 8 + j) * nc..(g * 8 + j + 1) * nc];
                                            let src = &leaves[li * k..(li + 1) * k];
                                            for (dv, &sv) in dst.iter_mut().zip(src) {
                                                *dv += sv;
                                            }
                                        }
                                    }
                                } else {
                                    for g in 0..n8 {
                                        // SAFETY: `use_avx2` проверен выше, `xc` вмещает `8 * d`.
                                        let p = unsafe { predict_8_avx2(nodes, cat_masks, &xc[g * 8 * d..(g + 1) * 8 * d], d) };
                                        for (j, &pj) in p.iter().enumerate() {
                                            let li = pj as usize;
                                            let dst = &mut oc[(g * 8 + j) * nc..(g * 8 + j + 1) * nc];
                                            let src = &leaves[li * k..(li + 1) * k];
                                            for (dv, &sv) in dst.iter_mut().zip(src) {
                                                *dv += sv;
                                            }
                                        }
                                    }
                                }
                            } else {
                                for g in 0..n8 {
                                    let p = predict_8_scalar(nodes, cat_masks, &xc[g * 8 * d..(g + 1) * 8 * d], d);
                                    for (j, &pj) in p.iter().enumerate() {
                                        let li = pj as usize;
                                        let dst = &mut oc[(g * 8 + j) * nc..(g * 8 + j + 1) * nc];
                                        let src = &leaves[li * k..(li + 1) * k];
                                        for (dv, &sv) in dst.iter_mut().zip(src) {
                                            *dv += sv;
                                        }
                                    }
                                }
                            }
                            for r in rem_off..rows_in_blk {
                                t.predict_vec(&xc[r * d..(r + 1) * d], &mut oc[r * nc..(r + 1) * nc]);
                            }
                        }
                    }
                } else {
                    for (idx, t) in self.trees.iter().enumerate() {
                        let c = idx % nc;
                        if use_avx2 {
                            #[cfg(target_arch = "x86_64")]
                            if let Tree::Standard { nodes, cat_masks } = t {
                                for g in 0..n8 {
                                    // SAFETY: `use_avx2` проверен выше, `xc` вмещает `8 * d`.
                                    let p = unsafe { predict_8_avx2(nodes, cat_masks, &xc[g * 8 * d..(g + 1) * 8 * d], d) };
                                    for (j, &pj) in p.iter().enumerate() {
                                        oc[(g * 8 + j) * nc + c] += pj;
                                    }
                                }
                                for k in rem_off..rows_in_blk {
                                    oc[k * nc + c] += t.predict(&xc[k * d..(k + 1) * d]);
                                }
                                continue;
                            }
                        }
                        for g in 0..n8 {
                            let p = t.predict_8(&xc[g * 8 * d..(g + 1) * 8 * d], d);
                            for (j, &pj) in p.iter().enumerate() {
                                oc[(g * 8 + j) * nc + c] += pj;
                            }
                        }
                        for k in rem_off..rows_in_blk {
                            oc[k * nc + c] += t.predict(&xc[k * d..(k + 1) * d]);
                        }
                    }
                }
                for k in 0..rows_in_blk {
                    let row_o = &mut oc[k * nc..(k + 1) * nc];
                    let max_l = row_o.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f64;
                    let mut tmp = [0.0f64; 32];
                    if nc <= 32 {
                        for c in 0..nc {
                            let e = ((row_o[c] - max_l) as f64).exp();
                            tmp[c] = e;
                            sum += e;
                        }
                        let inv = 1.0 / sum.max(1e-12);
                        for c in 0..nc {
                            row_o[c] = (tmp[c] * inv) as f32;
                        }
                    } else {
                        let mut v64: Vec<f64> = row_o.iter().map(|&v| ((v - max_l) as f64).exp()).collect();
                        let s: f64 = v64.iter().sum();
                        let inv = 1.0 / s.max(1e-12);
                        for (dst, v) in row_o.iter_mut().zip(v64.drain(..)) {
                            *dst = (v * inv) as f32;
                        }
                    }
                }
            }
        };
        if n >= 256 && n * self.trees.len() >= 32_768 {
            let t = threads();
            #[derive(Clone, Copy)]
            struct OutPtr(*mut f32);
            // SAFETY: каждый поток пишет только в непересекающийся срез `out`.
            unsafe impl Send for OutPtr {}
            // SAFETY: каждый поток пишет только в непересекающийся срез `out`.
            unsafe impl Sync for OutPtr {}
            let chunk = n.div_ceil(t);
            let used = n.div_ceil(chunk);
            let out_ptr = OutPtr(out.as_mut_ptr());
            let pool = self.pool.get_or_init(|| ThreadPool::new(t));
            pool.run(used, &|wid| {
                let p = out_ptr;
                let row0 = wid * chunk;
                let rows_c = (n - row0).min(chunk);
                // SAFETY: потоки работают со строго непересекающимися диапазонами `out`.
                let o_chunk = unsafe { std::slice::from_raw_parts_mut(p.0.add(row0 * nc), rows_c * nc) };
                let x_chunk = &x[row0 * d..(row0 + rows_c) * d];
                run_block(x_chunk, o_chunk);
            });
        } else {
            run_block(x, &mut out);
        }
        out
    }

    /// Вклады признаков (TreeSHAP) для одной строки: возвращает `n_classes * (d + 1)` значений,
    /// где для каждого класса последние значения — `bias`, а сумма `sum(phi[..d]) + bias == predict(row)`.
    pub fn predict_contribs(&self, row: &[f32]) -> Vec<f32> {
        let d = self.feature_names.len();
        let nc = self.n_classes.max(1);
        let mut out = vec![0.0f32; nc * (d + 1)];
        let mut phi = vec![0.0f64; d];
        for c in 0..nc {
            phi.fill(0.0);
            let base_v = if self.n_classes <= 1 {
                self.base as f64
            } else {
                self.class_base.get(c).copied().unwrap_or(self.base) as f64
            };
            let mut bias = base_v;
            for t in self.trees.iter().skip(c).step_by(nc) {
                bias += t.shap_values(row, &mut phi);
            }
            let off = c * (d + 1);
            for f in 0..d {
                out[off + f] = phi[f] as f32;
            }
            out[off + d] = bias as f32;
        }
        out
    }

    /// Батчевый расчёт TreeSHAP для `n` строк (`x` длины `n * d`).
    pub fn predict_contribs_batch(&self, x: &[f32], d: usize) -> Vec<f32> {
        let n = x.len().checked_div(d).unwrap_or(0);
        let nc = self.n_classes.max(1);
        let stride = nc * (d + 1);
        let mut out = vec![0.0f32; n * stride];
        if n >= 128 {
            let t = threads();
            #[derive(Clone, Copy)]
            struct OutPtr(*mut f32);
            // SAFETY: каждый поток пишет только в непересекающийся срез `out`.
            unsafe impl Send for OutPtr {}
            // SAFETY: каждый поток пишет только в непересекающийся срез `out`.
            unsafe impl Sync for OutPtr {}
            let chunk = n.div_ceil(t);
            let used = n.div_ceil(chunk);
            let out_ptr = OutPtr(out.as_mut_ptr());
            let pool = self.pool.get_or_init(|| ThreadPool::new(t));
            pool.run(used, &|wid| {
                let p = out_ptr;
                let row0 = wid * chunk;
                let len = (n - row0).min(chunk);
                // SAFETY: потоки пишут в непересекающиеся диапазоны `out`.
                let o_chunk = unsafe { std::slice::from_raw_parts_mut(p.0.add(row0 * stride), len * stride) };
                for i in 0..len {
                    let row = &x[(row0 + i) * d..(row0 + i + 1) * d];
                    let c = self.predict_contribs(row);
                    o_chunk[i * stride..(i + 1) * stride].copy_from_slice(&c);
                }
            });
        } else {
            for i in 0..n {
                let c = self.predict_contribs(&x[i * d..(i + 1) * d]);
                out[i * stride..(i + 1) * stride].copy_from_slice(&c);
            }
        }
        out
    }

    /// Предсказанный класс (индекс максимальной вероятности).
    pub fn predict_class(&self, row: &[f32]) -> usize {
        if self.n_classes <= 1 {
            return usize::from(self.probability(row) >= 0.5);
        }
        self.predict_proba(row)
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i)
    }

    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    fn tree_stride(&self) -> usize {
        if self.n_classes <= 1 || self.trees.first().is_some_and(|t| matches!(t, Tree::VectorLeaf { .. })) {
            1
        } else {
            self.n_classes
        }
    }

    pub fn n_trees(&self) -> usize {
        self.trees.len() / self.tree_stride()
    }

    /// Та же модель из первых `k` деревьев: число деревьев можно подобрать после одного обучения.
    pub fn truncated(&self, k: usize) -> Model {
        let mut m = self.clone();
        m.trees.truncate(k * self.tree_stride());
        if !m.flat_ranges.is_empty() {
            m.flat_ranges.truncate(k * self.tree_stride());
        }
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

    /// Экспортирует модель в JSON-формат XGBoost (`version: [2, 0, 0]`) для совместимости с внешними инструментами.
    pub fn export_xgboost_json(&self) -> String {
        fn json_str(s: &str) -> String {
            let mut out = String::with_capacity(s.len() + 2);
            out.push('"');
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c => out.push(c),
                }
            }
            out.push('"');
            out
        }
        fn fmt_arr<T: std::fmt::Display>(vals: &[T]) -> String {
            let mut out = String::from("[");
            for (i, v) in vals.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write!(out, "{v}").unwrap();
            }
            out.push(']');
            out
        }
        let obj_name = match self.objective {
            Objective::Logistic => "binary:logistic",
            Objective::Regression => "reg:squarederror",
            Objective::Huber => "reg:pseudohubererror",
            Objective::Quantile => "reg:quantileerror",
            Objective::LambdaRank => "rank:ndcg",
            Objective::Multiclass => "multi:softprob",
        };
        let num_class = if self.objective == Objective::Multiclass { self.n_classes } else { 0 };
        let base_score = if self.objective == Objective::Logistic { sigmoid(self.base) } else { self.base };
        let fnames: Vec<String> = self.feature_names.iter().map(|n| json_str(n)).collect();
        let mut tree_jsons = Vec::with_capacity(self.trees.len());
        let mut tree_info = Vec::with_capacity(self.trees.len());
        for (ti, tree) in self.trees.iter().enumerate() {
            tree_info.push(if self.n_classes > 1 { ti % self.n_classes } else { 0 });
            type XgbTreeArrays = (Vec<i32>, Vec<i32>, Vec<usize>, Vec<f32>, Vec<u8>, Vec<f32>);
            let (lefts, rights, splits, conds, defs, weights): XgbTreeArrays = match tree {
                Tree::Standard { nodes, .. } => {
                    let mut l = Vec::with_capacity(nodes.len());
                    let mut r = Vec::with_capacity(nodes.len());
                    let mut sp = Vec::with_capacity(nodes.len());
                    let mut co = Vec::with_capacity(nodes.len());
                    let mut df = Vec::with_capacity(nodes.len());
                    let mut bw = Vec::with_capacity(nodes.len());
                    for n in nodes {
                        if n.left == 0 {
                            l.push(-1);
                            r.push(-1);
                            sp.push(0);
                            co.push(n.val());
                            df.push(0);
                            bw.push(n.val());
                        } else {
                            l.push(n.left as i32);
                            r.push(n.right as i32);
                            sp.push(n.feature_idx());
                            co.push(if n.is_cat() { 0.0 } else { n.val() });
                            df.push(u8::from(n.default_left()));
                            bw.push(0.0);
                        }
                    }
                    (l, r, sp, co, df, bw)
                }
                Tree::Symmetric { levels, leaves } => {
                    let d = levels.len();
                    let n_internal = (1usize << d) - 1;
                    let total = n_internal + leaves.len();
                    let mut l = vec![-1i32; total];
                    let mut r = vec![-1i32; total];
                    let mut sp = vec![0usize; total];
                    let mut co = vec![0.0f32; total];
                    let mut df = vec![0u8; total];
                    let mut bw = vec![0.0f32; total];
                    for (lvl, lv) in levels.iter().enumerate() {
                        let start = (1usize << lvl) - 1;
                        let count = 1usize << lvl;
                        for j in 0..count {
                            let id = start + j;
                            l[id] = (2 * id + 1) as i32;
                            r[id] = (2 * id + 2) as i32;
                            sp[id] = lv.feature;
                            co[id] = if !lv.cat_mask.is_zero() { 0.0 } else { lv.threshold };
                            df[id] = u8::from(lv.default_left);
                        }
                    }
                    for (j, &v) in leaves.iter().enumerate() {
                        co[n_internal + j] = v;
                        bw[n_internal + j] = v;
                    }
                    (l, r, sp, co, df, bw)
                }
                Tree::VectorLeaf { nodes, k, leaves, .. } => {
                    // Берём проекцию на класс 0 (как и в `Model::predict`); полные векторные веса доступны в `save()`.
                    let mut l = Vec::with_capacity(nodes.len());
                    let mut r = Vec::with_capacity(nodes.len());
                    let mut sp = Vec::with_capacity(nodes.len());
                    let mut co = Vec::with_capacity(nodes.len());
                    let mut df = Vec::with_capacity(nodes.len());
                    let mut bw = Vec::with_capacity(nodes.len());
                    for n in nodes {
                        if n.left == 0 {
                            let v = leaves[(n.val() as usize) * k];
                            l.push(-1);
                            r.push(-1);
                            sp.push(0);
                            co.push(v);
                            df.push(0);
                            bw.push(v);
                        } else {
                            l.push(n.left as i32);
                            r.push(n.right as i32);
                            sp.push(n.feature_idx());
                            co.push(if n.is_cat() { 0.0 } else { n.val() });
                            df.push(u8::from(n.default_left()));
                            bw.push(0.0);
                        }
                    }
                    (l, r, sp, co, df, bw)
                }
            };
            tree_jsons.push(format!(
                "{{\"id\":{ti},\"tree_param\":{{\"num_nodes\":\"{}\"}},\"left_children\":{},\"right_children\":{},\"split_indices\":{},\"split_conditions\":{},\"default_left\":{},\"base_weights\":{}}}",
                lefts.len(),
                fmt_arr(&lefts),
                fmt_arr(&rights),
                fmt_arr(&splits),
                fmt_arr(&conds),
                fmt_arr(&defs),
                fmt_arr(&weights),
            ));
        }
        format!(
            "{{\"version\":[2,0,0],\"learner\":{{\"feature_names\":[{}],\"learner_model_param\":{{\"base_score\":\"{base_score}\",\"num_class\":\"{num_class}\",\"num_feature\":\"{}\"}},\"objective\":{{\"name\":\"{obj_name}\"}},\"gradient_booster\":{{\"name\":\"gbtree\",\"model\":{{\"tree_info\":{},\"trees\":[{}]}}}}}}}}",
            fnames.join(","),
            self.feature_names.len(),
            fmt_arr(&tree_info),
            tree_jsons.join(","),
        )
    }

    pub fn save(&self) -> String {
        let mut s = String::from("tl-boost 1\n");
        let obj = match self.objective {
            Objective::Logistic => "logistic",
            Objective::LambdaRank => "lambdarank",
            Objective::Regression => "regression",
            Objective::Huber => "huber",
            Objective::Quantile => "quantile",
            Objective::Multiclass => "multiclass",
        };
        writeln!(s, "objective {obj}").unwrap();
        if self.objective == Objective::Multiclass {
            writeln!(s, "classes {}", self.n_classes).unwrap();
        }
        writeln!(s, "features {}", self.feature_names.join("\t")).unwrap();
        writeln!(s, "gain {}", self.gain.iter().map(|g| g.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
        writeln!(s, "base {}", self.base).unwrap();
        if !self.class_base.is_empty() {
            writeln!(s, "class_base {}", self.class_base.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
        }
        let fmt_std = |nodes: &[Node], cat_masks: &[CatMask]| -> String {
            nodes
                .iter()
                .map(|&n| {
                    if n.is_leaf() {
                        format!("L{}", n.val())
                    } else if n.is_cat() {
                        let mask = cat_masks[n.cat_idx()];
                        format!("C{},{mask},{},{},{}", n.feature_idx(), n.left, n.right, n.default_left() as u8)
                    } else {
                        format!("S{},{},{},{},{}", n.feature_idx(), n.val(), n.left, n.right, n.default_left() as u8)
                    }
                })
                .collect::<Vec<String>>()
                .join(" ")
        };
        for t in &self.trees {
            match t {
                Tree::Standard { nodes, cat_masks } => {
                    writeln!(s, "tree {}", fmt_std(nodes, cat_masks)).unwrap();
                }
                Tree::VectorLeaf { nodes, cat_masks, k, leaves } => {
                    let lfs: Vec<String> = leaves.iter().map(|v| v.to_string()).collect();
                    writeln!(s, "vtree {k} {} | {}", fmt_std(nodes, cat_masks), lfs.join(" ")).unwrap();
                }
                Tree::Symmetric { levels, leaves } => {
                    let lvs: Vec<String> = levels
                        .iter()
                        .map(|lv| {
                            if !lv.cat_mask.is_zero() {
                                format!("C{},{},{}", lv.feature, lv.cat_mask, lv.default_left as u8)
                            } else {
                                format!("S{},{},{}", lv.feature, lv.threshold, lv.default_left as u8)
                            }
                        })
                        .collect();
                    let lfs: Vec<String> = leaves.iter().map(|v| v.to_string()).collect();
                    writeln!(s, "sym {} | {}", lvs.join(" "), lfs.join(" ")).unwrap();
                }
            }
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
            "huber" => Objective::Huber,
            "quantile" => Objective::Quantile,
            "multiclass" => Objective::Multiclass,
            o => return Err(format!("unknown objective {o}")),
        };
        let n_classes = if objective == Objective::Multiclass {
            field("classes")?.parse().map_err(|_| "bad classes")?
        } else {
            1
        };
        let feature_names: Vec<String> = field("features")?.split('\t').filter(|s| !s.is_empty()).map(String::from).collect();
        let gain: Vec<f64> = field("gain")?.split_whitespace().map(|g| g.parse().map_err(|_| "bad gain")).collect::<Result<_, _>>()?;
        let base = field("base")?.parse().map_err(|_| "bad base")?;
        let mut class_base = Vec::new();
        let bad = |l: &str| format!("bad node in {l}");
        let mut trees = Vec::new();
        for l in lines.filter(|l| !l.is_empty()) {
            if let Some(body) = l.strip_prefix("class_base ") {
                class_base = body.split_whitespace().map(|v| v.parse().map_err(|_| "bad class_base")).collect::<Result<_, _>>()?;
                continue;
            }
            if let Some(body) = l.strip_prefix("sym ") {
                let (lvs_str, lfs_str) = body.split_once(" | ").ok_or_else(|| bad(l))?;
                let mut levels = Vec::new();
                for tok in lvs_str.split_whitespace() {
                    if let Some(rest) = tok.strip_prefix('C') {
                        let p: Vec<&str> = rest.split(',').collect();
                        if p.len() != 3 {
                            return Err(bad(l));
                        }
                        levels.push(SymSplit {
                            feature: p[0].parse().map_err(|_| bad(l))?,
                            threshold: 0.0,
                            cat_mask: p[1].parse().map_err(|_| bad(l))?,
                            default_left: p[2] != "0",
                        });
                    } else if let Some(rest) = tok.strip_prefix('S') {
                        let p: Vec<&str> = rest.split(',').collect();
                        if p.len() != 3 {
                            return Err(bad(l));
                        }
                        levels.push(SymSplit {
                            feature: p[0].parse().map_err(|_| bad(l))?,
                            threshold: p[1].parse().map_err(|_| bad(l))?,
                            cat_mask: CatMask::ZERO,
                            default_left: p[2] != "0",
                        });
                    } else {
                        return Err(bad(l));
                    }
                }
                let leaves: Vec<f32> = lfs_str
                    .split_whitespace()
                    .map(|v| v.parse().map_err(|_| bad(l)))
                    .collect::<Result<_, _>>()?;
                trees.push(Tree::Symmetric { levels, leaves });
                continue;
            }
            if let Some(body) = l.strip_prefix("vtree ") {
                let (nodes_part, lfs_str) = body.split_once(" | ").ok_or_else(|| bad(l))?;
                let (k_str, nodes_str) = nodes_part.split_once(' ').ok_or_else(|| bad(l))?;
                let k: usize = k_str.parse().map_err(|_| bad(l))?;
                let mut nodes = Vec::new();
                let mut cat_masks = Vec::new();
                for tok in nodes_str.split_whitespace() {
                    nodes.push(if let Some(v) = tok.strip_prefix('L') {
                        Node::leaf(v.parse().map_err(|_| bad(l))?)
                    } else if let Some(rest) = tok.strip_prefix('C') {
                        let p: Vec<&str> = rest.split(',').collect();
                        if p.len() != 5 {
                            return Err(bad(l));
                        }
                        let mask: CatMask = p[1].parse().map_err(|_| bad(l))?;
                        let ci = cat_masks.len();
                        cat_masks.push(mask);
                        Node::split(p[0].parse().map_err(|_| bad(l))?, 0.0, Some(ci), p[2].parse().map_err(|_| bad(l))?, p[3].parse().map_err(|_| bad(l))?, p[4] != "0")
                    } else {
                        let p: Vec<&str> = tok.strip_prefix('S').ok_or_else(|| bad(l))?.split(',').collect();
                        if p.len() != 4 && p.len() != 5 {
                            return Err(bad(l));
                        }
                        Node::split(p[0].parse().map_err(|_| bad(l))?, p[1].parse().map_err(|_| bad(l))?, None, p[2].parse().map_err(|_| bad(l))?, p[3].parse().map_err(|_| bad(l))?, p.get(4).is_none_or(|&v| v != "0"))
                    });
                }
                let leaves: Vec<f32> = lfs_str.split_whitespace().map(|v| v.parse().map_err(|_| bad(l))).collect::<Result<_, _>>()?;
                trees.push(Tree::VectorLeaf { nodes, cat_masks, k, leaves });
                continue;
            }
            let body = l.strip_prefix("tree ").ok_or_else(|| bad(l))?;
            let mut nodes = Vec::new();
            let mut cat_masks = Vec::new();
            for tok in body.split_whitespace() {
                nodes.push(if let Some(v) = tok.strip_prefix('L') {
                    Node::leaf(v.parse().map_err(|_| bad(l))?)
                } else if let Some(rest) = tok.strip_prefix('C') {
                    let p: Vec<&str> = rest.split(',').collect();
                    if p.len() != 5 {
                        return Err(bad(l));
                    }
                    let mask: CatMask = p[1].parse().map_err(|_| bad(l))?;
                    let ci = cat_masks.len();
                    cat_masks.push(mask);
                    Node::split(
                        p[0].parse().map_err(|_| bad(l))?,
                        0.0,
                        Some(ci),
                        p[2].parse().map_err(|_| bad(l))?,
                        p[3].parse().map_err(|_| bad(l))?,
                        p[4] != "0",
                    )
                } else {
                    let p: Vec<&str> = tok.strip_prefix('S').ok_or_else(|| bad(l))?.split(',').collect();
                    if p.len() != 4 && p.len() != 5 {
                        return Err(bad(l));
                    }
                    Node::split(
                        p[0].parse().map_err(|_| bad(l))?,
                        p[1].parse().map_err(|_| bad(l))?,
                        None,
                        p[2].parse().map_err(|_| bad(l))?,
                        p[3].parse().map_err(|_| bad(l))?,
                        p.get(4).is_none_or(|&v| v != "0"),
                    )
                });
            }
            trees.push(Tree::Standard { nodes, cat_masks });
        }
        let n_features = feature_names.len();
        if n_features == 0 {
            return Err("model has no features".into());
        }
        if gain.len() != n_features {
            return Err("gain length does not match features".into());
        }
        let has_vec_leaf = trees.first().is_some_and(|t| matches!(t, Tree::VectorLeaf { .. }));
        if objective == Objective::Multiclass {
            if n_classes < 2 {
                return Err("multiclass model requires classes >= 2".into());
            }
            if class_base.len() != n_classes {
                return Err("class_base length does not match classes".into());
            }
            if !has_vec_leaf && !trees.len().is_multiple_of(n_classes) {
                return Err("multiclass tree count must be a multiple of classes".into());
            }
        }
        for tree in &trees {
            match tree {
                Tree::Symmetric { levels, leaves } => {
                    if levels.len() > 20 || leaves.len() != (1usize << levels.len()) {
                        return Err("invalid symmetric tree depth/leaves".into());
                    }
                    if levels.iter().any(|lv| lv.feature >= n_features) {
                        return Err("symmetric tree feature index out of bounds".into());
                    }
                }
                Tree::Standard { nodes, cat_masks } | Tree::VectorLeaf { nodes, cat_masks, .. } => {
                    if let Tree::VectorLeaf { k, leaves, .. } = tree {
                        if *k == 0 || *k != n_classes || !leaves.len().is_multiple_of(*k) {
                            return Err("invalid vector_leaf dimensions".into());
                        }
                        let n_leaves = leaves.len() / *k;
                        for n in nodes {
                            if n.left == 0 {
                                let v = n.val();
                                if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || (v as usize) >= n_leaves {
                                    return Err("vector_leaf index out of bounds".into());
                                }
                            }
                        }
                    }
                    if nodes.is_empty() {
                        return Err("empty standard tree".into());
                    }
                    for n in nodes {
                        if n.left != 0 {
                            if (n.left as usize) >= nodes.len() || (n.right as usize) >= nodes.len() {
                                return Err("tree child index out of bounds".into());
                            }
                            if n.feature_idx() >= n_features {
                                return Err("tree feature index out of bounds".into());
                            }
                            if n.is_cat() && n.cat_idx() >= cat_masks.len() {
                                return Err("tree cat_mask index out of bounds".into());
                            }
                        }
                    }
                    // Проверка отсутствия циклов от корня `0` (DFS со статусами 0=unvisited, 1=visiting, 2=done).
                    let mut state = vec![0u8; nodes.len()];
                    let mut stack: Vec<(usize, bool)> = vec![(0, false)];
                    while let Some((u, exiting)) = stack.pop() {
                        if exiting {
                            state[u] = 2;
                            continue;
                        }
                        if state[u] == 1 {
                            return Err("cycle detected in tree".into());
                        }
                        if state[u] == 2 {
                            continue;
                        }
                        state[u] = 1;
                        stack.push((u, true));
                        let n = nodes[u];
                        if n.left != 0 {
                            stack.push((n.left as usize, false));
                            stack.push((n.right as usize, false));
                        }
                    }
                }
            }
        }
        let (flat_pool, flat_ranges) = build_flat_trees(&trees);
        Ok(Model {
            objective,
            feature_names,
            base,
            class_base,
            n_classes,
            trees,
            flat_pool,
            flat_ranges,
            gain,
            pool: std::sync::Arc::new(std::sync::OnceLock::new()),
        })
    }
}

/// Сколько потоков брать (не больше 8: дальше упираемся в память).
fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)
}

#[cfg(feature = "rayon")]
struct ThreadPool;

#[cfg(feature = "rayon")]
impl ThreadPool {
    fn new(_n_threads: usize) -> Self {
        ThreadPool
    }

    fn run<F: Fn(usize) + Sync>(&self, n_threads: usize, f: &F) {
        use rayon::prelude::*;
        let used = n_threads.min(rayon::current_num_threads()).max(1);
        if used <= 1 {
            f(0);
            return;
        }
        (0..used).into_par_iter().for_each(f);
    }
}

#[cfg(not(feature = "rayon"))]
struct PoolState {
    gen: usize,
    active: usize,
    used: usize,
    stop: bool,
    job: Option<&'static (dyn Fn(usize) + Sync)>,
    panic_payload: Option<Box<dyn std::any::Any + Send>>,
}

#[cfg(not(feature = "rayon"))]
struct PoolShared {
    state: std::sync::Mutex<PoolState>,
    cv_work: std::sync::Condvar,
    cv_done: std::sync::Condvar,
    gen_atomic: std::sync::atomic::AtomicUsize,
    active_atomic: std::sync::atomic::AtomicUsize,
    stop_atomic: std::sync::atomic::AtomicBool,
}

/// Постоянный пул потоков на время одного `train()` или `predict_batch()`, чтобы не создавать OS-потоки на каждом узле.
#[cfg(not(feature = "rayon"))]
struct ThreadPool {
    run_lock: std::sync::Mutex<()>,
    shared: std::sync::Arc<PoolShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

#[cfg(not(feature = "rayon"))]
impl ThreadPool {
    fn new(n_threads: usize) -> Self {
        let state = PoolState { gen: 0, active: 0, used: 0, stop: false, job: None, panic_payload: None };
        let shared = std::sync::Arc::new(PoolShared {
            state: std::sync::Mutex::new(state),
            cv_work: std::sync::Condvar::new(),
            cv_done: std::sync::Condvar::new(),
            gen_atomic: std::sync::atomic::AtomicUsize::new(0),
            active_atomic: std::sync::atomic::AtomicUsize::new(0),
            stop_atomic: std::sync::atomic::AtomicBool::new(false),
        });
        let n_workers = n_threads.saturating_sub(1);
        let mut workers = Vec::with_capacity(n_workers);
        for wid in 1..=n_workers {
            let sh = std::sync::Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                use std::sync::atomic::Ordering;
                let mut seen_gen = 0usize;
                loop {
                    let mut spins = 0u32;
                    while !sh.stop_atomic.load(Ordering::Acquire) && sh.gen_atomic.load(Ordering::Acquire) == seen_gen {
                        if spins < 512 {
                            std::hint::spin_loop();
                            spins += 1;
                            continue;
                        }
                        let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                        while !st.stop && st.gen == seen_gen {
                            st = sh.cv_work.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                        break;
                    }
                    let func = {
                        let st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                        if st.stop {
                            return;
                        }
                        if st.gen == seen_gen {
                            continue;
                        }
                        seen_gen = st.gen;
                        if wid < st.used { st.job } else { None }
                    };
                    if let Some(f) = func {
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(wid)));
                        let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                        if let Err(payload) = res {
                            if st.panic_payload.is_none() {
                                st.panic_payload = Some(payload);
                            }
                        }
                        st.active -= 1;
                        sh.active_atomic.store(st.active, Ordering::Release);
                        if st.active == 0 {
                            sh.cv_done.notify_one();
                        }
                    }
                }
            }));
        }
        ThreadPool { run_lock: std::sync::Mutex::new(()), shared, workers }
    }

    fn run<F: Fn(usize) + Sync>(&self, n_threads: usize, f: &F) {
        use std::sync::atomic::Ordering;
        let _run_guard = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        let used = n_threads.min(self.workers.len() + 1).max(1);
        if used <= 1 {
            f(0);
            return;
        }
        let dyn_f: &(dyn Fn(usize) + Sync) = f;
        // SAFETY: `RunGuard` гарантирует ожидание завершения всех воркеров (`st.active == 0`) и сброс `st.job`
        // до выхода из `run` даже при панике в `f(0)` или в любом воркере.
        let static_f: &'static (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(dyn_f) };
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.job = Some(static_f);
            st.used = used;
            st.active = used - 1;
            st.panic_payload = None;
            st.gen += 1;
            self.shared.active_atomic.store(st.active, Ordering::Release);
            self.shared.gen_atomic.store(st.gen, Ordering::Release);
            self.shared.cv_work.notify_all();
        }
        struct RunGuard<'a> {
            shared: &'a PoolShared,
            done: bool,
        }
        impl Drop for RunGuard<'_> {
            fn drop(&mut self) {
                if !self.done {
                    let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                    while st.active > 0 {
                        st = self.shared.cv_done.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    st.job = None;
                    st.panic_payload = None;
                }
            }
        }
        let mut guard = RunGuard { shared: &self.shared, done: false };
        f(0);
        let mut spins = 0u32;
        while self.shared.active_atomic.load(Ordering::Acquire) > 0 && spins < 512 {
            std::hint::spin_loop();
            spins += 1;
        }
        let worker_panic = {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.active > 0 {
                st = self.shared.cv_done.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.job = None;
            st.panic_payload.take()
        };
        guard.done = true;
        if let Some(payload) = worker_panic {
            std::panic::resume_unwind(payload);
        }
    }
}

#[cfg(not(feature = "rayon"))]
impl Drop for ThreadPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stop = true;
            self.shared.stop_atomic.store(true, std::sync::atomic::Ordering::Release);
            self.shared.cv_work.notify_all();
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

/// Быстрая табличная сигмоида с линейной интерполяцией для горячего цикла LambdaRank
/// (таблица 8 КБ целиком сидит в L1-кэше, точность ~1e-5 на [-12, 12]).
#[inline]
fn fast_sigmoid(x: f32) -> f32 {
    const N: usize = 2048;
    const LO: f32 = -12.0;
    const HI: f32 = 12.0;
    const INV_STEP: f32 = (N - 1) as f32 / (HI - LO);
    static TABLE: std::sync::OnceLock<[f32; N]> = std::sync::OnceLock::new();
    let tbl = TABLE.get_or_init(|| {
        let mut arr = [0.0f32; N];
        let step = (HI - LO) / (N - 1) as f32;
        for (i, slot) in arr.iter_mut().enumerate() {
            *slot = sigmoid(LO + i as f32 * step);
        }
        arr
    });
    if x <= LO {
        return 0.0;
    }
    if x >= HI {
        return 1.0;
    }
    let pos = (x - LO) * INV_STEP;
    let idx = (pos as usize).min(N - 2);
    let frac = pos - idx as f32;
    tbl[idx] + frac * (tbl[idx + 1] - tbl[idx])
}

/// Пороги корзин признака: значения ≤ edges[0] — корзина 0, и т. д.; последняя обычная — все
/// конечные значения выше, а `edges.len() + 1` зарезервирована под `NaN`.
fn bin_edges(values: &mut Vec<f32>, bins: usize) -> Vec<f32> {
    values.retain(|v| !v.is_nan());
    values.sort_unstable_by(f32::total_cmp);
    if values.len() <= 1 || values[0] == *values.last().unwrap() || bins <= 1 {
        return Vec::new();
    }
    // Для непрерывных распределений точные порядковые квантили не теряют границы после dedup().
    let mut edges: Vec<f32> = (1..bins).map(|i| values[i * values.len() / bins]).collect();
    edges.dedup();
    if edges.len() + 1 == bins {
        return edges;
    }
    // При частых повторах/всплесках переходим на частотную нарезку по уникальным значениям.
    let mut distinct: Vec<(f32, usize)> = Vec::new();
    for &v in values.iter() {
        if let Some(last) = distinct.last_mut() {
            if last.0 == v {
                last.1 += 1;
                continue;
            }
        }
        distinct.push((v, 1));
    }
    if distinct.len() <= bins {
        return distinct.windows(2).map(|w| (w[0].0 + w[1].0) * 0.5).collect();
    }
    let mut edges = Vec::with_capacity(bins - 1);
    let mut rest_n = values.len();
    let mut rest_bins = bins;
    let mut acc = 0usize;
    for i in 0..distinct.len() - 1 {
        if rest_bins <= 1 {
            break;
        }
        let (v, cnt) = distinct[i];
        let next_v = distinct[i + 1].0;
        let rem_unique = distinct.len() - 1 - i;
        let thresh = (rest_n / rest_bins).max(1);
        acc += cnt;
        if acc >= thresh || rem_unique < rest_bins {
            edges.push((v + next_v) * 0.5);
            rest_n -= acc;
            acc = 0;
            rest_bins -= 1;
        }
    }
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
                    let rho = fast_sigmoid(-(s[i] - s[j]));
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
    train_inner(data, None, objective, params, feature_names, 0, TrainOptions::default())
}

/// Обучает модель с дополнительными опциями (веса примеров, категориальные признаки).
pub fn train_with_options(
    data: &Dataset,
    objective: Objective,
    params: &Params,
    feature_names: &[&str],
    options: TrainOptions<'_>,
) -> Model {
    train_inner(data, None, objective, params, feature_names, 0, options)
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
    train_inner(data, Some(val), objective, params, feature_names, patience.max(1), TrainOptions::default())
}

fn eval_loss(objective: Objective, val: &Dataset, pred: &[f32], n_classes: usize, huber_delta: f32, quantile: f32) -> f32 {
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
        Objective::Huber => {
            let d = huber_delta.max(1e-6);
            let sum: f32 = val
                .y
                .iter()
                .zip(pred.iter())
                .map(|(&y, &p)| {
                    let r = p - y;
                    d * d * ((1.0 + (r / d).powi(2)).sqrt() - 1.0)
                })
                .sum();
            sum / val.n().max(1) as f32
        }
        Objective::Quantile => {
            let q = quantile.clamp(0.01, 0.99);
            let sum: f32 = val
                .y
                .iter()
                .zip(pred.iter())
                .map(|(&y, &p)| {
                    let r = y - p;
                    if r >= 0.0 { q * r } else { (q - 1.0) * r }
                })
                .sum();
            sum / val.n().max(1) as f32
        }
        Objective::LambdaRank => -ndcg_at(pred, &val.y, &val.groups, 3),
        Objective::Multiclass => {
            let eps = 1e-7f32;
            let mut sum = 0.0f32;
            for i in 0..val.n() {
                let logits = &pred[i * n_classes..(i + 1) * n_classes];
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp_s: f32 = logits.iter().map(|&v| (v - max_l).exp()).sum();
                let target = (val.y[i] as usize).min(n_classes - 1);
                let p = ((logits[target] - max_l).exp() / exp_s.max(1e-12)).max(eps);
                sum -= p.ln();
            }
            sum / val.n().max(1) as f32
        }
    }
}

fn cat_bin(v: f32, max_cat: usize) -> u8 {
    if v.is_nan() {
        max_cat as u8
    } else {
        let c = v as i64;
        if c >= 0 && (c as usize) < max_cat { c as u8 } else { max_cat as u8 }
    }
}

fn train_inner(
    data: &Dataset,
    val: Option<&Dataset>,
    objective: Objective,
    params: &Params,
    feature_names: &[&str],
    patience: usize,
    options: TrainOptions<'_>,
) -> Model {
    let (n, d) = (data.n(), data.d);
    assert_eq!(data.x.len(), n * d, "x must hold n × d values");
    assert_eq!(feature_names.len(), d, "one name per feature");
    if !options.weights.is_empty() {
        assert_eq!(options.weights.len(), n, "weights must have length n");
    }
    if !options.categorical.is_empty() {
        assert_eq!(options.categorical.len(), d, "categorical must have length d");
    }
    if objective == Objective::LambdaRank {
        assert_eq!(data.groups.iter().sum::<usize>(), n, "group sizes must add up to n");
    }
    let n_classes = if objective == Objective::Multiclass {
        let k = data.y.iter().map(|&v| v as usize).max().unwrap_or(0) + 1;
        assert!(k >= 2, "Multiclass requires at least 2 classes (0..K-1)");
        k
    } else {
        1
    };
    let is_cat = |f: usize| options.categorical.get(f).copied().unwrap_or(false);

    // корзины: x_bin[i * d + f] — номер корзины признака f у примера i (последняя корзина — NaN)
    let max_bins = params.bins.min(254);
    let mut cat_counts = vec![0usize; d];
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
                        if is_cat(f) {
                            *dst = Some(Vec::new());
                        } else {
                            let step = if n > 131_072 { (n / 65_536).max(1) } else { 1 };
                            let mut col: Vec<f32> = (0..n).step_by(step).map(|i| data.x[i * d + f]).collect();
                            *dst = Some(bin_edges(&mut col, max_bins));
                        }
                    }
                });
            }
        });
        out.into_iter().map(|e| e.unwrap()).collect()
    } else {
        (0..d)
            .map(|f| {
                if is_cat(f) {
                    Vec::new()
                } else {
                    let step = if n > 131_072 { (n / 65_536).max(1) } else { 1 };
                    bin_edges(&mut (0..n).step_by(step).map(|i| data.x[i * d + f]).collect(), max_bins)
                }
            })
            .collect()
    };
    for f in 0..d {
        if is_cat(f) {
            let mut m = 0usize;
            for i in 0..n {
                let v = data.x[i * d + f];
                if !v.is_nan() && v >= 0.0 {
                    m = m.max(v as usize + 1);
                }
            }
            cat_counts[f] = m.clamp(2, 254);
        }
    }
    let mut x_bin = vec![0u8; n * d];
    if n >= 8192 {
        let t = threads();
        let rows_per = n.div_ceil(t);
        std::thread::scope(|sc| {
            for (c_idx, chunk) in x_bin.chunks_mut(rows_per * d).enumerate() {
                let row0 = c_idx * rows_per;
                let x_slice = &data.x[row0 * d..row0 * d + chunk.len()];
                let edges_ref = &edges;
                let cats_ref = &cat_counts;
                sc.spawn(move || {
                    for (k, dst) in chunk.iter_mut().enumerate() {
                        let f = k % d;
                        *dst = if cats_ref[f] > 0 {
                            cat_bin(x_slice[k], cats_ref[f])
                        } else {
                            bin_of(&edges_ref[f], x_slice[k])
            };
                    }
                });
            }
        });
    } else {
        for (k, dst) in x_bin.iter_mut().enumerate() {
            let f = k % d;
            *dst = if cat_counts[f] > 0 {
                cat_bin(data.x[k], cat_counts[f])
            } else {
                bin_of(&edges[f], data.x[k])
            };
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
    let n_bins: Vec<usize> = (0..d)
        .map(|f| if cat_counts[f] > 0 { cat_counts[f] + 1 } else { edges[f].len() + 2 })
        .collect();
    let efb = EfbPlan::build(n, d, &x_col, &edges, &n_bins, &cat_counts);
    let hist_x_bin: Vec<u8>;
    let hist_x_col_buf: Vec<u8>;
    let (hist_x_ref, hist_x_col_ref, hist_d, bins) = if let Some(ref plan) = efb {
        hist_x_bin = plan.pack_rows(&x_col, n);
        hist_x_col_buf = plan.pack_cols(&x_col, n);
        let b = Bins::new(&plan.bundle_bins);
        (hist_x_bin.as_slice(), hist_x_col_buf.as_slice(), plan.bundle_bins.len(), b)
    } else {
        (x_bin.as_slice(), x_col.as_slice(), d, Bins::new(&n_bins))
    };
    let has_weights = !options.weights.is_empty();

    let base = match objective {
        Objective::Logistic => {
            let (mut sw, mut sy) = (0.0f64, 0.0f64);
            for i in 0..n {
                let w = if has_weights { options.weights[i] as f64 } else { 1.0 };
                sw += w;
                sy += w * data.y[i] as f64;
            }
            let p = (sy / sw.max(1e-12)).clamp(1e-4, 1.0 - 1e-4) as f32;
            (p / (1.0 - p)).ln()
        }
        Objective::LambdaRank | Objective::Multiclass => 0.0,
        Objective::Regression | Objective::Huber => {
            let (mut sw, mut sy) = (0.0f64, 0.0f64);
            for i in 0..n {
                let w = if has_weights { options.weights[i] as f64 } else { 1.0 };
                sw += w;
                sy += w * data.y[i] as f64;
            }
            (sy / sw.max(1e-12)) as f32
        }
        Objective::Quantile => {
            let q = params.quantile.clamp(0.01, 0.99);
            let mut vals: Vec<(f32, f64)> = (0..n)
                .filter(|&i| !data.y[i].is_nan())
                .map(|i| (data.y[i], if has_weights { options.weights[i].max(0.0) as f64 } else { 1.0 }))
                .collect();
            if vals.is_empty() {
                0.0
            } else {
                vals.sort_by(|a, b| a.0.total_cmp(&b.0));
                let total_w: f64 = vals.iter().map(|x| x.1).sum();
                if total_w <= 0.0 {
                    let idx = ((vals.len() - 1) as f32 * q).round() as usize;
                    vals[idx].0
                } else {
                    let target = q as f64 * total_w;
                    let mut cum = 0.0f64;
                    let mut out = vals.last().unwrap().0;
                    for &(yv, w) in &vals {
                        cum += w;
                        if cum >= target {
                            out = yv;
                            break;
                        }
                    }
                    out
                }
            }
        }
    };
    let class_base: Vec<f32> = if objective == Objective::Multiclass {
        let mut counts = vec![0.0f64; n_classes];
        let mut total_w = 0.0f64;
        for i in 0..n {
            let w = if has_weights { options.weights[i] as f64 } else { 1.0 };
            let c = (data.y[i] as usize).min(n_classes - 1);
            counts[c] += w;
            total_w += w;
        }
        let denom = total_w.max(1e-12);
        counts.iter().map(|&cnt| (cnt / denom).max(1e-6).ln() as f32).collect()
    } else {
        Vec::new()
    };
    let mut pred = vec![base; n * n_classes];
    if objective == Objective::Multiclass {
        for i in 0..n {
            pred[i * n_classes..(i + 1) * n_classes].copy_from_slice(&class_base);
        }
    }
    let (mut g, mut h) = if objective == Objective::LambdaRank {
        (vec![0f32; n], vec![0f32; n])
    } else {
        (Vec::new(), Vec::new())
    };
    let mut trees = Vec::with_capacity(params.trees * n_classes);
    let mut gain_by_feature = vec![0f64; d];
    let mut rng = Rng::new(params.seed);
    // начало каждой группы: подвыборка у LambdaRank — целыми группами (пары — внутри групп)
    let units: Vec<(usize, usize)> = match objective {
        Objective::LambdaRank => data.groups.iter().scan(0, |s, &len| { *s += len; Some((*s - len, *s)) }).collect(),
        Objective::Logistic | Objective::Regression | Objective::Huber | Objective::Quantile | Objective::Multiclass => (0..n).map(|i| (i, i + 1)).collect(),
    };
    let mut in_sample = vec![true; n];
    let use_goss = params.goss_top < 1.0 && params.goss_other > 0.0 && units.len() >= 16 && objective != Objective::Multiclass;
    let use_mvs = !use_goss && params.mvs && params.subsample < 1.0 && units.len() >= 16 && objective != Objective::Multiclass;
    let mut unit_order: Vec<usize> = (0..units.len()).collect();
    let mut unit_scores: Vec<f32> = vec![0.0; units.len()];
    let rank_tables = (objective == Objective::LambdaRank).then(|| RankTables::new(&data.y, &data.groups));
    let pool = ThreadPool::new(threads());
    let mut val_pred = val.map(|v| {
        let mut vp = vec![base; v.n() * n_classes];
        if objective == Objective::Multiclass {
            for i in 0..v.n() {
                vp[i * n_classes..(i + 1) * n_classes].copy_from_slice(&class_base);
            }
        }
        vp
    });
    let mut best_loss = f32::INFINITY;
    let mut best_iters = 0usize;
    let mut best_gain = vec![0.0f64; d];
    let mut stale = 0usize;

    let mut rows: Vec<u32> = Vec::with_capacity(n);
    let mut spare: Vec<u32> = Vec::with_capacity(n);
    let mut gh: Vec<(f32, f32)> = vec![(0.0, 0.0); n];
    let hscratch = HistScratch::new(threads(), bins.total);
    let mut probs_buf = if objective == Objective::Multiclass { vec![0.0f32; n * n_classes] } else { Vec::new() };
    let mut class_pred = if objective == Objective::Multiclass { vec![0.0f32; n] } else { Vec::new() };

    #[cfg(target_arch = "x86_64")]
    let use_gh_row = objective == Objective::Multiclass && params.vector_leaf && n_classes <= 8 && is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_gh_row = false;
    let mut gh_row = if use_gh_row { vec![0.0f32; n * 16] } else { Vec::new() };
    let mut gh_k = if objective == Objective::Multiclass && params.vector_leaf && !use_gh_row {
        vec![vec![(0.0f32, 0.0f32); n]; n_classes]
    } else {
        Vec::new()
    };
    let use_vec_leaf = objective == Objective::Multiclass && params.vector_leaf;
    let tree_stride = if use_vec_leaf { 1 } else { n_classes };

    for iter_idx in 0..params.trees {
        let mut features: Vec<bool> = (0..d).map(|_| params.colsample >= 1.0 || rng.next() < params.colsample).collect();
        if !features.contains(&true) {
            features[(rng.next() * d as f32) as usize % d.max(1)] = true;
        }
        let cols = Columns {
            x_bin: hist_x_ref,
            hist_x_col: hist_x_col_ref,
            x_col: &x_col,
            d: hist_d,
            orig_d: d,
            bins: &bins,
            orig_n_bins: &n_bins,
            edges: &edges,
            cat_counts: &cat_counts,
            efb: efb.as_ref(),
        };

        if objective == Objective::Multiclass {
            let softmax_chunk = |pred_c: &[f32], probs_c: &mut [f32]| {
                for (logits, dst) in pred_c.chunks_exact(n_classes).zip(probs_c.chunks_exact_mut(n_classes)) {
                    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for c in 0..n_classes {
                        let e = (logits[c] - max_l).exp();
                        dst[c] = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum.max(1e-12);
                    for v in dst.iter_mut() {
                        *v *= inv;
                    }
                }
            };
            if n >= 16384 {
                let t = threads();
                let chunk = n.div_ceil(t);
                let slices: Vec<std::sync::Mutex<&mut [f32]>> =
                    probs_buf.chunks_mut(chunk * n_classes).map(std::sync::Mutex::new).collect();
                pool.run(slices.len(), &|wid| {
                    let row0 = wid * chunk;
                    let mut probs_c = slices[wid].lock().unwrap();
                    let pred_c = &pred[row0 * n_classes..row0 * n_classes + probs_c.len()];
                    softmax_chunk(pred_c, &mut probs_c);
                });
            } else {
                softmax_chunk(&pred, &mut probs_buf);
            }
            let k_factor = (n_classes - 1) as f32 / n_classes as f32;
            if use_vec_leaf {
                if use_gh_row {
                    let fill_row = |r0: usize, len: usize, dst: &mut [f32]| {
                        for k_i in 0..len {
                            let i = r0 + k_i;
                            let w = if has_weights { options.weights[i] } else { 1.0 };
                            let yi = data.y[i] as usize;
                            let p_row = &probs_buf[i * n_classes..(i + 1) * n_classes];
                            let d_row = &mut dst[k_i * 16..(k_i + 1) * 16];
                            for c in 0..n_classes {
                                let pr = p_row[c];
                                let target = if yi == c { 1.0 } else { 0.0 };
                                d_row[c] = (pr - target) * w;
                                d_row[8 + c] = (2.0 * pr * (1.0 - pr) * k_factor).max(1e-6) * w;
                            }
                        }
                    };
                    if n >= 16384 {
                        let t = threads();
                        let chunk = n.div_ceil(t);
                        let slices: Vec<std::sync::Mutex<&mut [f32]>> =
                            gh_row.chunks_mut(chunk * 16).map(std::sync::Mutex::new).collect();
                        pool.run(slices.len(), &|wid| {
                            let r0 = wid * chunk;
                            let mut dst = slices[wid].lock().unwrap();
                            let len = dst.len() / 16;
                            fill_row(r0, len, &mut dst);
                        });
                    } else {
                        fill_row(0, n, &mut gh_row);
                    }
                } else if n >= 16384 {
                    let t = threads();
                    let chunk = n.div_ceil(t);
                    #[derive(Clone, Copy)]
                    struct GhKPtr(*mut (f32, f32));
                    // SAFETY: каждый поток пишет в свой диапазон `r0..r0+len` каждого `gh_k[c]`.
                    unsafe impl Send for GhKPtr {}
                    // SAFETY: каждый поток пишет в свой диапазон `r0..r0+len` каждого `gh_k[c]`.
                    unsafe impl Sync for GhKPtr {}
                    let ptrs: Vec<GhKPtr> = gh_k.iter_mut().map(|v| GhKPtr(v.as_mut_ptr())).collect();
                    let used = n.div_ceil(chunk);
                    pool.run(used, &|wid| {
                        let r0 = wid * chunk;
                        let len = (n - r0).min(chunk);
                        for (c, ptr) in ptrs.iter().enumerate() {
                            // SAFETY: непересекающиеся диапазоны `r0..r0+len` для каждого потока.
                            let dst = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(r0), len) };
                            for (k_i, slot) in dst.iter_mut().enumerate().take(len) {
                                let i = r0 + k_i;
                                let pr = probs_buf[i * n_classes + c];
                                let target = if (data.y[i] as usize) == c { 1.0 } else { 0.0 };
                                let w = if has_weights { options.weights[i] } else { 1.0 };
                                *slot = ((pr - target) * w, (2.0 * pr * (1.0 - pr) * k_factor).max(1e-6) * w);
                            }
                        }
                    });
                } else {
                    for c in 0..n_classes {
                        for i in 0..n {
                            let p = probs_buf[i * n_classes + c];
                            let target = if (data.y[i] as usize) == c { 1.0 } else { 0.0 };
                            let w = if has_weights { options.weights[i] } else { 1.0 };
                            gh_k[c][i] = ((p - target) * w, (2.0 * p * (1.0 - p) * k_factor).max(1e-6) * w);
                        }
                    }
                }
                rows.clear();
                if params.subsample < 1.0 {
                    for &(a, b) in &units {
                        let take = rng.next() < params.subsample;
                        in_sample[a..b].fill(take);
                        if take {
                            rows.extend(a as u32..b as u32);
                        }
                    }
                } else {
                    rows.extend(0..n as u32);
                }
                let ctx = TreeCtx {
                    pool: &pool,
                    hscratch: &hscratch,
                    c: &cols,
                    gh: &gh,
                    p: params,
                    features: &features,
                    monotone: options.monotone_constraints,
                    tree_seed: params.seed ^ ((trees.len() as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                };
                let vec_gh = if use_gh_row {
                    VecGh::Row8(&gh_row, n_classes, n)
                } else {
                    VecGh::PerClass(&gh_k)
                };
                let tree = grow_vector_leaf(&ctx, vec_gh, &mut rows, &mut spare, &mut gain_by_feature, &mut pred);
                if params.subsample < 1.0 {
                    for i in (0..n).filter(|&i| !in_sample[i]) {
                        tree.predict_vec(data.row(i), &mut pred[i * n_classes..(i + 1) * n_classes]);
                    }
                }
                trees.push(tree);
            } else {
            for c in 0..n_classes {
                if n >= 16384 {
                    let t = threads();
                    let chunk = n.div_ceil(t);
                    #[derive(Clone, Copy)]
                    struct SyncPair(*mut (f32, f32), *mut f32);
                    // SAFETY: каждый поток пишет в непересекающиеся диапазоны `gh` и `class_pred`.
                    unsafe impl Send for SyncPair {}
                    // SAFETY: каждый поток пишет в непересекающиеся диапазоны `gh` и `class_pred`.
                    unsafe impl Sync for SyncPair {}
                    let sp = SyncPair(gh.as_mut_ptr(), class_pred.as_mut_ptr());
                    let used = n.div_ceil(chunk);
                    pool.run(used, &|wid| {
                        let p = sp;
                        let r0 = wid * chunk;
                        let len = (n - r0).min(chunk);
                        // SAFETY: непересекающиеся диапазоны `gh[r0..r0+len]` и `class_pred[r0..r0+len]`.
                        let gh_c = unsafe { std::slice::from_raw_parts_mut(p.0.add(r0), len) };
                        // SAFETY: `p.1` указывает на `class_pred`, диапазон `r0..r0+len` не пересекается с другими потоками.
                        let cp_c = unsafe { std::slice::from_raw_parts_mut(p.1.add(r0), len) };
                        for k in 0..len {
                            let i = r0 + k;
                            let pr = probs_buf[i * n_classes + c];
                            let target = if (data.y[i] as usize) == c { 1.0 } else { 0.0 };
                            let w = if has_weights { options.weights[i] } else { 1.0 };
                            gh_c[k] = ((pr - target) * w, (2.0 * pr * (1.0 - pr) * k_factor).max(1e-6) * w);
                            cp_c[k] = pred[i * n_classes + c];
                        }
                    });
                } else {
                    for i in 0..n {
                        let p = probs_buf[i * n_classes + c];
                        let target = if (data.y[i] as usize) == c { 1.0 } else { 0.0 };
                        let w = if has_weights { options.weights[i] } else { 1.0 };
                        gh[i] = ((p - target) * w, (2.0 * p * (1.0 - p) * k_factor).max(1e-6) * w);
                        class_pred[i] = pred[i * n_classes + c];
                    }
                }
                rows.clear();
                if params.subsample < 1.0 {
                    for &(a, b) in &units {
                        let take = rng.next() < params.subsample;
                        in_sample[a..b].fill(take);
                        if take {
                            rows.extend(a as u32..b as u32);
                        }
                    }
                } else {
                    rows.extend(0..n as u32);
                }
                let ctx = TreeCtx {
                    pool: &pool,
                    hscratch: &hscratch,
                    c: &cols,
                    gh: &gh,
                    p: params,
                    features: &features,
                    monotone: options.monotone_constraints,
                    tree_seed: params.seed ^ ((trees.len() as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            };
                let tree = grow_tree(&ctx, &mut rows, &mut spare, &mut gain_by_feature, &mut class_pred);
                if params.subsample < 1.0 {
                    for i in (0..n).filter(|&i| !in_sample[i]) {
                        class_pred[i] += tree.predict(data.row(i));
                    }
                }
                for i in 0..n {
                    pred[i * n_classes + c] = class_pred[i];
                }
                trees.push(tree);
            }
            }
        } else {
            match objective {
                Objective::Logistic => {
                    for i in 0..n {
                        let p = sigmoid(pred[i]);
                        let w = if has_weights { options.weights[i] } else { 1.0 };
                        gh[i] = ((p - data.y[i]) * w, (p * (1.0 - p)).max(1e-6) * w);
                    }
                }
                Objective::LambdaRank => {
                    g.fill(0.0);
                    h.fill(0.0);
                    lambdarank_grads(&pool, &pred, &data.y, &data.groups, rank_tables.as_ref().unwrap(), &mut g, &mut h);
                    for i in 0..n {
                        let w = if has_weights { options.weights[i] } else { 1.0 };
                        gh[i] = (g[i] * w, h[i] * w);
                    }
                }
                Objective::Regression => {
                    for i in 0..n {
                        let w = if has_weights { options.weights[i] } else { 1.0 };
                        gh[i] = ((pred[i] - data.y[i]) * w, w.max(1e-6));
                    }
                }
                Objective::Huber => {
                    let delta = params.huber_delta.max(1e-4);
                    for i in 0..n {
                        let w = if has_weights { options.weights[i] } else { 1.0 };
                        let r = pred[i] - data.y[i];
                        let q = 1.0 + (r / delta).powi(2);
                        let qs = q.sqrt();
                        gh[i] = ((r / qs) * w, (1.0 / (q * qs)).max(1e-6) * w);
                    }
                }
                Objective::Quantile => {
                    let q = params.quantile.clamp(0.01, 0.99);
                    for i in 0..n {
                        let w = if has_weights { options.weights[i] } else { 1.0 };
                        let r = data.y[i] - pred[i];
                        let grad = if r > 0.0 { -q } else if r < 0.0 { 1.0 - q } else { 0.0 };
                        gh[i] = (grad * w, w.max(1e-6));
                    }
                }
                Objective::Multiclass => unreachable!(),
            }
            rows.clear();
            if use_goss {
                in_sample.fill(false);
                let top_k = ((units.len() as f32 * params.goss_top).round() as usize).clamp(1, units.len() - 1);
                let other_rate = params.goss_other.clamp(1e-4, 1.0);
                let weight = (1.0 - params.goss_top) / other_rate;
                for (u, &(a, b)) in units.iter().enumerate() {
                    unit_scores[u] = gh[a..b].iter().map(|v| v.0.abs()).sum();
                }
                unit_order.select_nth_unstable_by(top_k - 1, |&u1, &u2| unit_scores[u2].total_cmp(&unit_scores[u1]));
                for &u in &unit_order[..top_k] {
                    let (a, b) = units[u];
                    in_sample[a..b].fill(true);
                    rows.extend(a as u32..b as u32);
                }
                for &u in &unit_order[top_k..] {
                    if rng.next() < other_rate {
                        let (a, b) = units[u];
                        in_sample[a..b].fill(true);
                        for slot in &mut gh[a..b] {
                            slot.0 *= weight;
                            slot.1 *= weight;
                        }
                        rows.extend(a as u32..b as u32);
                    }
                }
            } else if use_mvs {
                in_sample.fill(false);
                let target = (units.len() as f32 * params.subsample).clamp(1.0, units.len() as f32 - 1.0);
                let mu = params.mvs_reg.max(0.0);
                let mut sum_s = 0.0f32;
                let mut max_s = 0.0f32;
                for (u, &(a, b)) in units.iter().enumerate() {
                    let s: f32 = gh[a..b].iter().map(|&(gv, hv)| (gv * gv + mu * hv * hv).sqrt()).sum();
                    unit_scores[u] = s;
                    sum_s += s;
                    max_s = max_s.max(s);
                }
                if max_s <= 1e-12 {
                    for &(a, b) in &units {
                        if rng.next() < params.subsample {
                            in_sample[a..b].fill(true);
                            rows.extend(a as u32..b as u32);
                        }
                    }
                } else {
                    let tau = if sum_s / max_s >= target {
                        sum_s / target
                    } else {
                        let (mut lo, mut hi) = (0.0f32, max_s);
                        for _ in 0..20 {
                            let mid = 0.5 * (lo + hi);
                            let exp: f32 = unit_scores.iter().map(|&s| (s / mid).min(1.0)).sum();
                            if exp > target { lo = mid; } else { hi = mid; }
                        }
                        hi.max(1e-12)
            };
                    for (u, &(a, b)) in units.iter().enumerate() {
                        let s = unit_scores[u];
                        if s >= tau {
                            in_sample[a..b].fill(true);
                            rows.extend(a as u32..b as u32);
                        } else {
                            let p = (s / tau).max(0.05);
                            if rng.next() < p {
                                let w = 1.0 / p;
                                in_sample[a..b].fill(true);
                                for slot in &mut gh[a..b] {
                                    slot.0 *= w;
                                    slot.1 *= w;
                                }
                                rows.extend(a as u32..b as u32);
                            }
                        }
                    }
                }
            } else if params.subsample < 1.0 {
                for &(a, b) in &units {
                    let take = rng.next() < params.subsample;
                    in_sample[a..b].fill(take);
                    if take {
                        rows.extend(a as u32..b as u32);
                    }
                }
            } else {
                rows.extend(0..n as u32);
            }
            let ctx = TreeCtx {
                pool: &pool,
                hscratch: &hscratch,
                c: &cols,
                gh: &gh,
                p: params,
                features: &features,
                monotone: options.monotone_constraints,
                tree_seed: params.seed ^ ((iter_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            };
            let tree = grow_tree(&ctx, &mut rows, &mut spare, &mut gain_by_feature, &mut pred);
            // строки вне подвыборки — обычным проходом по дереву (для больших данных — параллельно)
            if use_goss || use_mvs || params.subsample < 1.0 {
                if n >= 8192 {
                    let t = threads();
                    let chunk = n.div_ceil(t);
                    let slices: Vec<std::sync::Mutex<&mut [f32]>> =
                        pred.chunks_mut(chunk).map(std::sync::Mutex::new).collect();
                    let tree_ref = &tree;
                    pool.run(slices.len(), &|wid| {
                        let row0 = wid * chunk;
                        let mut pred_chunk = slices[wid].lock().unwrap();
                        let in_slice = &in_sample[row0..row0 + pred_chunk.len()];
                        let x_slice = &data.x[row0 * d..(row0 + pred_chunk.len()) * d];
                        for (k, p_dst) in pred_chunk.iter_mut().enumerate() {
                            if !in_slice[k] {
                                *p_dst += tree_ref.predict(&x_slice[k * d..(k + 1) * d]);
                            }
                        }
                    });
                } else {
                    for i in (0..n).filter(|&i| !in_sample[i]) {
                        pred[i] += tree.predict(data.row(i));
                    }
                }
            }
            trees.push(tree);
        }

        if let (Some(vdata), Some(vp)) = (val, val_pred.as_mut()) {
            let start_t = iter_idx * tree_stride;
            if use_vec_leaf {
                let t = &trees[start_t];
                for i in 0..vdata.n() {
                    t.predict_vec(vdata.row(i), &mut vp[i * n_classes..(i + 1) * n_classes]);
                }
            } else {
                for c in 0..n_classes {
                    let t = &trees[start_t + c];
                    for i in 0..vdata.n() {
                        vp[i * n_classes + c] += t.predict(vdata.row(i));
                    }
                }
            }
            let loss = eval_loss(objective, vdata, vp, n_classes, params.huber_delta, params.quantile);
            if loss < best_loss - 1e-6 {
                best_loss = loss;
                best_iters = iter_idx + 1;
                best_gain.copy_from_slice(&gain_by_feature);
                stale = 0;
            } else {
                stale += 1;
                if stale >= patience {
                    trees.truncate(best_iters.max(1) * tree_stride);
                    if best_iters > 0 {
                        gain_by_feature.copy_from_slice(&best_gain);
                    }
                    break;
                }
            }
        }
    }
    if val.is_some() && best_iters > 0 && trees.len() > best_iters * tree_stride {
        trees.truncate(best_iters * tree_stride);
        gain_by_feature.copy_from_slice(&best_gain);
    }
    let pool_cell = std::sync::OnceLock::new();
    let _ = pool_cell.set(pool);
    let (flat_pool, flat_ranges) = build_flat_trees(&trees);
    Model {
        objective,
        feature_names: feature_names.iter().map(|s| s.to_string()).collect(),
        base,
        class_base,
        n_classes,
        trees,
        flat_pool,
        flat_ranges,
        gain: gain_by_feature,
        pool: std::sync::Arc::new(pool_cell),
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

type Hist = Vec<(f32, f32)>;

/// Скретч-арена гистограмм для всех потоков и переиспользования буферов `Hist` (создаётся один раз на `train`).
struct HistScratch {
    per_thread: Vec<std::sync::Mutex<Vec<Hist>>>,
    free_hists: std::sync::Mutex<Vec<Hist>>,
    bins_total: usize,
}

impl HistScratch {
    fn new(n_threads: usize, bins_total: usize) -> Self {
        let per_thread = (0..n_threads).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        HistScratch { per_thread, free_hists: std::sync::Mutex::new(Vec::new()), bins_total }
    }

    fn take(&self, zero: bool) -> Hist {
        if let Some(mut h) = self.free_hists.lock().unwrap().pop() {
            if zero {
                h.fill((0.0, 0.0));
            }
            return h;
        }
        vec![(0.0, 0.0); self.bins_total]
    }

    fn put(&self, h: Hist) {
        self.free_hists.lock().unwrap().push(h);
    }
}

/// Гистограмма (Σg, Σh) в `f32` по строкам (8 байт на корзину).
fn histogram_into(x_bin: &[u8], d: usize, bins: &Bins, gh: &[(f32, f32)], rows: &[u32], hist: &mut [(f32, f32)]) {
    let offsets = &bins.offset;
    for &i in rows {
        let i = i as usize;
        let (gi, hi) = gh[i];
        let row_bins = &x_bin[i * d..(i + 1) * d];
        for (&off, &b) in offsets.iter().zip(row_bins.iter()) {
            let c = &mut hist[off + b as usize];
            c.0 += gi;
            c.1 += hi;
        }
    }
}

#[inline]
fn sub_hist(dst: &mut [(f32, f32)], src: &[(f32, f32)]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: `dst` и `src` имеют одинаковую длину, указатели валидны для чтения/записи `f32`.
        unsafe { sub_hist_avx2(dst, src) };
        return;
    }
    for (pa, sb) in dst.iter_mut().zip(src) {
        pa.0 -= sb.0;
        pa.1 -= sb.1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sub_hist_avx2(dst: &mut [(f32, f32)], src: &[(f32, f32)]) {
    use std::arch::x86_64::*;
    let len = dst.len().min(src.len()) * 2;
    let dp = dst.as_mut_ptr() as *mut f32;
    let sp = src.as_ptr() as *const f32;
    let mut i = 0usize;
    while i + 8 <= len {
        let a = _mm256_loadu_ps(dp.add(i));
        let b = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_sub_ps(a, b));
        i += 8;
    }
    while i < len {
        *dp.add(i) -= *sp.add(i);
        i += 1;
    }
}

#[inline]
fn add_hist(dst: &mut [(f32, f32)], src: &[(f32, f32)]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: `dst` и `src` имеют одинаковую длину, указатели валидны для чтения/записи `f32`.
        unsafe { add_hist_avx2(dst, src) };
        return;
    }
    for (o, v) in dst.iter_mut().zip(src) {
        o.0 += v.0;
        o.1 += v.1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_hist_avx2(dst: &mut [(f32, f32)], src: &[(f32, f32)]) {
    use std::arch::x86_64::*;
    let len = dst.len().min(src.len()) * 2;
    let dp = dst.as_mut_ptr() as *mut f32;
    let sp = src.as_ptr() as *const f32;
    let mut i = 0usize;
    while i + 8 <= len {
        let a = _mm256_loadu_ps(dp.add(i));
        let b = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_add_ps(a, b));
        i += 8;
    }
    while i < len {
        *dp.add(i) += *sp.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reduce4_hist64_avx2(
    h0: &[(f32, f32); 64],
    h1: &[(f32, f32); 64],
    h2: &[(f32, f32); 64],
    h3: &[(f32, f32); 64],
    out: &mut [(f32, f32)],
) {
    use std::arch::x86_64::*;
    let p0 = h0.as_ptr() as *const f32;
    let p1 = h1.as_ptr() as *const f32;
    let p2 = h2.as_ptr() as *const f32;
    let p3 = h3.as_ptr() as *const f32;
    let dp = out.as_mut_ptr() as *mut f32;
    let len = out.len() * 2;
    let mut i = 0usize;
    while i + 8 <= len {
        let s01 = _mm256_add_ps(_mm256_loadu_ps(p0.add(i)), _mm256_loadu_ps(p1.add(i)));
        let s23 = _mm256_add_ps(_mm256_loadu_ps(p2.add(i)), _mm256_loadu_ps(p3.add(i)));
        _mm256_storeu_ps(dp.add(i), _mm256_add_ps(s01, s23));
        i += 8;
    }
    while i < len {
        *dp.add(i) = *p0.add(i) + *p1.add(i) + *p2.add(i) + *p3.add(i);
        i += 1;
    }
}

/// Построение гистограммы по одному столбцу `x_col` (в L1 + 4 аккумулятора против store-to-load конфликтов).
fn histogram_col_into(col: &[u8], gh: &[(f32, f32)], rows: &[u32], out: &mut [(f32, f32)]) {
    let nb = out.len();
    if nb <= 64 {
        let mut h0 = [(0.0f32, 0.0f32); 64];
        let mut h1 = [(0.0f32, 0.0f32); 64];
        let mut h2 = [(0.0f32, 0.0f32); 64];
        let mut h3 = [(0.0f32, 0.0f32); 64];
        let (chunks, rem) = rows.as_chunks::<4>();
        for &[r0, r1, r2, r3] in chunks {
            let (i0, i1, i2, i3) = (r0 as usize, r1 as usize, r2 as usize, r3 as usize);
            // SAFETY: индексы `rows` и корзины `& 63` в пределах `gh`, `col` и 64-элементных массивов.
            unsafe {
                let b0 = (*col.get_unchecked(i0) as usize) & 63;
                let b1 = (*col.get_unchecked(i1) as usize) & 63;
                let b2 = (*col.get_unchecked(i2) as usize) & 63;
                let b3 = (*col.get_unchecked(i3) as usize) & 63;
                let (g0, h0v) = *gh.get_unchecked(i0);
                let (g1, h1v) = *gh.get_unchecked(i1);
                let (g2, h2v) = *gh.get_unchecked(i2);
                let (g3, h3v) = *gh.get_unchecked(i3);
                let c0 = h0.get_unchecked_mut(b0);
                c0.0 += g0;
                c0.1 += h0v;
                let c1 = h1.get_unchecked_mut(b1);
                c1.0 += g1;
                c1.1 += h1v;
                let c2 = h2.get_unchecked_mut(b2);
                c2.0 += g2;
                c2.1 += h2v;
                let c3 = h3.get_unchecked_mut(b3);
                c3.0 += g3;
                c3.1 += h3v;
            }
        }
        for &i in rem {
            let i = i as usize;
            let b = (col[i] as usize) & 63;
            let (gi, hi) = gh[i];
            h0[b].0 += gi;
            h0[b].1 += hi;
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: `h0..h3` имеют размер 64, `out.len() <= 64`.
            unsafe { reduce4_hist64_avx2(&h0, &h1, &h2, &h3, out) };
            return;
        }
        for b in 0..nb {
            out[b] = (h0[b].0 + h1[b].0 + h2[b].0 + h3[b].0, h0[b].1 + h1[b].1 + h2[b].1 + h3[b].1);
        }
        return;
    }
    let mut h0 = [(0.0f32, 0.0f32); 256];
    let mut h1 = [(0.0f32, 0.0f32); 256];
    let (chunks, rem) = rows.as_chunks::<2>();
    for &[r0, r1] in chunks {
        let (i0, i1) = (r0 as usize, r1 as usize);
        let (b0, b1) = (col[i0] as usize, col[i1] as usize);
        let (g0, h0v) = gh[i0];
        let (g1, h1v) = gh[i1];
        h0[b0].0 += g0;
        h0[b0].1 += h0v;
        h1[b1].0 += g1;
        h1[b1].1 += h1v;
    }
    for &i in rem {
        let i = i as usize;
        let b = col[i] as usize;
        let (gi, hi) = gh[i];
        h0[b].0 += gi;
        h0[b].1 += hi;
    }
    for b in 0..nb {
        out[b] = (h0[b].0 + h1[b].0, h0[b].1 + h1[b].1);
    }
}

/// Гистограммы нескольких узлов сразу:
/// - когда узлов мало и признаков много (`d >= 24`), строим по столбцам (feature-parallel) без слияния потоков;
/// - когда узлов много (`jobs.len() >= 4`), распределяем целые узлы между потоками (node-parallel);
/// - иначе режем строки на куски (row-parallel) с переиспользованием скретч-арены.
fn histograms(pool: &ThreadPool, scratch: &HistScratch, c: &Columns, gh: &[(f32, f32)], jobs: &[&[u32]]) -> Vec<Hist> {
    let total: usize = jobs.iter().map(|j| j.len()).sum();
    let max_job = jobs.iter().map(|j| j.len()).max().unwrap_or(0);
    if jobs.len() * c.d >= 8 && (1024..=131072).contains(&total) && c.bins.n_bins.iter().all(|&b| b <= 256) {
        let n = gh.len();
        let tn = threads().min(jobs.len() * c.d);
        if tn > 1 {
            #[derive(Clone, Copy)]
            struct DisjointHist(*mut (f32, f32));
            // SAFETY: каждый поток пишет только в непересекающиеся диапазоны гистограмм.
            unsafe impl Send for DisjointHist {}
            // SAFETY: каждый поток пишет только в непересекающиеся диапазоны гистограмм.
            unsafe impl Sync for DisjointHist {}

            let mut out: Vec<Hist> = (0..jobs.len()).map(|_| scratch.take(false)).collect();
            let ptrs: Vec<DisjointHist> = out.iter_mut().map(|h| DisjointHist(h.as_mut_ptr())).collect();
            let total_tasks = jobs.len() * c.d;
            let next = std::sync::atomic::AtomicUsize::new(0);
            pool.run(tn, &|_wid| {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= total_tasks {
                        break;
                    }
                    let job_idx = k / c.d;
                    let f = k % c.d;
                    let off = c.bins.offset[f];
                    let nb = c.bins.n_bins[f];
                    let col = &c.hist_x_col[f * n..(f + 1) * n];
                    // SAFETY: каждая пара `(job_idx, f)` пишет в непересекающийся диапазон `[off..off + nb]` буфера `out[job_idx]`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[job_idx].0.add(off), nb) };
                    histogram_col_into(col, gh, jobs[job_idx], dst);
                }
            });
            return out;
        }
    }
    if jobs.len() >= 4 && total >= 2048 && max_job < 8192 {
        let tn = threads().min(jobs.len());
        if tn > 1 {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let slots: Vec<std::sync::Mutex<Hist>> =
                (0..jobs.len()).map(|_| std::sync::Mutex::new(Vec::new())).collect();
            pool.run(tn, &|_wid| {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&rows) = jobs.get(k) else { break };
                    let mut hbuf = scratch.take(true);
                    histogram_into(c.x_bin, c.d, c.bins, gh, rows, &mut hbuf);
                    *slots[k].lock().unwrap() = hbuf;
                }
            });
            return slots.into_iter().map(|s| s.into_inner().unwrap()).collect();
        }
    }
    let t = threads().min(total / 2048).max(1);
    if t == 1 {
        return jobs
            .iter()
            .map(|j| {
                let mut hbuf = scratch.take(true);
                histogram_into(c.x_bin, c.d, c.bins, gh, j, &mut hbuf);
                hbuf
            })
            .collect();
    }
    let piece = (total / t).max(1024);
    let tasks: Vec<(usize, &[u32])> =
        jobs.iter().enumerate().flat_map(|(k, j)| j.chunks(piece).map(move |p| (k, p))).collect();
    let nt = tasks.len();
    let used = t.min(nt);
    pool.run(used, &|wid| {
        let k0 = wid * nt / used;
        let k1 = (wid + 1) * nt / used;
        let mut local = scratch.per_thread[wid].lock().unwrap();
        while local.len() < jobs.len() {
            local.push(vec![(0.0, 0.0); scratch.bins_total]);
        }
        for hbuf in local.iter_mut().take(jobs.len()) {
            hbuf.fill((0.0, 0.0));
        }
        for &(job, rows) in &tasks[k0..k1] {
            histogram_into(c.x_bin, c.d, c.bins, gh, rows, &mut local[job]);
        }
    });
    let mut out: Vec<Hist> = (0..jobs.len()).map(|_| scratch.take(true)).collect();
    for slot in scratch.per_thread.iter().take(used) {
        let local = slot.lock().unwrap();
        for (dst, src) in out.iter_mut().zip(local.iter().take(jobs.len())) {
            add_hist(dst, src);
        }
    }
    out
}

/// Корзины примеров по строкам (для гистограмм) и по столбцам (для разбиения узла).
struct Columns<'a> {
    x_bin: &'a [u8],
    hist_x_col: &'a [u8],
    x_col: &'a [u8],
    d: usize,
    orig_d: usize,
    bins: &'a Bins,
    orig_n_bins: &'a [usize],
    edges: &'a [Vec<f32>],
    cat_counts: &'a [usize],
    efb: Option<&'a EfbPlan>,
}

/// Exclusive Feature Bundling (EFB): склейка непересекающихся разреженных признаков в один u8-столбец.
struct EfbItem {
    orig_f: usize,
    b_off: usize,
    nb_orig: usize,
    zero_bin: usize,
}

enum EfbCol {
    Single(usize),
    Bundle(Vec<EfbItem>),
}

struct EfbPlan {
    cols: Vec<EfbCol>,
    bundle_bins: Vec<usize>,
    /// Для каждого исходного признака: (bundle_col_idx, item_idx_or_0)
    feat_to_col: Vec<(usize, Option<usize>)>,
}

impl EfbPlan {
    fn build(n: usize, d: usize, x_col: &[u8], edges: &[Vec<f32>], n_bins: &[usize], cat_counts: &[usize]) -> Option<Self> {
        if d < 32 || n < 32 {
            return None;
        }
        let mut sparse: Vec<(usize, Vec<u32>, usize)> = Vec::new(); // (f, nz_rows, zero_bin)
        let mut is_sparse = vec![false; d];
        for f in 0..d {
            if cat_counts[f] > 0 || edges[f].is_empty() {
                continue;
            }
            let nb = n_bins[f];
            let nan_bin = nb - 1;
            let zero_bin = bin_of(&edges[f], 0.0) as usize;
            let col = &x_col[f * n..(f + 1) * n];
            let mut nz_rows = Vec::new();
            let mut has_nan = false;
            for (r, &b) in col.iter().enumerate() {
                let bu = b as usize;
                if bu == nan_bin {
                    has_nan = true;
                    break;
                }
                if bu != zero_bin {
                    nz_rows.push(r as u32);
                    if nz_rows.len() * 4 > n {
                        break;
                    }
                }
            }
            if !has_nan && !nz_rows.is_empty() && nz_rows.len() * 4 <= n {
                sparse.push((f, nz_rows, zero_bin));
                is_sparse[f] = true;
            }
        }
        if sparse.len() < 2 {
            return None;
        }
        sparse.sort_by_key(|a| std::cmp::Reverse(a.1.len()));

        // (items, used_bins_including_zero, occupied_rows) — проверка конфликта за O(nnz_f), без O(d^2 * n)
        let mut bundles: Vec<(Vec<EfbItem>, usize, Vec<bool>)> = Vec::new();
        for (f, nz_rows, zero_bin) in sparse {
            let nb = n_bins[f];
            let need = nb - 2; // ненулевые обычные корзины (без zero_bin и nan_bin)
            if need == 0 || need > 253 {
                is_sparse[f] = false;
                continue;
            }
            let mut placed = false;
            for (items, used, occ) in &mut bundles {
                if *used + need > 254 {
                    continue;
                }
                if !nz_rows.iter().any(|&r| occ[r as usize]) {
                    for &r in &nz_rows {
                        occ[r as usize] = true;
                    }
                    items.push(EfbItem { orig_f: f, b_off: *used, nb_orig: nb, zero_bin });
                    *used += need;
                    placed = true;
                    break;
                }
            }
            if !placed {
                let mut occ = vec![false; n];
                for &r in &nz_rows {
                    occ[r as usize] = true;
                }
                bundles.push((vec![EfbItem { orig_f: f, b_off: 1, nb_orig: nb, zero_bin }], 1 + need, occ));
            }
        }

        let mut cols = Vec::new();
        let mut bundle_bins = Vec::new();
        let mut feat_to_col = vec![(0usize, None); d];
        for f in 0..d {
            if !is_sparse[f] {
                let c_idx = cols.len();
                feat_to_col[f] = (c_idx, None);
                cols.push(EfbCol::Single(f));
                bundle_bins.push(n_bins[f]);
            }
        }
        let mut bundled_any = false;
        for (items, used, _) in bundles {
            if items.len() == 1 {
                let f = items[0].orig_f;
                let c_idx = cols.len();
                feat_to_col[f] = (c_idx, None);
                cols.push(EfbCol::Single(f));
                bundle_bins.push(n_bins[f]);
            } else {
                bundled_any = true;
                let c_idx = cols.len();
                for (i_idx, it) in items.iter().enumerate() {
                    feat_to_col[it.orig_f] = (c_idx, Some(i_idx));
                }
                cols.push(EfbCol::Bundle(items));
                bundle_bins.push(used);
            }
        }
        if !bundled_any {
            return None;
        }
        Some(EfbPlan { cols, bundle_bins, feat_to_col })
    }

    fn pack_rows(&self, x_col: &[u8], n: usize) -> Vec<u8> {
        let d_eff = self.cols.len();
        let mut out = vec![0u8; n * d_eff];
        for (c_idx, col_def) in self.cols.iter().enumerate() {
            match col_def {
                EfbCol::Single(f) => {
                    let src = &x_col[f * n..(f + 1) * n];
                    for (i, &b) in src.iter().enumerate() {
                        out[i * d_eff + c_idx] = b;
                    }
                }
                EfbCol::Bundle(items) => {
                    for it in items {
                        let src = &x_col[it.orig_f * n..(it.orig_f + 1) * n];
                        for (i, &b) in src.iter().enumerate() {
                            let bu = b as usize;
                            if bu != it.zero_bin {
                                let mapped = it.b_off + if bu > it.zero_bin { bu - 1 } else { bu };
                                out[i * d_eff + c_idx] = mapped as u8;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn pack_cols(&self, x_col: &[u8], n: usize) -> Vec<u8> {
        let d_eff = self.cols.len();
        let mut out = vec![0u8; n * d_eff];
        for (c_idx, col_def) in self.cols.iter().enumerate() {
            let dst = &mut out[c_idx * n..(c_idx + 1) * n];
            match col_def {
                EfbCol::Single(f) => dst.copy_from_slice(&x_col[f * n..(f + 1) * n]),
                EfbCol::Bundle(items) => {
                    for it in items {
                        let src = &x_col[it.orig_f * n..(it.orig_f + 1) * n];
                        for (i, &b) in src.iter().enumerate() {
                            let bu = b as usize;
                            if bu != it.zero_bin {
                                let mapped = it.b_off + if bu > it.zero_bin { bu - 1 } else { bu };
                                dst[i] = mapped as u8;
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn partition_node(
    pool: &ThreadPool,
    rows: &mut [u32],
    spare: &mut [u32],
    col: &[u8],
    nan_bin: usize,
    bin: usize,
    cat_mask: CatMask,
    default_left: bool,
) -> usize {
    let len = rows.len();
    if len < 65536 {
        let (mut m, mut k) = (0, 0);
        for t in 0..len {
            let i = rows[t];
            let cb = col[i as usize] as usize;
            let go_left = if cb == nan_bin {
                default_left
            } else if !cat_mask.is_zero() {
                cat_mask.contains(cb as u32)
            } else {
                cb <= bin
            };
            if go_left {
                rows[m] = i;
                m += 1;
            } else {
                spare[k] = i;
                k += 1;
            }
        }
        rows[m..len].copy_from_slice(&spare[..k]);
        return m;
    }

    let t = threads().min(len / 8192).max(1);
    let chunk = len.div_ceil(t);
    let parts: Vec<std::sync::Mutex<(Vec<u32>, Vec<u32>)>> =
        (0..t).map(|_| std::sync::Mutex::new((Vec::new(), Vec::new()))).collect();
    pool.run(t, &|wid| {
        let start = wid * chunk;
        let end = ((wid + 1) * chunk).min(len);
        if start >= end {
            return;
        }
        let mut lvec = Vec::with_capacity((end - start) / 2 + 16);
        let mut rvec = Vec::with_capacity((end - start) / 2 + 16);
        for &i in &rows[start..end] {
            let cb = col[i as usize] as usize;
            let go_left = if cb == nan_bin {
                default_left
            } else if !cat_mask.is_zero() {
                cat_mask.contains(cb as u32)
            } else {
                cb <= bin
            };
            if go_left {
                lvec.push(i);
            } else {
                rvec.push(i);
            }
        }
        *parts[wid].lock().unwrap() = (lvec, rvec);
    });
    let mut m = 0usize;
    let mut r_off = 0usize;
    for slot in &parts {
        let (lvec, _) = &*slot.lock().unwrap();
        rows[m..m + lvec.len()].copy_from_slice(lvec);
        m += lvec.len();
    }
    for slot in &parts {
        let (_, rvec) = &*slot.lock().unwrap();
        spare[r_off..r_off + rvec.len()].copy_from_slice(rvec);
        r_off += rvec.len();
    }
    rows[m..len].copy_from_slice(&spare[..r_off]);
    m
}

struct TreeCtx<'a> {
    pool: &'a ThreadPool,
    hscratch: &'a HistScratch,
    c: &'a Columns<'a>,
    gh: &'a [(f32, f32)],
    p: &'a Params,
    features: &'a [bool],
    monotone: &'a [i8],
    tree_seed: u64,
}

fn grow_tree(
    ctx: &TreeCtx<'_>,
    rows: &mut [u32],
    spare: &mut Vec<u32>,
    gain_by_feature: &mut [f64],
    pred: &mut [f32],
) -> Tree {
    if ctx.p.symmetric {
        grow_symmetric(ctx, rows, spare, gain_by_feature, pred)
    } else if ctx.p.max_leaves >= 2 {
        grow_leafwise(ctx, rows, spare, gain_by_feature, pred)
    } else {
        grow(ctx, rows, spare, gain_by_feature, pred)
    }
}

fn child_sums(
    ctx: &TreeCtx<'_>,
    hist: &[(f32, f32)],
    split: (usize, usize, CatMask, bool),
    gt: f64,
    ht: f64,
) -> (f64, f64) {
    let c = ctx.c;
    let (f, bin, cat_mask, default_left) = split;
    let bins = c.bins;
    let nan_bin = c.orig_n_bins[f] - 1;
    if let Some((col_idx, Some(item_idx))) = c.efb.map(|e| e.feat_to_col[f]) {
        let EfbCol::Bundle(ref items) = c.efb.unwrap().cols[col_idx] else { unreachable!() };
        let it = &items[item_idx];
        let brow = &hist[bins.offset[col_idx]..bins.offset[col_idx] + bins.n_bins[col_idx]];
        let nz_cnt = it.nb_orig - 2;
        let (mut nz_g, mut nz_h) = (0.0f64, 0.0f64);
        for &(bg, bh) in &brow[it.b_off..it.b_off + nz_cnt] {
            nz_g += bg as f64;
            nz_h += bh as f64;
        }
        let (zg, zh) = (gt - nz_g, ht - nz_h);
        let (mut s0, mut s1) = (0.0f64, 0.0f64);
        for ob in 0..=bin {
            if ob == it.zero_bin {
                s0 += zg;
                s1 += zh;
            } else {
                let mapped = it.b_off + if ob > it.zero_bin { ob - 1 } else { ob };
                s0 += brow[mapped].0 as f64;
                s1 += brow[mapped].1 as f64;
            }
        }
        (s0, s1)
    } else {
        let col_idx = c.efb.map_or(f, |e| e.feat_to_col[f].0);
        let row = &hist[bins.offset[col_idx]..bins.offset[col_idx] + bins.n_bins[col_idx]];
        let (mut c0, mut c1) = if !cat_mask.is_zero() {
            let (mut s0, mut s1) = (0.0f64, 0.0f64);
            for (cb, &(cg, ch)) in row.iter().enumerate().take(nan_bin) {
                if cat_mask.contains(cb as u32) {
                    s0 += cg as f64;
                    s1 += ch as f64;
                }
            }
            (s0, s1)
        } else {
            row[..=bin].iter().fold((0.0f64, 0.0f64), |(a, b), c| (a + c.0 as f64, b + c.1 as f64))
        };
        if default_left {
            c0 += row[nan_bin].0 as f64;
            c1 += row[nan_bin].1 as f64;
        }
        (c0, c1)
    }
}

#[inline]
fn node_col_keep(node_seed: u64, f: usize, colsample_bynode: f32) -> bool {
    if colsample_bynode >= 1.0 {
        return true;
    }
    let mut z = node_seed ^ (f as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) < colsample_bynode.clamp(0.01, 1.0) * 16_777_216.0
}

#[inline]
fn mono_ok(mono: i8, gl: f64, hl: f64, gr: f64, hr: f64, alpha: f64, lambda: f64) -> bool {
    if mono == 0 {
        return true;
    }
    let wl = -soft_thresh(gl, alpha) / (hl + lambda);
    let wr = -soft_thresh(gr, alpha) / (hr + lambda);
    if mono > 0 { wl <= wr } else { wl >= wr }
}

#[inline]
fn leaf_smoothed_clamped(gs: f64, hs: f64, parent_w: f64, bounds: (f64, f64), p: &Params) -> (f64, f32) {
    let ps = p.path_smoothing.max(0.0) as f64;
    let raw = ((-soft_thresh(gs, p.alpha as f64) + ps * parent_w) / (hs + p.lambda as f64 + ps))
        .clamp(bounds.0, bounds.1);
    (raw, raw as f32 * p.learning_rate)
}

#[inline]
fn split_bounds(mono: i8, wl: f64, wr: f64, bounds: (f64, f64)) -> ((f64, f64), (f64, f64)) {
    if mono > 0 {
        let mid = (wl + wr) * 0.5;
        ((bounds.0, bounds.1.min(mid)), (bounds.0.max(mid), bounds.1))
    } else if mono < 0 {
        let mid = (wl + wr) * 0.5;
        ((bounds.0.max(mid), bounds.1), (bounds.0, bounds.1.min(mid)))
    } else {
        (bounds, bounds)
    }
}

#[cfg(not(feature = "rayon"))]
struct TreeBarrier {
    n: usize,
    gen: std::sync::atomic::AtomicUsize,
    arrived: std::sync::atomic::AtomicUsize,
}

#[cfg(not(feature = "rayon"))]
impl TreeBarrier {
    fn new(n: usize) -> Self {
        TreeBarrier {
            n,
            gen: std::sync::atomic::AtomicUsize::new(0),
            arrived: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[inline]
    fn wait(&self) {
        use std::sync::atomic::Ordering;
        let g = self.gen.load(Ordering::Acquire);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.arrived.store(0, Ordering::Release);
            self.gen.fetch_add(1, Ordering::Release);
        } else {
            let mut spin = 0u32;
            while self.gen.load(Ordering::Acquire) == g {
                spin += 1;
                if spin < 256 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
    }
}

#[cfg(not(feature = "rayon"))]
#[allow(clippy::type_complexity)]
fn grow_single_pool(
    ctx: &TreeCtx<'_>,
    rows: &mut [u32],
    spare: &mut Vec<u32>,
    gain_by_feature: &mut [f64],
    pred: &mut [f32],
) -> Tree {
    use std::cell::UnsafeCell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let (pool, hscratch, c, gh, p) = (ctx.pool, ctx.hscratch, ctx.c, ctx.gh, ctx.p);
    let (bins, n, len) = (c.bins, gh.len(), rows.len());
    let t = threads();
    spare.resize(len, 0);

    #[derive(Clone, Copy)]
    struct SyncPtr<T>(*mut T);
    // SAFETY: доступ к указателям синхронизирован через `TreeBarrier` и непересекающиеся диапазоны.
    unsafe impl<T> Send for SyncPtr<T> {}
    // SAFETY: доступ к указателям синхронизирован через `TreeBarrier` и непересекающиеся диапазоны.
    unsafe impl<T> Sync for SyncPtr<T> {}

    struct SyncCell<T>(UnsafeCell<T>);
    // SAFETY: доступ к ячейкам разделён по фазам `TreeBarrier` (пишет только `wid == 0` или свой `wid`).
    unsafe impl<T> Sync for SyncCell<T> {}
    impl<T> SyncCell<T> {
        #[inline]
        fn get(&self) -> *mut T {
            self.0.get()
        }
    }

    struct Shared {
        barrier: TreeBarrier,
        phase: AtomicUsize, // 0=hist, 1=split, 2=part, 3=done
        hist_mode: AtomicUsize, // 0=serial, 1=feat_par, 2=node_par, 3=row_par
        hist_jobs: SyncCell<Vec<(usize, usize)>>,
        hist_ptrs: SyncCell<Vec<*mut (f32, f32)>>,
        hist_next: AtomicUsize,
        row_tasks: SyncCell<Vec<(usize, usize, usize)>>,
        row_used: AtomicUsize,
        split_mode: AtomicUsize, // 0=serial, 1=single_feat_par, 2=frontier_par
        split_meta: SyncCell<Vec<(f64, f64, f64)>>,
        split_nodes: SyncCell<Vec<(usize, *const (f32, f32))>>,
        split_next: AtomicUsize,
        split_cands: SyncCell<Vec<SplitCand>>,
        part_job: SyncCell<(usize, usize, usize, usize, usize, CatMask, bool)>,
        part_parts: Vec<SyncCell<(Vec<u32>, Vec<u32>)>>,
        part_frontier: SyncCell<Vec<(usize, usize, usize, usize, usize, CatMask, bool)>>,
        part_next: AtomicUsize,
        part_ms: SyncCell<Vec<AtomicUsize>>,
        last_jobs: SyncCell<Vec<(usize, usize, usize, usize, usize, CatMask, bool, f32, f32)>>,
    }

    let shared = Shared {
        barrier: TreeBarrier::new(t),
        phase: AtomicUsize::new(0),
        hist_mode: AtomicUsize::new(0),
        hist_jobs: SyncCell(UnsafeCell::new(Vec::new())),
        hist_ptrs: SyncCell(UnsafeCell::new(Vec::new())),
        hist_next: AtomicUsize::new(0),
        row_tasks: SyncCell(UnsafeCell::new(Vec::new())),
        row_used: AtomicUsize::new(0),
        split_mode: AtomicUsize::new(0),
        split_meta: SyncCell(UnsafeCell::new(Vec::new())),
        split_nodes: SyncCell(UnsafeCell::new(Vec::new())),
        split_next: AtomicUsize::new(0),
        split_cands: SyncCell(UnsafeCell::new(Vec::new())),
        part_job: SyncCell(UnsafeCell::new((0, 0, 0, 0, 0, CatMask::ZERO, false))),
        part_parts: (0..t).map(|_| SyncCell(UnsafeCell::new((Vec::new(), Vec::new())))).collect(),
        part_frontier: SyncCell(UnsafeCell::new(Vec::new())),
        part_next: AtomicUsize::new(0),
        part_ms: SyncCell(UnsafeCell::new(Vec::new())),
        last_jobs: SyncCell(UnsafeCell::new(Vec::new())),
    };

    let rows_ptr = SyncPtr(rows.as_mut_ptr());
    let run_hist = |wid: usize| {
        let rp = rows_ptr;
        let mode = shared.hist_mode.load(Ordering::Relaxed);
        // SAFETY: между барьерами `hist_jobs` и `hist_ptrs` только читаются, а `rslice` не пересекается с записью.
        let (jobs, ptrs, rslice) = unsafe {
            (
                &*shared.hist_jobs.get(),
                &*shared.hist_ptrs.get(),
                std::slice::from_raw_parts(rp.0, len),
            )
        };
        match mode {
            0 => {
                if wid == 0 {
                    for (k, &(a, b)) in jobs.iter().enumerate() {
                        // SAFETY: `ptrs[k]` указывает на буфер `out[k]` длины `bins_total`, пишет только `wid == 0`.
                        let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[k], hscratch.bins_total) };
                        histogram_into(c.x_bin, c.d, bins, gh, &rslice[a..b], dst);
                    }
                }
            }
            1 => {
                let total_tasks = jobs.len() * c.d;
                loop {
                    let k = shared.hist_next.fetch_add(1, Ordering::Relaxed);
                    if k >= total_tasks {
                        break;
                    }
                    let job_idx = k / c.d;
                    let f = k % c.d;
                    let (a, b) = jobs[job_idx];
                    let off = bins.offset[f];
                    let nb = bins.n_bins[f];
                    let col = &c.hist_x_col[f * n..(f + 1) * n];
                    // SAFETY: каждая пара `(job_idx, f)` пишет в непересекающийся диапазон `[off..off + nb]`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[job_idx].add(off), nb) };
                    histogram_col_into(col, gh, &rslice[a..b], dst);
                }
            }
            2 => loop {
                let k = shared.hist_next.fetch_add(1, Ordering::Relaxed);
                let Some(&(a, b)) = jobs.get(k) else { break };
                // SAFETY: каждый индекс `k` обрабатывается ровно одним потоком, `ptrs[k]` имеет длину `bins_total`.
                let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[k], hscratch.bins_total) };
                histogram_into(c.x_bin, c.d, bins, gh, &rslice[a..b], dst);
            },
            _ => {
                // SAFETY: `row_tasks` подготовлен `wid == 0` до барьера и только читается.
                let tasks = unsafe { &*shared.row_tasks.get() };
                let used = shared.row_used.load(Ordering::Relaxed);
                if wid < used {
                    let k0 = wid * tasks.len() / used;
                    let k1 = (wid + 1) * tasks.len() / used;
                    let mut local = hscratch.per_thread[wid].lock().unwrap();
                    while local.len() < jobs.len() {
                        local.push(vec![(0.0, 0.0); hscratch.bins_total]);
                    }
                    for hbuf in local.iter_mut().take(jobs.len()) {
                        hbuf.fill((0.0, 0.0));
                    }
                    for &(job, a, b) in &tasks[k0..k1] {
                        histogram_into(c.x_bin, c.d, bins, gh, &rslice[a..b], &mut local[job]);
                    }
                }
            }
        }
    };

    let run_split = |wid: usize| {
        let mode = shared.split_mode.load(Ordering::Relaxed);
        // SAFETY: в фазе `split` все потоки читают `split_meta`/`split_nodes` и пишут только в свой индекс `split_cands`.
        let (meta, fnodes, cands) = unsafe {
            (
                &*shared.split_meta.get(),
                &*shared.split_nodes.get(),
                &mut *shared.split_cands.get(),
            )
        };
        match mode {
            0 => {
                if wid == 0 {
                    for (k, &(gt, ht, parent)) in meta.iter().enumerate() {
                        let (nid, hp) = fnodes[k];
                        // SAFETY: `hp` указывает на валидный `Hist` длины `bins_total` из `frontier`.
                        let h = unsafe { std::slice::from_raw_parts(hp, hscratch.bins_total) };
                        let nseed = ctx.tree_seed ^ ((nid as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                        cands[k] = best_split_range(ctx, h, gt, ht, parent, nseed, 0..c.orig_d);
                    }
                }
            }
            1 => {
                let tn = t.min(c.orig_d / 8).max(1);
                if wid < tn {
                    let chunk = c.orig_d.div_ceil(tn);
                    let f0 = wid * chunk;
                    let f1 = (f0 + chunk).min(c.orig_d);
                    if f0 < f1 {
                        let (gt, ht, parent) = meta[0];
                        let (nid, hp) = fnodes[0];
                        // SAFETY: `hp` указывает на валидный `Hist` длины `bins_total` из `frontier`.
                        let h = unsafe { std::slice::from_raw_parts(hp, hscratch.bins_total) };
                        let nseed = ctx.tree_seed ^ ((nid as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                        cands[wid] = best_split_range(ctx, h, gt, ht, parent, nseed, f0..f1);
                    } else {
                        cands[wid] = None;
                    }
                }
            }
            _ => loop {
                let k = shared.split_next.fetch_add(1, Ordering::Relaxed);
                if k >= fnodes.len() {
                    break;
                }
                let (gt, ht, parent) = meta[k];
                let (nid, hp) = fnodes[k];
                // SAFETY: `hp` указывает на валидный `Hist` длины `bins_total` из `frontier`.
                let h = unsafe { std::slice::from_raw_parts(hp, hscratch.bins_total) };
                let nseed = ctx.tree_seed ^ ((nid as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                cands[k] = best_split_range(ctx, h, gt, ht, parent, nseed, 0..c.orig_d);
            },
        }
    };

    let run_part = |wid: usize| {
        let rp = rows_ptr;
        // SAFETY: `part_job` записан `wid == 0` до барьера, а `part_parts[wid]` принадлежит только `wid`.
        let ((a, b, f, nan_bin, bin, cat_mask, default_left), (lvec, rvec), rslice) = unsafe {
            (
                *shared.part_job.get(),
                &mut *shared.part_parts[wid].get(),
                std::slice::from_raw_parts(rp.0, len),
            )
        };
        let plen = b - a;
        let pt = t.min(plen / 8192).max(1);
        if wid >= pt {
            return;
        }
        let chunk = plen.div_ceil(pt);
        let start = a + wid * chunk;
        let end = (a + (wid + 1) * chunk).min(b);
        lvec.clear();
        rvec.clear();
        if start >= end {
            return;
        }
        let col = &c.x_col[f * n..(f + 1) * n];
        for &i in &rslice[start..end] {
            let cb = col[i as usize] as usize;
            let go_left = if cb == nan_bin {
                default_left
            } else if !cat_mask.is_zero() {
                cat_mask.contains(cb as u32)
            } else {
                cb <= bin
            };
            if go_left {
                lvec.push(i);
            } else {
                rvec.push(i);
            }
        }
    };

    let spare_ptr = SyncPtr(spare.as_mut_ptr());
    let run_part_frontier = || {
        let (rp, sp) = (rows_ptr, spare_ptr);
        // SAFETY: отрезки `[a..b]` не пересекаются между задачами `k`, каждый поток берёт уникальный `k`.
        let (jobs, ms) = unsafe { (&*shared.part_frontier.get(), &*shared.part_ms.get()) };
        loop {
            let k = shared.part_next.fetch_add(1, Ordering::Relaxed);
            if k >= jobs.len() {
                break;
            }
            let (a, b, f, nan_bin, bin, cat_mask, default_left) = jobs[k];
            let col = &c.x_col[f * n..(f + 1) * n];
            // SAFETY: `[a..b]` в `rows` и `spare` принадлежит только задаче `k`.
            let (r_seg, sp_seg) = unsafe {
                (
                    std::slice::from_raw_parts_mut(rp.0.add(a), b - a),
                    std::slice::from_raw_parts_mut(sp.0.add(a), b - a),
                )
            };
            let (mut m_i, mut k_i) = (0, 0);
            for idx in 0..(b - a) {
                let i = r_seg[idx];
                let cb = col[i as usize] as usize;
                let go_left = if cb == nan_bin {
                    default_left
                } else if !cat_mask.is_zero() {
                    cat_mask.contains(cb as u32)
                } else {
                    cb <= bin
                };
                if go_left {
                    r_seg[m_i] = i;
                    m_i += 1;
                } else {
                    sp_seg[k_i] = i;
                    k_i += 1;
                }
            }
            r_seg[m_i..].copy_from_slice(&sp_seg[..k_i]);
            ms[k].store(a + m_i, Ordering::Relaxed);
        }
    };

    let tree_res: SyncCell<Option<Tree>> = SyncCell(UnsafeCell::new(None));
    let pred_ptr = SyncPtr(pred.as_mut_ptr());
    let gain_ptr = SyncPtr(gain_by_feature.as_mut_ptr());
    let run_last_pred = || {
        let (rp, pp) = (rows_ptr, pred_ptr);
        // SAFETY: отрезки `rslice[a..b]` не пересекаются между задачами `k`, поэтому индексы `i` уникальны.
        let (jobs, rslice) = unsafe { (&*shared.last_jobs.get(), std::slice::from_raw_parts(rp.0, len)) };
        loop {
            let k = shared.part_next.fetch_add(1, Ordering::Relaxed);
            if k >= jobs.len() {
                break;
            }
            let (a, b, f, nan_bin, bin, cat_mask, default_left, vl, vr) = jobs[k];
            let col = &c.x_col[f * n..(f + 1) * n];
            for &i in &rslice[a..b] {
                let idx = i as usize;
                let cb = col[idx] as usize;
                let go_left = if cb == nan_bin {
                    default_left
                } else if !cat_mask.is_zero() {
                    cat_mask.contains(cb as u32)
                } else {
                    cb <= bin
                };
                // SAFETY: `idx < n` и не пересекается между задачами `k`.
                unsafe {
                    *pp.0.add(idx) += if go_left { vl } else { vr };
                }
            }
        }
    };

    pool.run(t, &|wid| {
        let (rp, sp, pp, gp) = (rows_ptr, spare_ptr, pred_ptr, gain_ptr);
        if wid > 0 {
            loop {
                shared.barrier.wait();
                match shared.phase.load(Ordering::Acquire) {
                    0 => run_hist(wid),
                    1 => run_split(wid),
                    2 => run_part(wid),
                    3 => run_part_frontier(),
                    4 => run_last_pred(),
                    _ => break,
                }
                shared.barrier.wait();
            }
            return;
        }

        // SAFETY: в фазах координации только `wid == 0` изменяет `rows`, `spare`, `pred` и `gain_by_feature`.
        let (r_mut, sp_mut, pr_mut, gn_mut) = unsafe {
            (
                std::slice::from_raw_parts_mut(rp.0, len),
                std::slice::from_raw_parts_mut(sp.0, len),
                std::slice::from_raw_parts_mut(pp.0, n),
                std::slice::from_raw_parts_mut(gp.0, c.orig_d),
            )
        };
        let add = |pr: &mut [f32], rs: &[u32], v: f32| rs.iter().for_each(|&i| pr[i as usize] += v);

        let dispatch_hist = |jobs_ab: &[(usize, usize)]| -> Vec<Hist> {
            let total: usize = jobs_ab.iter().map(|&(a, b)| b - a).sum();
            let max_job = jobs_ab.iter().map(|&(a, b)| b - a).max().unwrap_or(0);
            let mut out: Vec<Hist>;
            let mode = if jobs_ab.len() * c.d >= 8 && (1024..=131072).contains(&total) && bins.n_bins.iter().all(|&b| b <= 256) && t.min(jobs_ab.len() * c.d) > 1 {
                out = (0..jobs_ab.len()).map(|_| hscratch.take(false)).collect();
                1
            } else if jobs_ab.len() >= 4 && total >= 2048 && max_job < 8192 && t.min(jobs_ab.len()) > 1 {
                out = (0..jobs_ab.len()).map(|_| hscratch.take(true)).collect();
                2
            } else if t.min(total / 2048).max(1) > 1 {
                let rt = t.min(total / 2048).max(1);
                let piece = (total / rt).max(1024);
                // SAFETY: `wid == 0` готовит `row_tasks` до барьера, воркеры спят на `barrier.wait()`.
                let rtasks = unsafe { &mut *shared.row_tasks.get() };
                rtasks.clear();
                for (k, &(a, b)) in jobs_ab.iter().enumerate() {
                    let mut pos = a;
                    while pos < b {
                        let end = (pos + piece).min(b);
                        rtasks.push((k, pos, end));
                        pos = end;
                    }
                }
                shared.row_used.store(rt.min(rtasks.len()), Ordering::Relaxed);
                out = (0..jobs_ab.len()).map(|_| hscratch.take(true)).collect();
                3
            } else {
                out = (0..jobs_ab.len()).map(|_| hscratch.take(true)).collect();
                0
            };
            // SAFETY: `wid == 0` заполняет `hist_jobs` и `hist_ptrs` до барьера.
            unsafe {
                *shared.hist_jobs.get() = jobs_ab.to_vec();
                *shared.hist_ptrs.get() = out.iter_mut().map(|h| h.as_mut_ptr()).collect();
            }
            shared.hist_next.store(0, Ordering::Relaxed);
            shared.hist_mode.store(mode, Ordering::Relaxed);
            shared.phase.store(0, Ordering::Release);
            shared.barrier.wait();
            run_hist(0);
            shared.barrier.wait();
            if mode == 3 {
                let used = shared.row_used.load(Ordering::Relaxed);
                for slot in hscratch.per_thread.iter().take(used) {
                    let local = slot.lock().unwrap();
                    for (dst, src) in out.iter_mut().zip(local.iter().take(jobs_ab.len())) {
                        add_hist(dst, src);
                    }
                }
            }
            out
        };

        let mut nodes = vec![Node::leaf(0.0)];
        let mut node_meta = vec![(0.0f64, (f64::NEG_INFINITY, f64::INFINITY))];
        let mut cat_masks = Vec::new();
        let root = dispatch_hist(&[(0, len)]).pop().expect("one job");
        let mut frontier: Vec<(usize, usize, usize, Hist)> = vec![(0, 0, len, root)];

        for level in 0..p.depth {
            let last = level + 1 == p.depth;
            let (lambda, alpha) = (p.lambda as f64, p.alpha as f64);
            let mut meta_vec = Vec::with_capacity(frontier.len());
            let mut fnode_vec = Vec::with_capacity(frontier.len());
            for &(nid, _, _, ref h) in &frontier {
                let (gt, ht) = totals(bins, h);
                let gs = soft_thresh(gt, alpha);
                meta_vec.push((gt, ht, gs * gs / (ht + lambda)));
                fnode_vec.push((nid, h.as_ptr()));
            }
            let (smode, cand_len) = if frontier.len() == 1 && c.orig_d >= 32 && bins.total >= 2048 && t.min(c.orig_d / 8).max(1) > 1 {
                (1, t.min(c.orig_d / 8).max(1))
            } else if frontier.len() > 1 && bins.total * frontier.len() >= 2048 {
                (2, frontier.len())
            } else {
                (0, frontier.len())
            };
            // SAFETY: `wid == 0` заполняет буферы задачи до барьера.
            unsafe {
                *shared.split_meta.get() = meta_vec;
                *shared.split_nodes.get() = fnode_vec;
                let sc = &mut *shared.split_cands.get();
                sc.clear();
                sc.resize(cand_len, None);
            }
            shared.split_next.store(0, Ordering::Relaxed);
            shared.split_mode.store(smode, Ordering::Relaxed);
            if smode == 0 {
                run_split(0);
            } else {
                shared.phase.store(1, Ordering::Release);
                shared.barrier.wait();
                run_split(0);
                shared.barrier.wait();
            }

            let mut node_splits: Vec<(f64, f64, SplitCand)> = Vec::with_capacity(frontier.len());
            // SAFETY: все потоки завершили `run_split` за барьером, читает только `wid == 0`.
            let (meta_ref, cands_ref) = unsafe { (&*shared.split_meta.get(), &*shared.split_cands.get()) };
            if smode == 1 {
                let mut best: SplitCand = None;
                for &cand in cands_ref.iter().flatten() {
                    if best.is_none_or(|b| cand.4 > b.4 || (cand.4 == b.4 && cand.0 < b.0)) {
                        best = Some(cand);
                    }
                }
                node_splits.push((meta_ref[0].0, meta_ref[0].1, best));
            } else {
                for (&(gt, ht, _), &cand) in meta_ref.iter().zip(cands_ref.iter()) {
                    node_splits.push((gt, ht, cand));
                }
            }

            let mut par_jobs = Vec::new();
            let mut par_idx = vec![usize::MAX; frontier.len()];
            let mut total_part_rows = 0usize;
            let mut max_part_rows = 0usize;
            if !last {
                for (fi, (&(_, a, b, _), &(_, _, cand))) in frontier.iter().zip(node_splits.iter()).enumerate() {
                    if let Some((f, bin, cat_mask, default_left, _)) = cand {
                        let plen = b - a;
                        total_part_rows += plen;
                        max_part_rows = max_part_rows.max(plen);
                        par_idx[fi] = par_jobs.len();
                        par_jobs.push((a, b, f, c.orig_n_bins[f] - 1, bin, cat_mask, default_left));
                    }
                }
            }
            let use_par_frontier_part = !last && par_jobs.len() >= 2 && total_part_rows >= 4096 && max_part_rows < 65536;
            let par_ms: Vec<usize> = if use_par_frontier_part {
                // SAFETY: `wid == 0` готовит `part_frontier` и `part_ms` до барьера.
                unsafe {
                    *shared.part_frontier.get() = par_jobs;
                    let ms = &mut *shared.part_ms.get();
                    ms.clear();
                    ms.resize_with(par_idx.iter().filter(|&&x| x != usize::MAX).count(), || AtomicUsize::new(0));
                }
                shared.part_next.store(0, Ordering::Relaxed);
                shared.phase.store(3, Ordering::Release);
                shared.barrier.wait();
                run_part_frontier();
                shared.barrier.wait();
                // SAFETY: барьер завершён, читает только `wid == 0`.
                unsafe { (*shared.part_ms.get()).iter().map(|x| x.load(Ordering::Relaxed)).collect() }
            } else {
                Vec::new()
            };

            let mut split = Vec::new();
            let mut last_jobs = Vec::new();
            for (fi, ((node, a, b, hist), (gt, ht, cand))) in frontier.into_iter().zip(node_splits).enumerate() {
                let (pw, bnd) = node_meta[node];
                let Some((f, bin, cat_mask, default_left, gain)) = cand else {
                    let (_, v) = leaf_smoothed_clamped(gt, ht, pw, bnd, p);
                    nodes[node] = Node::leaf(v);
                    add(pr_mut, &r_mut[a..b], v);
                    hscratch.put(hist);
                    continue;
            };
                gn_mut[f] += gain;
                let col = &c.x_col[f * n..(f + 1) * n];
                let nan_bin = c.orig_n_bins[f] - 1;
                let (gl, hl) = child_sums(ctx, &hist, (f, bin, cat_mask, default_left), gt, ht);
                let (li, ri) = (nodes.len(), nodes.len() + 1);
                let (wl_raw, vl) = leaf_smoothed_clamped(gl, hl, pw, bnd, p);
                let (wr_raw, vr) = leaf_smoothed_clamped(gt - gl, ht - hl, pw, bnd, p);
                let mono = ctx.monotone.get(f).copied().unwrap_or(0);
                let (bl, br) = split_bounds(mono, wl_raw, wr_raw, bnd);
                nodes.push(Node::leaf(vl));
                nodes.push(Node::leaf(vr));
                node_meta.push((wl_raw, bl));
                node_meta.push((wr_raw, br));
                let cat_idx = if !cat_mask.is_zero() {
                    let ci = cat_masks.len();
                    cat_masks.push(cat_mask);
                    Some(ci)
                } else {
                    None
            };
                let threshold = if !cat_mask.is_zero() { 0.0 } else { c.edges[f][bin] };
                nodes[node] = Node::split(f, threshold, cat_idx, li, ri, default_left);
                if last {
                    hscratch.put(hist);
                    last_jobs.push((a, b, f, nan_bin, bin, cat_mask, default_left, vl, vr));
                    continue;
                }
                let m = if use_par_frontier_part {
                    par_ms[par_idx[fi]]
                } else {
                    a + if b - a < 65536 {
                    let (mut m_i, mut k_i) = (0, 0);
                    for ti in a..b {
                        let i = r_mut[ti];
                        let cb = col[i as usize] as usize;
                        let go_left = if cb == nan_bin {
                            default_left
                        } else if !cat_mask.is_zero() {
                            cat_mask.contains(cb as u32)
                        } else {
                            cb <= bin
            };
                        if go_left {
                            r_mut[a + m_i] = i;
                            m_i += 1;
                        } else {
                            sp_mut[k_i] = i;
                            k_i += 1;
                        }
                    }
                    r_mut[a + m_i..b].copy_from_slice(&sp_mut[..k_i]);
                    m_i
                } else {
                    // SAFETY: `wid == 0` задаёт параметры `part_job` до барьера.
                    unsafe { *shared.part_job.get() = (a, b, f, nan_bin, bin, cat_mask, default_left); }
                    shared.phase.store(2, Ordering::Release);
                    shared.barrier.wait();
                    run_part(0);
                    shared.barrier.wait();
                    let pt = t.min((b - a) / 8192).max(1);
                    let mut m_i = 0usize;
                    let mut r_off = 0usize;
                    for slot in shared.part_parts.iter().take(pt) {
                        // SAFETY: все потоки завершили `run_part` за барьером, читает только `wid == 0`.
                        let (lvec, _) = unsafe { &*slot.get() };
                        r_mut[a + m_i..a + m_i + lvec.len()].copy_from_slice(lvec);
                        m_i += lvec.len();
                    }
                    for slot in shared.part_parts.iter().take(pt) {
                        // SAFETY: все потоки завершили `run_part` за барьером, читает только `wid == 0`.
                        let (_, rvec) = unsafe { &*slot.get() };
                        sp_mut[r_off..r_off + rvec.len()].copy_from_slice(rvec);
                        r_off += rvec.len();
                    }
                    r_mut[a + m_i..b].copy_from_slice(&sp_mut[..r_off]);
                    m_i
                }
            };
                split.push((li, ri, a, m, b, hist, m - a <= b - m));
            }
            if last {
                if !last_jobs.is_empty() {
                    // SAFETY: `wid == 0` готовит `last_jobs` до барьера.
                    unsafe { *shared.last_jobs.get() = last_jobs; }
                    shared.part_next.store(0, Ordering::Relaxed);
                    shared.phase.store(4, Ordering::Release);
                    shared.barrier.wait();
                    run_last_pred();
                    shared.barrier.wait();
                }
                frontier = Vec::new();
                break;
            }
            if split.is_empty() {
                frontier = Vec::new();
                break;
            }
            let small_ab: Vec<(usize, usize)> =
                split.iter().map(|&(_, _, a, m, b, _, left)| if left { (a, m) } else { (m, b) }).collect();
            let small = dispatch_hist(&small_ab);
            frontier = Vec::new();
            for ((li, ri, a, m, b, mut hist, left), hs) in split.into_iter().zip(small) {
                sub_hist(&mut hist, &hs);
                let (hl_, hr_) = if left { (hs, hist) } else { (hist, hs) };
                frontier.push((li, a, m, hl_));
                frontier.push((ri, m, b, hr_));
            }
        }
        for (node, a, b, hist) in frontier {
            let (gt, ht) = totals(bins, &hist);
            let (pw, bnd) = node_meta[node];
            let (_, v) = leaf_smoothed_clamped(gt, ht, pw, bnd, p);
            nodes[node] = Node::leaf(v);
            add(pr_mut, &r_mut[a..b], v);
            hscratch.put(hist);
        }
        // SAFETY: `tree_res` записывается только `wid == 0` перед финальным барьером.
        unsafe { *tree_res.get() = Some(Tree::Standard { nodes, cat_masks }); }
        shared.phase.store(5, Ordering::Release);
        shared.barrier.wait();
    });

    tree_res.0.into_inner().unwrap()
}

/// Одно дерево по уровням: у каждого узла — свой отрезок общего списка строк и гистограмма
/// (g, h) по корзинам. Гистограмму строим только меньшему ребёнку, у большего она — родитель
/// минус меньший. Значение листа сразу прибавляется к `pred` его строк.
#[allow(clippy::type_complexity)]
fn grow(
    ctx: &TreeCtx<'_>,
    rows: &mut [u32],
    spare: &mut Vec<u32>,
    gain_by_feature: &mut [f64],
    pred: &mut [f32],
) -> Tree {
    #[cfg(not(feature = "rayon"))]
    if ctx.p.depth > 0 && threads() > 1 && rows.len() >= 2048 {
        return grow_single_pool(ctx, rows, spare, gain_by_feature, pred);
    }
    let (pool, hscratch, c, gh, p) = (ctx.pool, ctx.hscratch, ctx.c, ctx.gh, ctx.p);
    let (bins, n, len) = (c.bins, gh.len(), rows.len());
    let mut nodes = vec![Node::leaf(0.0)];
    let mut node_meta = vec![(0.0f64, (f64::NEG_INFINITY, f64::INFINITY))];
    let mut cat_masks = Vec::new();
    spare.resize(len, 0);
    let root = histograms(pool, hscratch, c, gh, &[&rows[..]]).pop().expect("one job");
    let add = |pred: &mut [f32], rows: &[u32], v: f32| rows.iter().for_each(|&i| pred[i as usize] += v);
    // (номер узла, отрезок rows, гистограмма)
    let mut frontier: Vec<(usize, usize, usize, Hist)> = vec![(0, 0, len, root)];
    for level in 0..p.depth {
        let last = level + 1 == p.depth;
        // (левый, правый, a, m, b, гистограмма родителя, меньший ли левый)
        let node_splits = best_splits_frontier(ctx, &frontier);
        let mut split = Vec::new();
        for ((node, a, b, hist), (gt, ht, cand)) in frontier.into_iter().zip(node_splits) {
            let (pw, bnd) = node_meta[node];
            let Some((f, bin, cat_mask, default_left, gain)) = cand else {
                let (_, v) = leaf_smoothed_clamped(gt, ht, pw, bnd, p);
                nodes[node] = Node::leaf(v);
                add(pred, &rows[a..b], v);
                hscratch.put(hist);
                continue;
            };
            gain_by_feature[f] += gain;
            // устойчивое разбиение отрезка: левые — в начало rows, правые — через spare
            let col = &c.x_col[f * n..(f + 1) * n];
            let nan_bin = c.orig_n_bins[f] - 1;
            let m = a + partition_node(pool, &mut rows[a..b], spare, col, nan_bin, bin, cat_mask, default_left);
            // суммы детей — из гистограммы родителя по признаку разбиения
            let (gl, hl) = child_sums(ctx, &hist, (f, bin, cat_mask, default_left), gt, ht);
            let (li, ri) = (nodes.len(), nodes.len() + 1);
            let (wl_raw, vl) = leaf_smoothed_clamped(gl, hl, pw, bnd, p);
            let (wr_raw, vr) = leaf_smoothed_clamped(gt - gl, ht - hl, pw, bnd, p);
            let mono = ctx.monotone.get(f).copied().unwrap_or(0);
            let (bl, br) = split_bounds(mono, wl_raw, wr_raw, bnd);
            nodes.push(Node::leaf(vl));
            nodes.push(Node::leaf(vr));
            node_meta.push((wl_raw, bl));
            node_meta.push((wr_raw, br));
            let cat_idx = if !cat_mask.is_zero() {
                let ci = cat_masks.len();
                cat_masks.push(cat_mask);
                Some(ci)
            } else {
                None
            };
            let threshold = if !cat_mask.is_zero() { 0.0 } else { c.edges[f][bin] };
            nodes[node] = Node::split(f, threshold, cat_idx, li, ri, default_left);
            if last {
                add(pred, &rows[a..m], vl);
                add(pred, &rows[m..b], vr);
                hscratch.put(hist);
                continue;
            }
            split.push((li, ri, a, m, b, hist, m - a <= b - m));
        }
        let small: Vec<&[u32]> =
            split.iter().map(|&(_, _, a, m, b, _, left)| if left { &rows[a..m] } else { &rows[m..b] }).collect();
        let small = histograms(pool, hscratch, c, gh, &small);
        frontier = Vec::new();
        for ((li, ri, a, m, b, mut hist, left), hs) in split.into_iter().zip(small) {
            sub_hist(&mut hist, &hs);
            let (hl_, hr_) = if left { (hs, hist) } else { (hist, hs) };
            frontier.push((li, a, m, hl_));
            frontier.push((ri, m, b, hr_));
        }
    }
    // глубина 0: один лист без разбиений
    for (node, a, b, hist) in frontier {
        let (gt, ht) = totals(bins, &hist);
        let (pw, bnd) = node_meta[node];
        let (_, v) = leaf_smoothed_clamped(gt, ht, pw, bnd, p);
        nodes[node] = Node::leaf(v);
        add(pred, &rows[a..b], v);
        hscratch.put(hist);
    }
    Tree::Standard { nodes, cat_masks }
}

struct LeafCand {
    gain: f64,
    node: usize,
    a: usize,
    b: usize,
    depth: usize,
    hist: Hist,
    f: usize,
    bin: usize,
    cat_mask: CatMask,
    default_left: bool,
    gt: f64,
    ht: f64,
}

impl PartialEq for LeafCand {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node
    }
}
impl Eq for LeafCand {}
impl PartialOrd for LeafCand {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for LeafCand {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.gain.total_cmp(&other.gain).then_with(|| other.node.cmp(&self.node))
    }
}

/// Leaf-wise рост дерева (как в LightGBM): на каждом шаге делится лист с наибольшим `gain`
/// до достижения `p.max_leaves` листьев (при `p.depth > 0` глубина также ограничена `p.depth`).
fn grow_leafwise(
    ctx: &TreeCtx<'_>,
    rows: &mut [u32],
    spare: &mut Vec<u32>,
    gain_by_feature: &mut [f64],
    pred: &mut [f32],
) -> Tree {
    let (pool, hscratch, c, gh, p) = (ctx.pool, ctx.hscratch, ctx.c, ctx.gh, ctx.p);
    let (bins, n, len) = (c.bins, gh.len(), rows.len());
    let add = |pred: &mut [f32], rows: &[u32], v: f32| rows.iter().for_each(|&i| pred[i as usize] += v);
    let mut nodes = vec![Node::leaf(0.0)];
    let mut node_meta = vec![(0.0f64, (f64::NEG_INFINITY, f64::INFINITY))];
    let mut cat_masks = Vec::new();
    spare.resize(len, 0);
    let root = histograms(pool, hscratch, c, gh, &[&rows[..]]).pop().expect("one job");
    let (gt0, ht0) = totals(bins, &root);
    let mut heap = std::collections::BinaryHeap::new();
    if let Some((f, bin, cat_mask, default_left, gain)) = best_split(ctx, &root, gt0, ht0, 0) {
        heap.push(LeafCand { gain, node: 0, a: 0, b: len, depth: 0, hist: root, f, bin, cat_mask, default_left, gt: gt0, ht: ht0 });
    } else {
        let (_, v) = leaf_smoothed_clamped(gt0, ht0, 0.0, node_meta[0].1, p);
        nodes[0] = Node::leaf(v);
        add(pred, rows, v);
        hscratch.put(root);
        return Tree::Standard { nodes, cat_masks };
    }
    let mut leaves_count = 1usize;
    while leaves_count < p.max_leaves {
        let Some(mut cand) = heap.pop() else { break };
        gain_by_feature[cand.f] += cand.gain;
        let col = &c.x_col[cand.f * n..(cand.f + 1) * n];
        let nan_bin = c.orig_n_bins[cand.f] - 1;
        let m = cand.a + partition_node(pool, &mut rows[cand.a..cand.b], spare, col, nan_bin, cand.bin, cand.cat_mask, cand.default_left);
        let (li, ri) = (nodes.len(), nodes.len() + 1);
        nodes.push(Node::leaf(0.0));
        nodes.push(Node::leaf(0.0));
        let (pw, bnd) = node_meta[cand.node];
        let (gl, hl) = child_sums(ctx, &cand.hist, (cand.f, cand.bin, cand.cat_mask, cand.default_left), cand.gt, cand.ht);
        let (wl_raw, vl) = leaf_smoothed_clamped(gl, hl, pw, bnd, p);
        let (wr_raw, vr) = leaf_smoothed_clamped(cand.gt - gl, cand.ht - hl, pw, bnd, p);
        let mono = ctx.monotone.get(cand.f).copied().unwrap_or(0);
        let (bl, br) = split_bounds(mono, wl_raw, wr_raw, bnd);
        node_meta.push((wl_raw, bl));
        node_meta.push((wr_raw, br));
        let cat_idx = if !cand.cat_mask.is_zero() {
            let ci = cat_masks.len();
            cat_masks.push(cand.cat_mask);
            Some(ci)
        } else {
            None
        };
        let threshold = if !cand.cat_mask.is_zero() { 0.0 } else { c.edges[cand.f][cand.bin] };
        nodes[cand.node] = Node::split(cand.f, threshold, cat_idx, li, ri, cand.default_left);
        leaves_count += 1;

        let child_depth = cand.depth + 1;
        let can_split_children = (p.depth == 0 || child_depth < p.depth) && leaves_count < p.max_leaves;
        if !can_split_children {
            nodes[li] = Node::leaf(vl);
            nodes[ri] = Node::leaf(vr);
            add(pred, &rows[cand.a..m], vl);
            add(pred, &rows[m..cand.b], vr);
            hscratch.put(cand.hist);
            continue;
        }

        let left_smaller = m - cand.a <= cand.b - m;
        let small_rows = if left_smaller { &rows[cand.a..m] } else { &rows[m..cand.b] };
        let small_hist = histograms(pool, hscratch, c, gh, &[small_rows]).pop().expect("one job");
        sub_hist(&mut cand.hist, &small_hist);
        let (hl_, hr_) = if left_smaller { (small_hist, cand.hist) } else { (cand.hist, small_hist) };
        for (cnode, ca, cb, chist) in [(li, cand.a, m, hl_), (ri, m, cand.b, hr_)] {
            let (gt, ht) = totals(bins, &chist);
            if let Some((f, bin, cat_mask, default_left, gain)) = best_split(ctx, &chist, gt, ht, cnode) {
                heap.push(LeafCand { gain, node: cnode, a: ca, b: cb, depth: child_depth, hist: chist, f, bin, cat_mask, default_left, gt, ht });
            } else {
                let (cpw, cbnd) = node_meta[cnode];
                let (_, v) = leaf_smoothed_clamped(gt, ht, cpw, cbnd, p);
                nodes[cnode] = Node::leaf(v);
                add(pred, &rows[ca..cb], v);
                hscratch.put(chist);
            }
        }
    }
    for cand in heap {
        let (cpw, cbnd) = node_meta[cand.node];
        let (_, v) = leaf_smoothed_clamped(cand.gt, cand.ht, cpw, cbnd, p);
        nodes[cand.node] = Node::leaf(v);
        add(pred, &rows[cand.a..cand.b], v);
        hscratch.put(cand.hist);
    }
    Tree::Standard { nodes, cat_masks }
}

/// Симметричное (Oblivious) дерево: все узлы уровня делятся по одной паре (признак, порог).
fn grow_symmetric(
    ctx: &TreeCtx<'_>,
    rows: &mut [u32],
    spare: &mut Vec<u32>,
    gain_by_feature: &mut [f64],
    pred: &mut [f32],
) -> Tree {
    let (pool, hscratch, c, gh, p) = (ctx.pool, ctx.hscratch, ctx.c, ctx.gh, ctx.p);
    let (bins, n, len) = (c.bins, gh.len(), rows.len());
    let leaf = |gs: f64, hs: f64| (-soft_thresh(gs, p.alpha as f64) / (hs + p.lambda as f64)) as f32 * p.learning_rate;
    spare.resize(len, 0);
    let root = histograms(pool, hscratch, c, gh, &[&rows[..]]).pop().expect("one job");
    let mut frontier: Vec<(usize, usize, Hist)> = vec![(0, len, root)];
    let mut levels: Vec<SymSplit> = Vec::with_capacity(p.depth);

    for _ in 0..p.depth {
        let Some((f, bin, default_left, gain)) = best_symmetric_split(ctx, &frontier) else {
            break;
        };
        gain_by_feature[f] += gain;
        let col = &c.x_col[f * n..(f + 1) * n];
        let nan_bin = c.orig_n_bins[f] - 1;
        let mut split = Vec::with_capacity(frontier.len());
        for (a, b, hist) in frontier {
            let m = a + partition_node(pool, &mut rows[a..b], spare, col, nan_bin, bin, CatMask::ZERO, default_left);
            split.push((a, m, b, hist, m - a <= b - m));
        }
        levels.push(SymSplit { feature: f, threshold: c.edges[f][bin], cat_mask: CatMask::ZERO, default_left });
        let small: Vec<&[u32]> =
            split.iter().map(|&(a, m, b, _, left)| if left { &rows[a..m] } else { &rows[m..b] }).collect();
        let small = histograms(pool, hscratch, c, gh, &small);
        frontier = Vec::with_capacity(split.len() * 2);
        for ((a, m, b, mut hist, left), hs) in split.into_iter().zip(small) {
            for (pa, sb) in hist.iter_mut().zip(&hs) {
                pa.0 -= sb.0;
                pa.1 -= sb.1;
            }
            let (hl_, hr_) = if left { (hs, hist) } else { (hist, hs) };
            frontier.push((a, m, hl_));
            frontier.push((m, b, hr_));
        }
    }

    let mut leaves = Vec::with_capacity(frontier.len());
    for (a, b, hist) in frontier {
        let (gt, ht) = totals(bins, &hist);
        let v = leaf(gt, ht);
        leaves.push(v);
        for &i in &rows[a..b] {
            pred[i as usize] += v;
        }
        hscratch.put(hist);
    }
    Tree::Symmetric { levels, leaves }
}

fn best_symmetric_split(
    ctx: &TreeCtx<'_>,
    frontier: &[(usize, usize, Hist)],
) -> Option<(usize, usize, bool, f64)> {
    let (c, p, features) = (ctx.c, ctx.p, ctx.features);
    let bins = c.bins;
    let (lambda, alpha, gamma) = (p.lambda as f64, p.alpha as f64, p.min_split_gain as f64);
    let min_h = p.min_child_hessian as f64;
    let node_totals: Vec<(f64, f64, f64)> = frontier
        .iter()
        .map(|(_, _, h)| {
            let (gt, ht) = totals(bins, h);
            let gs = soft_thresh(gt, alpha);
            (gt, ht, gs * gs / (ht + lambda))
        })
        .collect();
    let mut best: Option<(usize, usize, bool, f64)> = None;
    for f in 0..c.orig_d {
        let nb = c.orig_n_bins[f];
        if nb < 3 || !features[f] || c.cat_counts[f] > 0 || c.efb.is_some_and(|e| e.feat_to_col[f].1.is_some()) {
            continue;
        }
        let col_idx = c.efb.map_or(f, |e| e.feat_to_col[f].0);
        let off = bins.offset[col_idx];
        let mut gl_state = vec![(0.0f64, 0.0f64); frontier.len()];
        for bin in 0..nb - 2 {
            let mut gain_left = 0.0f64;
            let mut gain_right = 0.0f64;
            let mut any_left = false;
            let mut any_right = false;
            for (u_idx, (_, _, hist)) in frontier.iter().enumerate() {
                let row = &hist[off..off + nb];
                gl_state[u_idx].0 += row[bin].0 as f64;
                gl_state[u_idx].1 += row[bin].1 as f64;
                let (gt, ht, parent) = node_totals[u_idx];
                let (nan_g, nan_h) = (row[nb - 1].0 as f64, row[nb - 1].1 as f64);
                let (gl0, hl0) = (gl_state[u_idx].0 + nan_g, gl_state[u_idx].1 + nan_h);
                let (gr0, hr0) = (gt - gl0, ht - hl0);
                if hl0 >= min_h && hr0 >= min_h {
                    let g = soft_thresh(gl0, alpha).powi(2) / (hl0 + lambda)
                        + soft_thresh(gr0, alpha).powi(2) / (hr0 + lambda)
                        - parent
                        - gamma;
                    if g > 0.0 {
                        gain_left += g;
                        any_left = true;
                    }
                }
                let (gl1, hl1) = gl_state[u_idx];
                let (gr1, hr1) = (gt - gl1, ht - hl1);
                if hl1 >= min_h && hr1 >= min_h {
                    let g = soft_thresh(gl1, alpha).powi(2) / (hl1 + lambda)
                        + soft_thresh(gr1, alpha).powi(2) / (hr1 + lambda)
                        - parent
                        - gamma;
                    if g > 0.0 {
                        gain_right += g;
                        any_right = true;
                    }
                }
            }
            if any_left && gain_left > 1e-9 && best.is_none_or(|(_, _, _, b)| gain_left > b) {
                best = Some((f, bin, true, gain_left));
            }
            if any_right && gain_right > 1e-9 && best.is_none_or(|(_, _, _, b)| gain_right > b) {
                best = Some((f, bin, false, gain_right));
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
enum VecGh<'a> {
    Row8(&'a [f32], usize, usize),
    PerClass(&'a [Vec<(f32, f32)>]),
}

impl VecGh<'_> {
    #[inline]
    fn k(&self) -> usize {
        match *self {
            VecGh::Row8(_, k, _) => k,
            VecGh::PerClass(s) => s.len(),
        }
    }
    #[inline]
    fn n(&self) -> usize {
        match *self {
            VecGh::Row8(_, _, n) => n,
            VecGh::PerClass(s) => s[0].len(),
        }
    }
    #[inline]
    fn get(&self, cls: usize, i: usize) -> (f32, f32) {
        match *self {
            VecGh::Row8(buf, _, _) => (buf[i * 16 + cls], buf[i * 16 + 8 + cls]),
            VecGh::PerClass(s) => s[cls][i],
        }
    }
}

/// AVX2-накопление гистограммы для одного признака (`nb <= 64`) и до 8 классов сразу.
/// # Safety
/// Вызывающий гарантирует поддержку `avx2`, `k <= 8`, `col.len() == n`, все `r < n` и `gh_row.len() >= n * 16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hist_vec64_avx2(col: &[u8], rows: &[u32], gh_row: &[f32], buf: &mut [[f32; 16]; 64]) {
    use std::arch::x86_64::*;
    buf.fill([0.0f32; 16]);
    let gh_ptr = gh_row.as_ptr();
    let col_ptr = col.as_ptr();
    let buf_ptr = buf.as_mut_ptr() as *mut f32;
    for &r in rows {
        let i = r as usize;
        // SAFETY: `i < col.len()`, `i * 16 + 15 < gh_row.len()`, `b < 64`.
        unsafe {
            let b = (*col_ptr.add(i) as usize) & 63;
            let src = gh_ptr.add(i * 16);
            let dst = buf_ptr.add(b * 16);
            let vg = _mm256_loadu_ps(src);
            let vh = _mm256_loadu_ps(src.add(8));
            let bg = _mm256_loadu_ps(dst);
            let bh = _mm256_loadu_ps(dst.add(8));
            _mm256_storeu_ps(dst, _mm256_add_ps(bg, vg));
            _mm256_storeu_ps(dst.add(8), _mm256_add_ps(bh, vh));
        }
    }
}

fn histograms_vec(
    pool: &ThreadPool,
    scratch: &HistScratch,
    c: &Columns,
    gh_k: VecGh<'_>,
    jobs: &[&[u32]],
) -> Vec<Vec<Hist>> {
    let k = gh_k.k();
    let total: usize = jobs.iter().map(|j| j.len()).sum();
    let t = threads();
    let n = gh_k.n();
    let mut out: Vec<Vec<Hist>> = (0..k)
        .map(|_| (0..jobs.len()).map(|_| scratch.take(true)).collect())
        .collect();
    if total == 0 {
        return out;
    }
    if total < 1024 || t <= 1 {
        for (cls, out_cls) in out.iter_mut().enumerate().take(k) {
            for (job_idx, &rows) in jobs.iter().enumerate() {
                for &r in rows {
                    let i = r as usize;
                    let (gi, hi) = gh_k.get(cls, i);
                    let row_bins = &c.x_bin[i * c.d..(i + 1) * c.d];
                    for (&off, &b) in c.bins.offset.iter().zip(row_bins.iter()) {
                        let cell = &mut out_cls[job_idx][off + b as usize];
                        cell.0 += gi;
                        cell.1 += hi;
                    }
                }
            }
        }
        return out;
    }
    if jobs.len() * c.d >= t * 2 && c.bins.n_bins.iter().all(|&b| b <= 256) {
        #[derive(Clone, Copy)]
        struct DisjointVec(*mut (f32, f32));
        // SAFETY: каждая пара `(job_idx, f)` пишет только в непересекающийся диапазон `[off..off + nb]` каждого класса `cls`.
        unsafe impl Send for DisjointVec {}
        // SAFETY: каждая пара `(job_idx, f)` пишет только в непересекающийся диапазон `[off..off + nb]` каждого класса `cls`.
        unsafe impl Sync for DisjointVec {}

        let ptrs: Vec<Vec<DisjointVec>> = out
            .iter_mut()
            .map(|cls_h| cls_h.iter_mut().map(|h| DisjointVec(h.as_mut_ptr())).collect())
            .collect();
        let total_tasks = jobs.len() * c.d;
        let tn = t.min(total_tasks);
        let next = std::sync::atomic::AtomicUsize::new(0);
        pool.run(tn, &|_wid| {
            let mut buf64 = vec![[(0.0f32, 0.0f32); 64]; k];
            let mut buf64_avx = [[0.0f32; 16]; 64];
            let mut buf256: Vec<[(f32, f32); 256]> = Vec::new();
            loop {
                let task_id = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if task_id >= total_tasks {
                    break;
                }
                let job_idx = task_id / c.d;
                let f = task_id % c.d;
                let off = c.bins.offset[f];
                let nb = c.bins.n_bins[f];
                let col = &c.hist_x_col[f * n..(f + 1) * n];
                let rows = jobs[job_idx];
                if nb <= 64 {
                    if let VecGh::Row8(row_buf, _, _) = gh_k {
                        #[cfg(target_arch = "x86_64")]
                        {
                            // SAFETY: `VecGh::Row8` создаётся только при проверенном `avx2` и `k <= 8`, `row_buf.len() == n * 16`.
                            unsafe { hist_vec64_avx2(col, rows, row_buf, &mut buf64_avx) };
                            for cls in 0..k {
                                // SAFETY: `(job_idx, f)` уникален и пишет в непересекающийся `[off..off + nb]`.
                                let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[cls][job_idx].0.add(off), nb) };
                                for b in 0..nb {
                                    dst[b] = (buf64_avx[b][cls], buf64_avx[b][8 + cls]);
                                }
                            }
                            continue;
                        }
                    }
                    let _ = &mut buf64_avx;
                    for h in &mut buf64 {
                        h.fill((0.0, 0.0));
                    }
                    for &r in rows {
                        let i = r as usize;
                        let b = (col[i] as usize) & 63;
                        for (cls, b64) in buf64.iter_mut().enumerate().take(k) {
                            let (g, h) = gh_k.get(cls, i);
                            b64[b].0 += g;
                            b64[b].1 += h;
                        }
                    }
                    for cls in 0..k {
                        // SAFETY: `(job_idx, f)` уникален и пишет в непересекающийся `[off..off + nb]`.
                        let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[cls][job_idx].0.add(off), nb) };
                        dst.copy_from_slice(&buf64[cls][..nb]);
                    }
                } else {
                    if buf256.is_empty() {
                        buf256.resize(k, [(0.0f32, 0.0f32); 256]);
                    }
                    for h in &mut buf256 {
                        h.fill((0.0, 0.0));
                    }
                    for &r in rows {
                        let i = r as usize;
                        let b = col[i] as usize;
                        for (cls, b256) in buf256.iter_mut().enumerate().take(k) {
                            let (g, h) = gh_k.get(cls, i);
                            b256[b].0 += g;
                            b256[b].1 += h;
                        }
                    }
                    for cls in 0..k {
                        // SAFETY: `(job_idx, f)` уникален и пишет в непересекающийся `[off..off + nb]`.
                        let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[cls][job_idx].0.add(off), nb) };
                        dst.copy_from_slice(&buf256[cls][..nb]);
                    }
                }
            }
        });
        return out;
    }

    let piece = (total / t).max(1024);
    let tasks: Vec<(usize, &[u32])> =
        jobs.iter().enumerate().flat_map(|(j, r)| r.chunks(piece).map(move |p| (j, p))).collect();
    let nt = tasks.len();
    let used = t.min(nt);
    let need = k * jobs.len();
    pool.run(used, &|wid| {
        let k0 = wid * nt / used;
        let k1 = (wid + 1) * nt / used;
        let mut local = scratch.per_thread[wid].lock().unwrap();
        while local.len() < need {
            local.push(vec![(0.0, 0.0); scratch.bins_total]);
        }
        for hbuf in local.iter_mut().take(need) {
            hbuf.fill((0.0, 0.0));
        }
        let offsets = &c.bins.offset;
        for &(job, rows) in &tasks[k0..k1] {
            for &r in rows {
                let i = r as usize;
                let row_bins = &c.x_bin[i * c.d..(i + 1) * c.d];
                for cls in 0..k {
                    let (gi, hi) = gh_k.get(cls, i);
                    let hist = &mut local[cls * jobs.len() + job];
                    for (&off, &b) in offsets.iter().zip(row_bins.iter()) {
                        let cell = &mut hist[off + b as usize];
                        cell.0 += gi;
                        cell.1 += hi;
                    }
                }
            }
        }
    });
    for slot in scratch.per_thread.iter().take(used) {
        let local = slot.lock().unwrap();
        for cls in 0..k {
            for job in 0..jobs.len() {
                add_hist(&mut out[cls][job], &local[cls * jobs.len() + job]);
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_leaf(
    node: usize,
    row_slice: &[u32],
    sums: impl Iterator<Item = (f64, f64)>,
    k: usize,
    p: &Params,
    leaves: &mut Vec<f32>,
    pred: &mut [f32],
    nodes: &mut [Node],
) {
    let leaf_idx = leaves.len() / k;
    for (gt, ht) in sums {
        let (_, v) = leaf_smoothed_clamped(gt, ht, 0.0, (f64::NEG_INFINITY, f64::INFINITY), p);
        leaves.push(v);
    }
    let lslice = &leaves[leaf_idx * k..(leaf_idx + 1) * k];
    for &i in row_slice {
        let dst = &mut pred[i as usize * k..(i as usize + 1) * k];
        for (dv, &sv) in dst.iter_mut().zip(lslice) {
            *dv += sv;
        }
    }
    nodes[node] = Node::leaf(leaf_idx as f32);
}

struct VecLeafCand {
    gain: f64,
    node: usize,
    a: usize,
    b: usize,
    depth: usize,
    hists: Vec<Hist>,
    f: usize,
    bin: usize,
    cat_mask: CatMask,
    default_left: bool,
}

impl PartialEq for VecLeafCand {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node
    }
}
impl Eq for VecLeafCand {}
impl PartialOrd for VecLeafCand {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for VecLeafCand {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.gain.total_cmp(&other.gain).then_with(|| other.node.cmp(&self.node))
    }
}

#[allow(clippy::type_complexity)]
fn grow_vector_leaf_lw(
    ctx: &TreeCtx<'_>,
    gh_k: VecGh<'_>,
    rows: &mut [u32],
    spare: &mut Vec<u32>,
    gain_by_feature: &mut [f64],
    pred: &mut [f32],
) -> Tree {
    let (pool, hscratch, c, p) = (ctx.pool, ctx.hscratch, ctx.c, ctx.p);
    let k = gh_k.k();
    let (bins, n, len) = (c.bins, gh_k.n(), rows.len());
    spare.resize(len, 0);
    let mut nodes = vec![Node::leaf(0.0)];
    let mut leaves: Vec<f32> = Vec::new();
    let mut cat_masks: Vec<CatMask> = Vec::new();
    let mut root_by_cls = histograms_vec(pool, hscratch, c, gh_k, &[&rows[..]]);
    let root_hists: Vec<Hist> = (0..k).map(|cls| std::mem::take(&mut root_by_cls[cls][0])).collect();
    let mut heap = std::collections::BinaryHeap::new();
    if let Some((f, bin, cat_mask, default_left, gain)) = best_split_vec(ctx, &root_hists, 0) {
        heap.push(VecLeafCand { gain, node: 0, a: 0, b: len, depth: 0, hists: root_hists, f, bin, cat_mask, default_left });
    } else {
        emit_vec_leaf(0, rows, root_hists.iter().map(|h| totals(bins, h)), k, p, &mut leaves, pred, &mut nodes);
        for h in root_hists {
            hscratch.put(h);
        }
        return Tree::VectorLeaf { nodes, cat_masks, k, leaves };
    }
    let mut leaves_count = 1usize;
    while leaves_count < p.max_leaves {
        let Some(mut cand) = heap.pop() else { break };
        gain_by_feature[cand.f] += cand.gain;
        let col = &c.x_col[cand.f * n..(cand.f + 1) * n];
        let nan_bin = c.orig_n_bins[cand.f] - 1;
        let m = cand.a + partition_node(pool, &mut rows[cand.a..cand.b], spare, col, nan_bin, cand.bin, cand.cat_mask, cand.default_left);
        let (li, ri) = (nodes.len(), nodes.len() + 1);
        nodes.push(Node::leaf(0.0));
        nodes.push(Node::leaf(0.0));
        let cat_idx = if !cand.cat_mask.is_zero() {
            let ci = cat_masks.len();
            cat_masks.push(cand.cat_mask);
            Some(ci)
        } else {
            None
        };
        let threshold = if !cand.cat_mask.is_zero() { 0.0 } else { c.edges[cand.f][cand.bin] };
        nodes[cand.node] = Node::split(cand.f, threshold, cat_idx, li, ri, cand.default_left);
        leaves_count += 1;

        let child_depth = cand.depth + 1;
        let can_split_children = (p.depth == 0 || child_depth < p.depth) && leaves_count < p.max_leaves;
        if !can_split_children {
            for &(cnode, ca, cb) in &[(li, cand.a, m), (ri, m, cand.b)] {
                let sums = (0..k).map(|cls| {
                    let (mut gs, mut hs) = (0.0f64, 0.0f64);
                    for &i in &rows[ca..cb] {
                        let (g, h) = gh_k.get(cls, i as usize);
                        gs += g as f64;
                        hs += h as f64;
                    }
                    (gs, hs)
                });
                emit_vec_leaf(cnode, &rows[ca..cb], sums, k, p, &mut leaves, pred, &mut nodes);
            }
            for h in cand.hists {
                hscratch.put(h);
            }
            continue;
        }

        let left_smaller = m - cand.a <= cand.b - m;
        let small_rows = if left_smaller { &rows[cand.a..m] } else { &rows[m..cand.b] };
        let mut small_by_cls = histograms_vec(pool, hscratch, c, gh_k, &[small_rows]);
        let mut hl = Vec::with_capacity(k);
        let mut hr = Vec::with_capacity(k);
        for cls in 0..k {
            let sh = std::mem::take(&mut small_by_cls[cls][0]);
            sub_hist(&mut cand.hists[cls], &sh);
            if left_smaller {
                hl.push(sh);
            } else {
                hr.push(sh);
            }
        }
        if left_smaller {
            hr = cand.hists;
        } else {
            hl = cand.hists;
        }
        for (cnode, ca, cb, chists) in [(li, cand.a, m, hl), (ri, m, cand.b, hr)] {
            if let Some((f, bin, cat_mask, default_left, gain)) = best_split_vec(ctx, &chists, cnode) {
                heap.push(VecLeafCand { gain, node: cnode, a: ca, b: cb, depth: child_depth, hists: chists, f, bin, cat_mask, default_left });
            } else {
                emit_vec_leaf(cnode, &rows[ca..cb], chists.iter().map(|h| totals(bins, h)), k, p, &mut leaves, pred, &mut nodes);
                for h in chists {
                    hscratch.put(h);
                }
            }
        }
    }
    for cand in heap {
        emit_vec_leaf(cand.node, &rows[cand.a..cand.b], cand.hists.iter().map(|h| totals(bins, h)), k, p, &mut leaves, pred, &mut nodes);
        for h in cand.hists {
            hscratch.put(h);
        }
    }
    Tree::VectorLeaf { nodes, cat_masks, k, leaves }
}

#[allow(clippy::type_complexity)]
fn grow_vector_leaf(
    ctx: &TreeCtx<'_>,
    gh_k: VecGh<'_>,
    rows: &mut [u32],
    spare: &mut Vec<u32>,
    gain_by_feature: &mut [f64],
    pred: &mut [f32],
) -> Tree {
    if ctx.p.max_leaves >= 2 {
        return grow_vector_leaf_lw(ctx, gh_k, rows, spare, gain_by_feature, pred);
    }
    let (pool, hscratch, c, p) = (ctx.pool, ctx.hscratch, ctx.c, ctx.p);
    let k = gh_k.k();
    let (bins, n, len) = (c.bins, gh_k.n(), rows.len());
    spare.resize(len, 0);
    let mut nodes = vec![Node::leaf(0.0)];
    let mut leaves: Vec<f32> = Vec::new();
    let mut cat_masks: Vec<CatMask> = Vec::new();
    let mut root_by_cls = histograms_vec(pool, hscratch, c, gh_k, &[&rows[..]]);
    let root_hists: Vec<Hist> = (0..k).map(|cls| std::mem::take(&mut root_by_cls[cls][0])).collect();
    let mut frontier: Vec<(usize, usize, usize, Vec<Hist>)> = vec![(0, 0, len, root_hists)];

    for level in 0..p.depth {
        let last = level + 1 == p.depth;
        let cands = best_splits_vec_frontier(ctx, &frontier);
        let mut split = Vec::new();
        for ((node, a, b, hists), cand) in frontier.into_iter().zip(cands) {
            let Some((f, bin, cat_mask, default_left, gain)) = cand else {
                emit_vec_leaf(node, &rows[a..b], hists.iter().map(|h| totals(bins, h)), k, p, &mut leaves, pred, &mut nodes);
                for h in hists {
                    hscratch.put(h);
                }
                continue;
            };
            gain_by_feature[f] += gain;
            let col = &c.x_col[f * n..(f + 1) * n];
            let nan_bin = c.orig_n_bins[f] - 1;
            let m = a + partition_node(pool, &mut rows[a..b], spare, col, nan_bin, bin, cat_mask, default_left);
            let (li, ri) = (nodes.len(), nodes.len() + 1);
            nodes.push(Node::leaf(0.0));
            nodes.push(Node::leaf(0.0));
            let cat_idx = if !cat_mask.is_zero() {
                let ci = cat_masks.len();
                cat_masks.push(cat_mask);
                Some(ci)
            } else {
                None
            };
            let threshold = if !cat_mask.is_zero() { 0.0 } else { c.edges[f][bin] };
            nodes[node] = Node::split(f, threshold, cat_idx, li, ri, default_left);
            if last {
                for &(cnode, ca, cb) in &[(li, a, m), (ri, m, b)] {
                    let sums = (0..k).map(|cls| {
                        let (mut gs, mut hs) = (0.0f64, 0.0f64);
                        for &i in &rows[ca..cb] {
                            let (g, h) = gh_k.get(cls, i as usize);
                            gs += g as f64;
                            hs += h as f64;
                        }
                        (gs, hs)
                    });
                    emit_vec_leaf(cnode, &rows[ca..cb], sums, k, p, &mut leaves, pred, &mut nodes);
                }
                for h in hists {
                    hscratch.put(h);
                }
                continue;
            }
            split.push((li, ri, a, m, b, hists, m - a <= b - m));
        }
        if split.is_empty() {
            frontier = Vec::new();
            break;
        }
        let small_refs: Vec<&[u32]> =
            split.iter().map(|&(_, _, a, m, b, _, left)| if left { &rows[a..m] } else { &rows[m..b] }).collect();
        let mut small_by_cls = histograms_vec(pool, hscratch, c, gh_k, &small_refs);
        frontier = Vec::with_capacity(split.len() * 2);
        for (idx, (li, ri, a, m, b, mut hists, left)) in split.into_iter().enumerate() {
            let mut hl = Vec::with_capacity(k);
            let mut hr = Vec::with_capacity(k);
            for cls in 0..k {
                let sh = std::mem::take(&mut small_by_cls[cls][idx]);
                sub_hist(&mut hists[cls], &sh);
                if left {
                    hl.push(sh);
                } else {
                    hr.push(sh);
                }
            }
            if left {
                hr = hists;
            } else {
                hl = hists;
            }
            frontier.push((li, a, m, hl));
            frontier.push((ri, m, b, hr));
        }
    }
    for (node, a, b, hists) in frontier {
        emit_vec_leaf(node, &rows[a..b], hists.iter().map(|h| totals(bins, h)), k, p, &mut leaves, pred, &mut nodes);
        for h in hists {
            hscratch.put(h);
        }
    }
    Tree::VectorLeaf { nodes, cat_masks, k, leaves }
}

fn best_split_vec(ctx: &TreeCtx<'_>, hists: &[Hist], node_id: usize) -> SplitCand {
    best_split_vec_impl(ctx, hists, node_id, true)
}

fn best_splits_vec_frontier(ctx: &TreeCtx<'_>, frontier: &[(usize, usize, usize, Vec<Hist>)]) -> Vec<SplitCand> {
    if frontier.len() == 1 {
        return vec![best_split_vec_impl(ctx, &frontier[0].3, frontier[0].0, true)];
    }
    let tn = threads().min(frontier.len());
    if tn > 1 {
        let slots: Vec<std::sync::Mutex<SplitCand>> =
            (0..frontier.len()).map(|_| std::sync::Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        ctx.pool.run(tn, &|_wid| {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= frontier.len() {
                    break;
                }
                *slots[k].lock().unwrap() = best_split_vec_impl(ctx, &frontier[k].3, frontier[k].0, false);
            }
        });
        return slots.into_iter().map(|s| s.into_inner().unwrap()).collect();
    }
    frontier
        .iter()
        .map(|(node, _, _, hists)| best_split_vec_impl(ctx, hists, *node, false))
        .collect()
}

fn best_split_vec_impl(ctx: &TreeCtx<'_>, hists: &[Hist], node_id: usize, allow_par: bool) -> SplitCand {
    let (c, p) = (ctx.c, ctx.p);
    let k = hists.len();
    let (lambda, alpha, gamma) = (p.lambda as f64, p.alpha as f64, p.min_split_gain as f64);
    let min_h = p.min_child_hessian as f64;
    let nseed = ctx.tree_seed ^ ((node_id as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let mut gt_k = Vec::with_capacity(k);
    let mut ht_k = Vec::with_capacity(k);
    let mut parent_sum = 0.0f64;
    for h in hists {
        let (gt, ht) = totals(c.bins, h);
        let gs = soft_thresh(gt, alpha);
        parent_sum += gs * gs / (ht + lambda);
        gt_k.push(gt);
        ht_k.push(ht);
    }
    let eval_range = |range: std::ops::Range<usize>| -> SplitCand {
        let mut best: SplitCand = None;
        let mut scores = [0.0f32; 64];
        let mut hl_tot = [0.0f32; 64];
        let (lam32, alpha32, min_h32) = (lambda as f32, alpha as f32, min_h as f32);
        for f in range {
            let nb = c.orig_n_bins[f];
            if nb < 3 || !ctx.features[f] || !node_col_keep(nseed, f, p.colsample_bynode) {
                continue;
            }
            if c.cat_counts[f] > 0 {
                continue;
            }
            let m = nb - 2;
            if m > 64 {
                continue;
            }
            if let Some((col_idx, Some(item_idx))) = c.efb.map(|e| e.feat_to_col[f]) {
                let EfbCol::Bundle(ref items) = c.efb.unwrap().cols[col_idx] else { continue };
                let it = &items[item_idx];
                let nz_cnt = it.nb_orig - 2;
                scores[..m].fill(0.0);
                hl_tot[..m].fill(0.0);
                let mut ht_tot = 0.0f32;
                for cls in 0..k {
                    let brow = &hists[cls][c.bins.offset[col_idx]..c.bins.offset[col_idx] + c.bins.n_bins[col_idx]];
                    let (mut nz_g, mut nz_h) = (0.0f32, 0.0f32);
                    for &(bg, bh) in &brow[it.b_off..it.b_off + nz_cnt] {
                        nz_g += bg;
                        nz_h += bh;
                    }
                    let (gt, ht) = (gt_k[cls] as f32, ht_k[cls] as f32);
                    let (zg, zh) = (gt - nz_g, ht - nz_h);
                    ht_tot += ht;
                    let (mut gl_b, mut hl_b) = (0.0f32, 0.0f32);
                    for ob in 0..m {
                        let (bg, bh) = if ob == it.zero_bin {
                            (zg, zh)
                        } else {
                            let mapped = it.b_off + if ob > it.zero_bin { ob - 1 } else { ob };
                            brow[mapped]
                        };
                        gl_b += bg;
                        hl_b += bh;
                        let (gr, hr) = (gt - gl_b, ht - hl_b);
                        if alpha32 <= 0.0 {
                            scores[ob] += gl_b * gl_b / (hl_b + lam32) + gr * gr / (hr + lam32);
                        } else {
                            let (gls, grs) = (soft_thresh(gl_b as f64, alpha), soft_thresh(gr as f64, alpha));
                            scores[ob] += (gls * gls / (hl_b as f64 + lambda) + grs * grs / (hr as f64 + lambda)) as f32;
                        }
                        hl_tot[ob] += hl_b;
                    }
                }
                for ob in 0..m {
                    let hl = hl_tot[ob];
                    let hr = ht_tot - hl;
                    if hl < min_h32 || hr < min_h32 {
                        continue;
                    }
                    let gain = scores[ob] as f64 - parent_sum - gamma;
                    if gain > 1e-9 && best.is_none_or(|(_, _, _, _, b)| gain > b) {
                        best = Some((f, ob, CatMask::ZERO, true, gain));
                    }
                }
                continue;
            }
            let col_idx = c.efb.map_or(f, |e| e.feat_to_col[f].0);
            let off = c.bins.offset[col_idx];
            let any_nan = hists.iter().any(|h| h[off + nb - 1].1 > 0.0);
            let dirs: &[bool] = if any_nan { &[true, false] } else { &[true] };
            for &def_left in dirs {
                scores[..m].fill(0.0);
                hl_tot[..m].fill(0.0);
                let mut ht_tot = 0.0f32;
                for cls in 0..k {
                    let row = &hists[cls][off..off + nb];
                    let (nan_g, nan_h) = if def_left { row[nb - 1] } else { (0.0, 0.0) };
                    let (gt, ht) = (gt_k[cls] as f32, ht_k[cls] as f32);
                    ht_tot += ht;
                    let (mut gl_b, mut hl_b) = (nan_g, nan_h);
                    if alpha32 <= 0.0 {
                        for bin in 0..m {
                            gl_b += row[bin].0;
                            hl_b += row[bin].1;
                            let (gr, hr) = (gt - gl_b, ht - hl_b);
                            scores[bin] += gl_b * gl_b / (hl_b + lam32) + gr * gr / (hr + lam32);
                            hl_tot[bin] += hl_b;
                        }
                    } else {
                        for bin in 0..m {
                            gl_b += row[bin].0;
                            hl_b += row[bin].1;
                            let (gr, hr) = (gt - gl_b, ht - hl_b);
                            let (gls, grs) = (soft_thresh(gl_b as f64, alpha), soft_thresh(gr as f64, alpha));
                            scores[bin] += (gls * gls / (hl_b as f64 + lambda) + grs * grs / (hr as f64 + lambda)) as f32;
                            hl_tot[bin] += hl_b;
                        }
                    }
                }
                for bin in 0..m {
                    let hl = hl_tot[bin];
                    let hr = ht_tot - hl;
                    if hl < min_h32 || hr < min_h32 {
                        continue;
                    }
                    let gain = scores[bin] as f64 - parent_sum - gamma;
                    if gain > 1e-9 && best.is_none_or(|(_, _, _, _, b)| gain > b) {
                        best = Some((f, bin, CatMask::ZERO, def_left, gain));
                    }
                }
            }
        }
        best
    };
    if allow_par && c.orig_d >= 16 {
        let tn = threads().min(c.orig_d / 4).max(1);
        if tn > 1 {
            let chunk = c.orig_d.div_ceil(tn);
            let slots: Vec<std::sync::Mutex<SplitCand>> = (0..tn).map(|_| std::sync::Mutex::new(None)).collect();
            ctx.pool.run(tn, &|wid| {
                let f0 = wid * chunk;
                let f1 = (f0 + chunk).min(c.orig_d);
                if f0 < f1 {
                    *slots[wid].lock().unwrap() = eval_range(f0..f1);
                }
            });
            let mut best: SplitCand = None;
            for s in slots {
                if let Some(cand) = s.into_inner().unwrap() {
                    if best.is_none_or(|b| cand.4 > b.4 || (cand.4 == b.4 && cand.0 < b.0)) {
                        best = Some(cand);
                    }
                }
            }
            return best;
        }
    }
    eval_range(0..c.orig_d)
}

/// Σg и Σh узла — по корзинам первого признака (каждая строка лежит ровно в одной).
fn totals(bins: &Bins, hist: &[(f32, f32)]) -> (f64, f64) {
    hist[..bins.n_bins[0]].iter().fold((0.0, 0.0), |(a, b), c| (a + c.0 as f64, b + c.1 as f64))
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

type SplitCand = Option<(usize, usize, CatMask, bool, f64)>;

/// Поиск лучшего сплита для всех узлов уровня за один барьер `ThreadPool`.
fn best_splits_frontier(ctx: &TreeCtx<'_>, frontier: &[(usize, usize, usize, Hist)]) -> Vec<(f64, f64, SplitCand)> {
    let (c, p) = (ctx.c, ctx.p);
    let (lambda, alpha) = (p.lambda as f64, p.alpha as f64);
    if frontier.len() == 1 {
        let (gt, ht) = totals(c.bins, &frontier[0].3);
        return vec![(gt, ht, best_split(ctx, &frontier[0].3, gt, ht, frontier[0].0))];
    }
    let meta: Vec<(f64, f64, f64)> = frontier
        .iter()
        .map(|(_, _, _, h)| {
            let (gt, ht) = totals(c.bins, h);
            let gs = soft_thresh(gt, alpha);
            (gt, ht, gs * gs / (ht + lambda))
        })
        .collect();
    if c.bins.total * frontier.len() >= 4096 {
        let tn = threads().min(frontier.len());
        if tn > 1 {
            let slots: Vec<std::sync::Mutex<SplitCand>> =
                (0..frontier.len()).map(|_| std::sync::Mutex::new(None)).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            ctx.pool.run(tn, &|_wid| {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= frontier.len() {
                        break;
                    }
                    let (gt, ht, parent) = meta[k];
                    let nseed = ctx.tree_seed ^ ((frontier[k].0 as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    *slots[k].lock().unwrap() = best_split_range(ctx, &frontier[k].3, gt, ht, parent, nseed, 0..c.orig_d);
                }
            });
            return meta
                .into_iter()
                .zip(slots)
                .map(|((gt, ht, _), s)| (gt, ht, s.into_inner().unwrap()))
                .collect();
        }
    }
    meta.into_iter()
        .enumerate()
        .map(|(k, (gt, ht, parent))| {
            let nseed = ctx.tree_seed ^ ((frontier[k].0 as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            (gt, ht, best_split_range(ctx, &frontier[k].3, gt, ht, parent, nseed, 0..c.orig_d))
        })
        .collect()
}

/// Лучшее разбиение узла по его гистограмме (при `orig_d >= 32` и `bins >= 2048` параллелится по признакам).
fn best_split(
    ctx: &TreeCtx<'_>,
    hist: &[(f32, f32)],
    gt: f64,
    ht: f64,
    node_id: usize,
) -> Option<(usize, usize, CatMask, bool, f64)> {
    let (c, p) = (ctx.c, ctx.p);
    let (lambda, alpha) = (p.lambda as f64, p.alpha as f64);
    let gt_s = soft_thresh(gt, alpha);
    let parent = gt_s * gt_s / (ht + lambda);
    let nseed = ctx.tree_seed ^ ((node_id as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    if c.orig_d >= 32 && c.bins.total >= 2048 {
        let tn = threads().min(c.orig_d / 8).max(1);
        if tn > 1 {
            let chunk = c.orig_d.div_ceil(tn);
            type SplitSlot = std::sync::Mutex<Option<(usize, usize, CatMask, bool, f64)>>;
            let slots: Vec<SplitSlot> = (0..tn).map(|_| std::sync::Mutex::new(None)).collect();
            ctx.pool.run(tn, &|wid| {
                let f0 = wid * chunk;
                let f1 = (f0 + chunk).min(c.orig_d);
                if f0 < f1 {
                    *slots[wid].lock().unwrap() = best_split_range(ctx, hist, gt, ht, parent, nseed, f0..f1);
                }
            });
            let mut best: Option<(usize, usize, CatMask, bool, f64)> = None;
            for s in slots {
                if let Some(cand) = s.into_inner().unwrap() {
                    if best.is_none_or(|b| cand.4 > b.4 || (cand.4 == b.4 && cand.0 < b.0)) {
                        best = Some(cand);
                    }
                }
            }
            return best;
        }
    }
    best_split_range(ctx, hist, gt, ht, parent, nseed, 0..c.orig_d)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn best_bin_avx2(
    gl: &[f32; 64],
    hl: &[f32; 64],
    m: usize,
    gt: f32,
    ht: f32,
    add_g: f32,
    add_h: f32,
    lambda: f32,
    min_h: f32,
) -> (usize, f32) {
    use std::arch::x86_64::*;
    let add_gv = _mm256_set1_ps(add_g);
    let add_hv = _mm256_set1_ps(add_h);
    let gtv = _mm256_set1_ps(gt);
    let htv = _mm256_set1_ps(ht);
    let lamv = _mm256_set1_ps(lambda);
    let min_hv = _mm256_set1_ps(min_h);
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    let m_vec = _mm256_set1_ps(m as f32);
    let base_idx = _mm256_set_ps(7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0);
    let mut best_score = f32::NEG_INFINITY;
    let mut best_bin = 0usize;
    let mut i = 0usize;
    while i < m {
        let gv = _mm256_add_ps(_mm256_loadu_ps(gl.as_ptr().add(i)), add_gv);
        let hv = _mm256_add_ps(_mm256_loadu_ps(hl.as_ptr().add(i)), add_hv);
        let gr = _mm256_sub_ps(gtv, gv);
        let hr = _mm256_sub_ps(htv, hv);
        let mut valid = _mm256_and_ps(
            _mm256_cmp_ps(hv, min_hv, _CMP_GE_OQ),
            _mm256_cmp_ps(hr, min_hv, _CMP_GE_OQ),
        );
        if i + 8 > m {
            let idx_v = _mm256_add_ps(_mm256_set1_ps(i as f32), base_idx);
            valid = _mm256_and_ps(valid, _mm256_cmp_ps(idx_v, m_vec, _CMP_LT_OQ));
        }
        let left_term = _mm256_div_ps(_mm256_mul_ps(gv, gv), _mm256_add_ps(hv, lamv));
        let right_term = _mm256_div_ps(_mm256_mul_ps(gr, gr), _mm256_add_ps(hr, lamv));
        let score = _mm256_blendv_ps(neg_inf, _mm256_add_ps(left_term, right_term), valid);
        let mask = _mm256_movemask_ps(_mm256_cmp_ps(score, _mm256_set1_ps(best_score), _CMP_GT_OQ));
        if mask != 0 {
            let mut arr = [0.0f32; 8];
            _mm256_storeu_ps(arr.as_mut_ptr(), score);
            for (k, &s) in arr.iter().enumerate() {
                if i + k < m && s > best_score {
                    best_score = s;
                    best_bin = i + k;
                }
            }
        }
        i += 8;
    }
    (best_bin, best_score)
}

fn best_split_range(
    ctx: &TreeCtx<'_>,
    hist: &[(f32, f32)],
    gt: f64,
    ht: f64,
    parent: f64,
    node_seed: u64,
    range: std::ops::Range<usize>,
) -> Option<(usize, usize, CatMask, bool, f64)> {
    let (c, p, features) = (ctx.c, ctx.p, ctx.features);
    let bins = c.bins;
    let (lambda, alpha, gamma) = (p.lambda as f64, p.alpha as f64, p.min_split_gain as f64);
    let min_h = p.min_child_hessian as f64;
    let mut best: Option<(usize, usize, CatMask, bool, f64)> = None;
    let mut cat_order: Vec<(usize, f64, f64, f64)> = Vec::new();
    for f in range {
        let nb = c.orig_n_bins[f];
        // nb - 1 — корзина NaN, поэтому для сплита нужно минимум 2 обычных корзины (nb >= 3)
        if nb < 3 || !features[f] || !node_col_keep(node_seed, f, p.colsample_bynode) {
            continue;
        }
        let mono = ctx.monotone.get(f).copied().unwrap_or(0);
        if let Some((col_idx, Some(item_idx))) = c.efb.map(|e| e.feat_to_col[f]) {
            let EfbCol::Bundle(ref items) = c.efb.unwrap().cols[col_idx] else { continue };
            let it = &items[item_idx];
            let brow = &hist[bins.offset[col_idx]..bins.offset[col_idx] + bins.n_bins[col_idx]];
            let nz_cnt = it.nb_orig - 2;
            let (mut nz_g, mut nz_h) = (0.0f64, 0.0f64);
            for &(bg, bh) in &brow[it.b_off..it.b_off + nz_cnt] {
                nz_g += bg as f64;
                nz_h += bh as f64;
            }
            let (zg, zh) = (gt - nz_g, ht - nz_h);
            let (mut gl, mut hl) = (0f64, 0f64);
            for ob in 0..nb - 2 {
                let (bg, bh) = if ob == it.zero_bin {
                    (zg, zh)
                } else {
                    let mapped = it.b_off + if ob > it.zero_bin { ob - 1 } else { ob };
                    let (g32, h32) = brow[mapped];
                    (g32 as f64, h32 as f64)
            };
                gl += bg;
                hl += bh;
                let (gr, hr) = (gt - gl, ht - hl);
                if hl < min_h || hr < min_h || !mono_ok(mono, gl, hl, gr, hr, alpha, lambda) {
                    continue;
                }
                let (gls, grs) = (soft_thresh(gl, alpha), soft_thresh(gr, alpha));
                let gain = gls * gls / (hl + lambda) + grs * grs / (hr + lambda) - parent - gamma;
                if gain > 1e-9 && best.is_none_or(|(_, _, _, _, b)| gain > b) {
                    best = Some((f, ob, CatMask::ZERO, true, gain));
                }
            }
            continue;
        }
        let col_idx = c.efb.map_or(f, |e| e.feat_to_col[f].0);
        let row = &hist[bins.offset[col_idx]..bins.offset[col_idx] + bins.n_bins[col_idx]];
        let (nan_g, nan_h) = (row[nb - 1].0 as f64, row[nb - 1].1 as f64);
        let dirs: &[bool] = if nan_h > 0.0 { &[true, false] } else { &[true] };

        if c.cat_counts[f] > 0 {
            cat_order.clear();
            for (cb, &(bg32, bh32)) in row.iter().enumerate().take(nb - 1) {
                let (bg, bh) = (bg32 as f64, bh32 as f64);
                if bh > 0.0 {
                    cat_order.push((cb, bg, bh, bg / (bh + lambda)));
                }
            }
            if cat_order.len() < 2 {
                continue;
            }
            cat_order.sort_by(|a, b| a.3.total_cmp(&b.3));
            let (mut gl_base, mut hl_base, mut mask) = (0f64, 0f64, CatMask::ZERO);
            for &(cb, bg, bh, _) in cat_order.iter().take(cat_order.len() - 1) {
                gl_base += bg;
                hl_base += bh;
                mask.set(cb as u32);
                for &def_left in dirs {
                    let (gl, hl) = if def_left { (gl_base + nan_g, hl_base + nan_h) } else { (gl_base, hl_base) };
                    let (gr, hr) = (gt - gl, ht - hl);
                    if hl < min_h || hr < min_h || !mono_ok(mono, gl, hl, gr, hr, alpha, lambda) {
                        continue;
                    }
                    let (gls, grs) = (soft_thresh(gl, alpha), soft_thresh(gr, alpha));
                    let gain = gls * gls / (hl + lambda) + grs * grs / (hr + lambda) - parent - gamma;
                    if gain > 1e-9 && best.is_none_or(|(_, _, _, _, b)| gain > b) {
                        best = Some((f, 0, mask, def_left, gain));
                    }
                }
            }
        } else {
            #[cfg(target_arch = "x86_64")]
            if alpha <= 0.0 && mono == 0 && nb - 2 <= 64 && nb > 2 && is_x86_feature_detected!("avx2") {
                let m = nb - 2;
                let mut gl_arr = [0.0f32; 64];
                let mut hl_arr = [0.0f32; 64];
                let (mut gs, mut hs) = (0.0f32, 0.0f32);
                for (bin, &(bg, bh)) in row.iter().enumerate().take(m) {
                    gs += bg;
                    hs += bh;
                    gl_arr[bin] = gs;
                    hl_arr[bin] = hs;
                }
                for &def_left in dirs {
                    let (ag, ah) = if def_left { (nan_g as f32, nan_h as f32) } else { (0.0, 0.0) };
                    // SAFETY: `is_x86_feature_detected!("avx2")` проверен выше, `m <= 64`.
                    let (bin, score) = unsafe {
                        best_bin_avx2(&gl_arr, &hl_arr, m, gt as f32, ht as f32, ag, ah, lambda as f32, min_h as f32)
            };
                    let gain = score as f64 - parent - gamma;
                    if gain > 1e-9 && best.is_none_or(|(_, _, _, _, b)| gain > b) {
                        best = Some((f, bin, CatMask::ZERO, def_left, gain));
                    }
                }
                continue;
            }
            let (mut gl_base, mut hl_base) = (0.0f64, 0.0f64);
            for (bin, &(bg, bh)) in row.iter().enumerate().take(nb - 2) {
                gl_base += bg as f64;
                hl_base += bh as f64;
                for &def_left in dirs {
                    let (gl, hl) = if def_left { (gl_base + nan_g, hl_base + nan_h) } else { (gl_base, hl_base) };
                    let (gr, hr) = (gt - gl, ht - hl);
                    if hl < min_h || hr < min_h || !mono_ok(mono, gl, hl, gr, hr, alpha, lambda) {
                        continue;
                    }
                    let (gls, grs) = (soft_thresh(gl, alpha), soft_thresh(gr, alpha));
                    let gain = gls * gls / (hl + lambda) + grs * grs / (hr + lambda) - parent - gamma;
                    if gain > 1e-9 && best.is_none_or(|(_, _, _, _, b)| gain > b) {
                        best = Some((f, bin, CatMask::ZERO, def_left, gain));
                    }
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

    #[cfg(not(feature = "rayon"))]
    #[test]
    fn thread_pool_panic_propagates_and_recovers() {
        let pool = ThreadPool::new(4);
        // Паника в воркере пробрасывается вызывающему и не вешает пул.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(4, &|wid| {
                if wid == 2 {
                    panic!("worker boom");
                }
            });
        }));
        assert!(res.is_err());

        // Паника в главном потоке дожидается воркеров и не оставляет висячих ссылок.
        let done = std::sync::atomic::AtomicUsize::new(0);
        let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(4, &|wid| {
                if wid == 0 {
                    panic!("main boom");
                }
                done.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            });
        }));
        assert!(res2.is_err());
        assert_eq!(done.load(std::sync::atomic::Ordering::SeqCst), 3);

        // Пул остаётся полностью работоспособным после паники.
        let sum = std::sync::atomic::AtomicUsize::new(0);
        pool.run(4, &|wid| {
            sum.fetch_add(wid + 1, std::sync::atomic::Ordering::SeqCst);
        });
        assert_eq!(sum.load(std::sync::atomic::Ordering::SeqCst), 10);
    }

    #[test]
    fn predict_8_scalar_matches_single_predict() {
        // Дерево с числовым, категориальным сплитом и NaN default_left=true/false
        let nodes = vec![
            Node::split(0, 0.5, None, 1, 2, true),
            Node::split(1, 0.0, Some(0), 3, 4, false),
            Node::leaf(10.0),
            Node::leaf(-1.5),
            Node::leaf(2.5),
        ];
        let cat_masks = vec![CatMask([0b1010, 0])];
        let tree = Tree::Standard { nodes: nodes.clone(), cat_masks: cat_masks.clone() };
        let rows: [[f32; 2]; 8] = [
            [0.1, 1.0],
            [0.1, 2.0],
            [f32::NAN, 3.0],
            [0.9, 0.0],
            [0.2, f32::NAN],
            [0.5, 0.0],
            [0.6, 1.0],
            [0.0, 3.0],
        ];
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let got = predict_8_scalar(&nodes, &cat_masks, &flat, 2);
        for (k, r) in rows.iter().enumerate() {
            assert_eq!(got[k], tree.predict(r));
        }

        // Числовой путь (cat_masks пуст)
        let num_nodes = vec![
            Node::split(0, 0.5, None, 1, 2, true),
            Node::leaf(-1.0),
            Node::leaf(1.0),
        ];
        let num_tree = Tree::Standard { nodes: num_nodes.clone(), cat_masks: Vec::new() };
        let num_got = predict_8_scalar(&num_nodes, &[], &flat, 2);
        for (k, r) in rows.iter().enumerate() {
            assert_eq!(num_got[k], num_tree.predict(r));
        }
    }

    #[test]
    fn tree_shap_unwind_middle_of_path() {
        // Глубина 4: f0 -> f1 -> f0 -> f2 -> лист (повтор f0 в середине пути проверяет unwind)
        let nodes = vec![
            Node::split(0, 0.5, None, 1, 2, true), // 0: f0
            Node::split(1, 0.5, None, 3, 4, true), // 1: f1
            Node::leaf(1.0),                       // 2
            Node::split(0, 0.25, None, 5, 6, true), // 3: f0 повторно
            Node::leaf(2.0),                       // 4
            Node::split(2, 0.5, None, 7, 8, true), // 5: f2
            Node::leaf(3.0),                       // 6
            Node::leaf(4.0),                       // 7
            Node::leaf(5.0),                       // 8
        ];
        let tree = Tree::Standard { nodes, cat_masks: Vec::new() };
        for row in [[0.1, 0.1, 0.1], [0.4, 0.1, 0.9], [0.8, 0.9, 0.2]] {
            let mut phi = [0.0f64; 3];
            let exp = tree.shap_values(&row, &mut phi);
            let sum = exp + phi.iter().sum::<f64>();
            assert!((sum - tree.predict(&row) as f64).abs() < 1e-6);
        }
    }

    #[test]
    fn bins_hybrid_handles_continuous_and_spike_distributions() {
        // Непрерывное распределение: точные квантили дают ровно bins - 1 границ
        let mut cont: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        let ce = bin_edges(&mut cont, 16);
        assert_eq!(ce.len(), 15);
        assert_eq!(ce[0], 62.0);

        // Распределение со всплеском нулей (70% 0.0 + 30% непрерывного хвоста)
        let mut spike = vec![0.0f32; 700];
        spike.extend((1..=300).map(|i| i as f32));
        let se = bin_edges(&mut spike, 16);
        assert_eq!(se.len(), 15);
        assert!(se[0] > 0.0 && se[0] < 2.0);
    }
}
