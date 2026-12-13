use tl_boost::{train, Dataset, Objective, Params};

fn main() {
    let data = Dataset {
        x: vec![
            0.1, 0.2,
            0.9, 0.1,
            0.2, 0.8,
            0.8, 0.9,
            0.1, f32::NAN,
            0.9, f32::NAN,
        ],
        d: 2,
        y: vec![0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        groups: Vec::new(),
    };

    let params = Params {
        trees: 40,
        depth: 3,
        min_child_hessian: 0.1,
        ..Default::default()
    };

    let model = train(&data, Objective::Logistic, &params, &["x0", "x1"]);
    println!("p([0.85, 0.15]) = {:.3}", model.probability(&[0.85, 0.15]));
    println!("p([0.90, NaN])  = {:.3}", model.probability(&[0.90, f32::NAN]));
}
