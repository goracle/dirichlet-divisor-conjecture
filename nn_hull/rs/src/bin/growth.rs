// Growth of accumulated block error over B consecutive blocks of length g.
// e_b = (sharp strip count - w g): raw fluctuation; d_b = (sharp - smooth): smoothing-layer error.
// If block errors add with random signs, rms of the running sum ~ B^(1/2); ~B^1 means coherent.
use rayon::prelude::*;
fn ov(a: f64, b: f64, c: f64, d: f64) -> f64 { (b.min(d) - a.max(c)).max(0.0) }
fn f(x: f64, w: f64, d: f64) -> f64 {
    let (a, b) = (x - d / 2.0, x + d / 2.0);
    (ov(a, b, -1.0, w - 1.0) + ov(a, b, 0.0, w) + ov(a, b, 1.0, w + 1.0)) / d
}
fn main() {
    let g = 1024usize; let bmax = 4096usize; let trials = 400; let w = 0.25; let d = 0.05;
    let bs = [1usize, 4, 16, 64, 256, 1024, 4096];
    for &fv in &[0.36f64, 0.40, 0.45] {
        let res: Vec<(Vec<f64>, Vec<f64>)> = (0..trials).into_par_iter().map(|t| {
            let mut s = (t as u64 + 7).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 };
            let n = (10f64.powf(14.0 + 3.0 * rnd())) as u128;
            let v0 = ((n as f64).powf(fv) * (0.7 + 0.3 * rnd())) as u128 + 1;
            let (mut se, mut sd) = (0.0, 0.0); let (mut oe, mut od) = (vec![], vec![]);
            for b in 0..bmax {
                let (mut c, mut cs) = (0.0, 0.0);
                for j in 0..g as u128 {
                    let v = v0 + (b * g) as u128 + j; let x = ((n % v) as f64) / (v as f64);
                    cs += if x < w { 1.0 } else { 0.0 }; c += f(x, w, d);
                }
                se += cs - w * g as f64; sd += cs - c;
                if bs.contains(&(b + 1)) { oe.push(se); od.push(sd); }
            }
            (oe, od)
        }).collect();
        for (name, k) in [("raw err", 0), ("smooth layer", 1)] {
            let mut line = format!("v0~N^{fv:.2} {name}:");
            let mut prev: Option<(f64, f64)> = None;
            for (i, &b) in bs.iter().enumerate() {
                let r = (res.iter().map(|x| { let v = if k == 0 { x.0[i] } else { x.1[i] }; v * v }).sum::<f64>() / trials as f64).sqrt();
                let sl = prev.map(|(pr, pb)| (r.ln() - pr.ln()) / ((b as f64).ln() - pb.ln()));
                line += &format!(" B={b}:{r:.2}{}", sl.map(|s| format!("(slope {s:.2})")).unwrap_or_default());
                prev = Some((r, b as f64));
            }
            println!("{line}");
        }
    }
}
