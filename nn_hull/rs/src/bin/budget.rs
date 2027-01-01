// Fixed-N error budget. Strip count over columns [A, sqrt N] in blocks of length g.
// Model the estimator as: exact count of the smoothed strip (layer width delta) + per-block estimation noise of rms e (independent).
// Total error vs the true sharp count = sqrt( (sum of smoothing-layer errors)^2 + (sum of estimation noise)^2 ), measured by Monte Carlo on real N.
// Smoothing-layer error measured directly (sharp - smooth block sums), per block, summed over the blocks.
use rayon::prelude::*;
fn ov(a: f64, b: f64, c: f64, d: f64) -> f64 { (b.min(d) - a.max(c)).max(0.0) }
fn f(x: f64, w: f64, d: f64) -> f64 {
    let (a, b) = (x - d / 2.0, x + d / 2.0);
    (ov(a, b, -1.0, w - 1.0) + ov(a, b, 0.0, w) + ov(a, b, 1.0, w + 1.0)) / d
}
fn main() {
    let w = 0.25; let trials = 200;
    for &g in &[256usize, 1024, 4096] { for &d in &[0.01f64, 0.05, 0.2] {
        // window of columns near v0 ~ N^0.40 (blocks count B = 512 fixed) ; total smoothing error over the window
        let bcount = 512usize;
        let res: Vec<f64> = (0..trials).into_par_iter().map(|t| {
            let mut s = (t as u64 + 3).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 };
            let n = (10f64.powf(16.0 + 2.0 * rnd())) as u128;
            let v0 = ((n as f64).powf(0.40) * (0.9 + 0.1 * rnd())) as u128 + 1;
            let mut sd = 0.0;
            for b in 0..bcount { let mut dd = 0.0; for j in 0..g as u128 {
                let v = v0 + (b * g) as u128 + j; let x = ((n % v) as f64) / (v as f64);
                dd += (if x < w { 1.0 } else { 0.0 }) - f(x, w, d); }
                sd += dd; }
            sd
        }).collect();
        let rms = (res.iter().map(|x| x * x).sum::<f64>() / trials as f64).sqrt();
        let cols = (bcount * g) as f64;
        println!("g={g} delta={d}: smoothing-layer total rms over {bcount} blocks = {rms:.1} ({:.3} sqrt(cols)); per-block noise allowed for equal budget: e={:.2}", rms / cols.sqrt(), rms / (bcount as f64).sqrt());
    }}
}
