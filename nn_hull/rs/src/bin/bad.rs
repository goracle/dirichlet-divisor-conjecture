// Tail of |S|/sqrt(g), S = sum_{j<g} e(N/(v0+j)), over random (N, v0); compare with Rayleigh exp(-t^2);
// and a cheap detector: coherent if the Poisson stationary point lies in the block, |frac_q| < p2*g with q=dist(frac(N/vc^2),Z), p2=N/vc^3.
use rayon::prelude::*;
fn main() {
    let tps = [2.0f64, 3.0, 4.0, 6.0, 8.0];
    for &g in &[1024usize, 4096, 16384] { for &fv in &[0.32f64, 0.36, 0.40, 0.45] {
        let trials = 40000usize;
        let res: Vec<(f64, bool)> = (0..trials).into_par_iter().map(|t| {
            let mut s = (t as u64 + 11).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 };
            let n = (10f64.powf(16.0 + 2.0 * rnd())) as u128;
            let v0 = (((n as f64).powf(fv) * (0.8 + 0.4 * rnd())) as u128 + 1) & !1u128;
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for j in 0..g as u128 { let v = v0 + j; let x = ((n % v) as f64) / (v as f64); let a = 2.0 * std::f64::consts::PI * x; re += a.cos(); im += a.sin(); }
            let vc = v0 + (g / 2) as u128;
            let p1 = ((n % (vc * vc)) as f64) / ((vc * vc) as f64); let q = p1.min(1.0 - p1);
            let p2 = n as f64 / (vc as f64).powi(3);
            let det = q < (p2 * g as f64).max(3e-3);
            ((re * re + im * im).sqrt() / (g as f64).sqrt(), det)
        }).collect();
        let mut line = format!("g={g} v0~N^{fv:.2}:");
        for &t in &tps { let c = res.iter().filter(|r| r.0 > t).count() as f64 / trials as f64; line += &format!(" P(>{t})={c:.1e}(Ray {:.1e})", (-t * t).exp()); }
        let big = |r: &(f64, bool)| r.0 > 3.0; let nb = res.iter().filter(|r| big(r)).count() as f64; let nd = res.iter().filter(|r| r.1).count() as f64;
        let tp = res.iter().filter(|r| big(r) && r.1).count() as f64;
        line += &format!(" | detector flags {:.3} of blocks, recall of >3: {:.2}, precision {:.2}", nd / trials as f64, if nb > 0.0 { tp / nb } else { f64::NAN }, if nd > 0.0 { tp / nd } else { f64::NAN });
        let mx = res.iter().map(|r| r.0).fold(0.0, f64::max); line += &format!(" max={mx:.1}");
        println!("{line}");
    }}
}
