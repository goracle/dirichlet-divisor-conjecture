// Adversarial search: hill-climb over (N, v0) to maximize |S|/sqrt(g), S = sum_{j<g} e(N/(v0+j)).
// Compare with the max of the same number of random samples (Rayleigh prediction sqrt(ln M)).
use rayon::prelude::*;
fn sabs(n: u128, v0: u128, g: usize) -> f64 {
    let (mut re, mut im) = (0.0f64, 0.0f64);
    for j in 0..g as u128 { let v = v0 + j; let a = 2.0 * std::f64::consts::PI * (((n % v) as f64) / (v as f64)); re += a.cos(); im += a.sin(); }
    (re * re + im * im).sqrt() / (g as f64).sqrt()
}
fn main() {
    let g = 1024usize; let (restarts, steps) = (1200usize, 1500usize);
    for &fv in &[0.30f64, 0.36, 0.40, 0.45] {
        let res: Vec<(f64, f64)> = (0..restarts).into_par_iter().map(|t| {
            let mut s = (t as u64 + 5).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 };
            let mut n = (10f64.powf(17.0 + rnd())) as u128; let mut v0 = ((n as f64).powf(fv) * (0.9 + 0.2 * rnd())) as u128 + 1;
            let first = sabs(n, v0, g); let mut best = first;
            for _ in 0..steps {
                let k = (rnd() * 44.0) as u32; let dn = ((rnd() * (1u64 << k.min(60)) as f64) as u128) + 1;
                let (mut n2, mut v2) = (n, v0);
                if rnd() < 0.5 { n2 = n + dn } else { n2 = n.saturating_sub(dn).max(1u128 << 40) }
                if rnd() < 0.3 { let dv = (rnd() * 40.0) as u128; v2 = if rnd() < 0.5 { v0 + dv } else { v0.saturating_sub(dv).max(2) }; }
                let sc = sabs(n2, v2, g); if sc > best { best = sc; n = n2; v0 = v2; }
            }
            (first, best)
        }).collect();
        let maxrand = res.iter().map(|r| r.0).fold(0.0, f64::max); let mut bests: Vec<f64> = res.iter().map(|r| r.1).collect(); bests.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let med = bests[bests.len() / 2];
        println!("v0~N^{fv:.2}: max of {restarts} random starts = {maxrand:.2}; after {steps}-step climbing: max {:.2}, median {:.2}; Rayleigh max for {} samples = {:.2}", bests[0], med, restarts * steps, ((restarts * steps) as f64).ln().sqrt());
    }
}
