// Compare true |S|^2 (S = sum_{j<g} e(N/(v0+j))) with van der Corput A-process bound
// |S|^2 <= (g+H)/H * ( g + 2 sum_{h=1}^{H-1} (1-h/H) |sum_j e(phi(j+h)-phi(j))| ), phi(j)=frac(N/(v0+j)) exact via u128.
use rayon::prelude::*;
fn frac(n: u128, v: u128) -> f64 { ((n % v) as f64) / (v as f64) }
fn e(x: f64) -> (f64, f64) { let t = 2.0 * std::f64::consts::PI * x; (t.cos(), t.sin()) }
fn main() {
    let g = 4096usize; let hs = [4usize, 16, 64, 256]; let trials = 2000;
    for &fv in &[0.5f64, 0.45, 0.40, 0.36] {
        let res: Vec<(f64, [f64; 4])> = (0..trials).into_par_iter().map(|t| {
            let mut s = (t as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 };
            let n = (10f64.powf(17.0 + 2.0 * rnd())) as u128;
            let v0 = ((n as f64).powf(fv) * (0.7 + 0.3 * rnd())) as u128 + 1;
            let ph: Vec<f64> = (0..g as u128).map(|j| frac(n, v0 + j)).collect();
            let (mut re, mut im) = (0.0, 0.0);
            for &p in &ph { let (c, s2) = e(p); re += c; im += s2; }
            let s2 = re * re + im * im;
            let mut b = [0.0; 4];
            for (k, &h) in hs.iter().enumerate() {
                let mut tot = g as f64;
                for d in 1..h {
                    let (mut r, mut i) = (0.0, 0.0);
                    for j in 0..g - d { let (c, s3) = e(ph[j + d] - ph[j]); r += c; i += s3; }
                    tot += 2.0 * (1.0 - d as f64 / h as f64) * (r * r + i * i).sqrt();
                }
                b[k] = (g + h) as f64 / h as f64 * tot;
            }
            (s2, b)
        }).collect();
        let mut line = format!("v0~N^{:.2}: median |S|^2/g={:.2}", fv, { let mut x: Vec<f64> = res.iter().map(|r| r.0 / g as f64).collect(); x.sort_by(|a, b| a.partial_cmp(b).unwrap()); x[x.len() / 2] });
        for (k, &h) in hs.iter().enumerate() { let mut x: Vec<f64> = res.iter().map(|r| r.1[k] / g as f64).collect(); x.sort_by(|a, b| a.partial_cmp(b).unwrap()); line += &format!(" | H={h}: bound/g median {:.1}", x[x.len() / 2]); }
        println!("{line}");
    }
}
