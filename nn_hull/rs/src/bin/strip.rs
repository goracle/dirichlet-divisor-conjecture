// Strip count: C = sum_j f(x_j), x_j = frac(N/(v0+j)), f = indicator[0,w) smoothed by a box of width delta (delta=0 sharp).
// Measure fraction of variance of (C - w g)/sqrt(g) explained by harmonics h<=H (exact Fourier coefficients), H in {1,2,4,8,16,64}.
use rayon::prelude::*;
fn ov(a: f64, b: f64, c: f64, d: f64) -> f64 { (b.min(d) - a.max(c)).max(0.0) }
fn f(x: f64, w: f64, d: f64) -> f64 {
    if d == 0.0 { return if x < w { 1.0 } else { 0.0 }; }
    let (a, b) = (x - d / 2.0, x + d / 2.0);
    (ov(a, b, -1.0, w - 1.0) + ov(a, b, 0.0, w) + ov(a, b, 1.0, w + 1.0)) / d
}
fn main() {
    let g = 4096usize; let trials = 8000; let hs = [1usize, 2, 4, 8, 16, 64];
    for &fv in &[0.40f64] { for &w in &[0.25f64] { for &d in &[0.0f64, 0.01, 0.03, 0.1, 0.25] {
        let res: Vec<(f64, Vec<f64>)> = (0..trials).into_par_iter().map(|t| {
            let mut s = (t as u64 + 1).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 };
            let n = (10f64.powf(17.0 + 2.0 * rnd())) as u128;
            let v0 = ((n as f64).powf(fv) * (0.7 + 0.3 * rnd())) as u128 + 1;
            let hmax = 64usize;
            let mut sh = vec![(0.0f64, 0.0f64); hmax + 1]; let mut c = 0.0; let mut csharp = 0.0;
            for j in 0..g as u128 {
                let v = v0 + j; let x = ((n % v) as f64) / (v as f64);
                c += f(x, w, d); csharp += f(x, w, 0.0);
                for h in 1..=hmax { let t = 2.0 * std::f64::consts::PI * (h as f64) * x; sh[h].0 += t.cos(); sh[h].1 += t.sin(); }
            }
            let gg = g as f64; let tru = (c - w * gg) / gg.sqrt(); let dsm = (csharp - c) / gg.sqrt();
            let mut pred = vec![0.0; hs.len()]; let mut acc = 0.0; let mut hi = 0;
            for h in 1..=hmax {
                // a_h = (1-e(-hw))/(2 pi i h) * sinc(h d); term 2 Re(a_h * S_h)
                let hf = h as f64; let th = 2.0 * std::f64::consts::PI * hf * w;
                let (ar, ai) = ((1.0 - th.cos()) / 1.0, th.sin()); // (1 - cos) + i sin ; divide by (2 pi i h): (u+iv)/(i) = v - i u
                let (re, im) = (ai / (2.0 * std::f64::consts::PI * hf), -ar / (2.0 * std::f64::consts::PI * hf));
                let sinc = if d == 0.0 { 1.0 } else { (std::f64::consts::PI * hf * d).sin() / (std::f64::consts::PI * hf * d) };
                acc += 2.0 * sinc * (re * sh[h].0 - im * sh[h].1);
                if hi < hs.len() && h == hs[hi] { pred[hi] = acc / gg.sqrt(); hi += 1; }
            }
            (tru, { let mut p = pred; p.push(dsm); p })
        }).collect();
        let var = res.iter().map(|r| r.0 * r.0).sum::<f64>() / trials as f64;
        let mut line = format!("v0~N^{fv:.2} w={w} delta={d}: var(C)={var:.3}");
        line += &format!(" | rms(sharp-smooth)={:.4}", (res.iter().map(|r| r.1[hs.len()].powi(2)).sum::<f64>() / trials as f64).sqrt()); for (k, h) in hs.iter().enumerate() { let mse = res.iter().map(|r| (r.0 - r.1[k]).powi(2)).sum::<f64>() / trials as f64; line += &format!(" | H={h}: R2={:.3}", 1.0 - mse / var); }
        println!("{line}");
    }}}
}
