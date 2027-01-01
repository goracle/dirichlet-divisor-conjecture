// Dyadic small-v sums S(V)=sum_{v=V}^{2V-1} e(N/v), N~1e17-1e19, V=N^a, a<=1/3.
// Report rms|S|/sqrt(V), max over trials, Rayleigh max, and the van der Corput A-process bound (N^(1/2)V^(-1/2)+V^(3/2)N^(-1/2)) /sqrt(V).
use rayon::prelude::*;
fn main() {
    for &a in &[0.18f64, 0.22, 0.26, 0.30, 0.33] {
        let trials = 3000usize;
        let res: Vec<(f64, f64)> = (0..trials).into_par_iter().map(|t| {
            let mut s = (t as u64 + 9).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 };
            let n = (10f64.powf(17.0 + 2.0 * rnd())) as u128; let vv = ((n as f64).powf(a)) as u128;
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for v in vv..2 * vv { let x = 2.0 * std::f64::consts::PI * (((n % v) as f64) / (v as f64)); re += x.cos(); im += x.sin(); }
            let nf = n as f64; let vf = vv as f64;
            ((re * re + im * im).sqrt() / vf.sqrt(), (nf.sqrt() / vf.sqrt() + vf.powf(1.5) / nf.sqrt()) / vf.sqrt())
        }).collect();
        let rms = (res.iter().map(|r| r.0 * r.0).sum::<f64>() / trials as f64).sqrt(); let mx = res.iter().map(|r| r.0).fold(0.0, f64::max);
        let bnd = res.iter().map(|r| r.1).sum::<f64>() / trials as f64;
        println!("V=N^{a:.2}: rms|S|/sqrt(V)={rms:.2} max={mx:.2} (Rayleigh max {:.2}) ; vdC A-bound/sqrt(V) ~ {bnd:.1}", (trials as f64).ln().sqrt());
    }
}
