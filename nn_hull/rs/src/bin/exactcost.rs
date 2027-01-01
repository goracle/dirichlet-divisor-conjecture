// Parallel cost-model sweep for a two-level evaluator of sum_{v<=sqrt N} e(hN/v)-type sums.
// [1,A): direct (cost A). [A,B): B-process dual sum over m in [N/B^2, N/A^2], phase 2 sqrt(N m), blocked.
// [B,sqrt N]: quadratic-phase Poisson blocks. Unit: one Poisson/Fresnel term (~25 flops). Abort when cost > cap.
use rayon::prelude::*;
const EPS: f64 = 1e-3;
fn upper(n: f64, b: f64, cap: f64) -> f64 {
    let (mut v, mut c) = (b, 0.0); let e3 = EPS.cbrt();
    while v < n.sqrt() {
        let g = (e3 * v.powf(4.0 / 3.0) * n.powf(-1.0 / 3.0)).min(v / 2.0).max(1.0);
        c += 40.0 + 4.0 * (n / (v * v * v)) * g; v += g; if c > cap { return f64::INFINITY; }
    }
    c
}
fn dual(n: f64, a: f64, b: f64, cap: f64) -> f64 {
    let (mlo, mhi) = (n / (b * b), n / (a * a)); let (mut m, mut c) = (mlo, 0.0); let e3 = EPS.cbrt();
    while m < mhi {
        let g = (e3 * m.powf(5.0 / 6.0) * n.powf(-1.0 / 6.0)).min(m / 2.0).max(1.0);
        c += 40.0 + 4.0 * n.sqrt() * m.powf(-1.5) * g; m += g; if c > cap { return f64::INFINITY; }
    }
    c
}
fn main() {
    let ns: Vec<f64> = (14..=30).step_by(4).map(|k| 10f64.powi(k)).collect();
    let mut prev: Option<(f64, f64)> = None;
    for &n in &ns {
        let cap = n.powf(0.4);
        // one-level: min_A A + upper(A)
        let one = (0..40).map(|i| 0.20 + 0.0075 * i as f64).map(|f| { let a = n.powf(f); a + upper(n, a, cap) }).fold(f64::INFINITY, f64::min);
        let grid: Vec<(f64, f64)> = (0..26).flat_map(|i| (0..26).map(move |j| (0.10 + 0.012 * i as f64, 0.20 + 0.0115 * j as f64))).filter(|(fa, fb)| fa < fb && *fb < 0.499).collect();
        let res: Vec<(f64, f64, f64)> = grid.par_iter().map(|&(fa, fb)| { let (a, b) = (n.powf(fa), n.powf(fb)); (a + dual(n, a, b, cap) + upper(n, b, cap), fa, fb) }).collect();
        let b = res.iter().cloned().fold((f64::INFINITY, 0.0, 0.0), |x, y| if y.0 < x.0 { y } else { x });
        let loc = prev.map(|(pc, pn)| (b.0.ln() - pc.ln()) / (n.ln() - pn.ln()));
        println!("N=1e{:.0}: one-level cost {:.3e} (log_N {:.3}); two-level best {:.3e} at A=N^{:.3},B=N^{:.3} (log_N {:.3}, local exp {:?})",
            n.log10(), one, one.ln() / n.ln(), b.0, b.1, b.2, b.0.ln() / n.ln(), loc.map(|x| (x * 1000.0).round() / 1000.0));
        prev = Some((b.0, n));
    }
}
