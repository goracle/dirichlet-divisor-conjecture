// Total cost of exact block evaluation over columns [A, sqrt N] with measured-style per-block cost:
// cost(block) = 100 + 360*max(1,2 qwin) term-units (cubic2.py: 360-node window per near Poisson term; #near terms ~ 2 qwin),
// plus direct evaluation of columns [1,A) at 0.4 term-units/column. Validity: degree d truncation error N g^(d+1)/v^(d+2) <= 0.1.
use rayon::prelude::*;
fn total(n: f64, a: f64, d: i32) -> f64 {
    let (mut v, mut c) = (a, 0.4 * a);
    while v < n.sqrt() {
        let gv = (0.1 * v.powi(d + 2) / n).powf(1.0 / (d as f64 + 1.0));
        let g = gv.min(v / 2.0).max(1.0);
        let p2 = n / (v * v * v);
        let qw = 3e-3f64.max(8.0 * (2.0 * p2).sqrt()).max(1.5 * p2 * g);
        c += 100.0 + 360.0 * (2.0 * qw).max(1.0); // block: far terms + window quadrature per near Poisson term (number of near terms ~ 2 qwin)
        v += g;
    }
    c
}
fn main() {
    let ns: Vec<f64> = [16i32, 24, 32].into_iter().map(|k| 10f64.powi(k)).collect();
    for d in [2, 3, 4] {
        let mut prev: Option<(f64, f64)> = None;
        println!("degree d={d}");
        for &n in &ns {
            let res: Vec<(f64, f64)> = (0..60).into_par_iter().map(|i| { let f = 0.15 + 0.0055 * i as f64; (total(n, n.powf(f), d), f) }).collect();
            let b = res.iter().cloned().fold((f64::INFINITY, 0.0), |x, y| if y.0 < x.0 { y } else { x });
            let loc = prev.map(|(pc, pn)| (b.0.ln() - pc.ln()) / (n.ln() - pn.ln()));
            println!("  N=1e{:.0}: best A=N^{:.3} cost={:.3e} log_N={:.3} local exp={:?}", n.log10(), b.1, b.0, b.0.ln() / n.ln(), loc.map(|x| (x * 1000.0).round() / 1000.0));
            prev = Some((b.0, n));
        }
    }
}
