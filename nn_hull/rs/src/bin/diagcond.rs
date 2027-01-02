// Can q3, q4 be predicted from lower keys? Same blocks/keys as diagkeys. Usage: diagcond N K e
// Reports conditional entropies (plug-in and Miller-Madow) and held-out accuracy of the optimal cell-lookup predictor (mode of the training cell) vs the marginal-mode baseline.
use rayon::prelude::*;
use std::collections::HashMap;
fn h_of(c: &HashMap<u64, u64>, n: f64) -> f64 { c.values().map(|&v| { let p = v as f64 / n; -p * p.log2() }).sum() }
fn cond(q: &[[u32; 4]], k: u64, ctx: &[usize], tgt: usize) -> (f64, f64) {
    let key = |r: &[u32; 4]| ctx.iter().fold(0u64, |a, &j| a * k.pow(j as u32 + 1) + r[j] as u64);
    let mut joint: HashMap<u64, u64> = HashMap::new(); let mut cx: HashMap<u64, u64> = HashMap::new();
    for r in q { let c = key(r); *joint.entry(c * k.pow(4) + r[tgt] as u64).or_insert(0) += 1; *cx.entry(c).or_insert(0) += 1; }
    let n = q.len() as f64; let hj = h_of(&joint, n); let hc = h_of(&cx, n);
    let mm = (joint.len() as f64 - cx.len() as f64) / (2.0 * n * std::f64::consts::LN_2); // Miller-Madow correction to H(joint)-H(ctx)
    (hj - hc, hj - hc + mm)
}
fn accuracy(q: &[[u32; 4]], k: u64, ctx: &[usize], tgt: usize) -> (f64, f64) {
    // even indices train, odd test
    let key = |r: &[u32; 4]| ctx.iter().fold(0u64, |a, &j| a * k.pow(j as u32 + 1) + r[j] as u64);
    let mut cell: HashMap<u64, HashMap<u32, u64>> = HashMap::new(); let mut marg: HashMap<u32, u64> = HashMap::new();
    for (i, r) in q.iter().enumerate() { if i % 2 == 0 { *cell.entry(key(r)).or_default().entry(r[tgt]).or_insert(0) += 1; *marg.entry(r[tgt]).or_insert(0) += 1; } }
    let mode = |m: &HashMap<u32, u64>| *m.iter().max_by_key(|(_, &c)| c).unwrap().0;
    let gm = mode(&marg); let (mut hit, mut base, mut n) = (0u64, 0u64, 0u64);
    for (i, r) in q.iter().enumerate() { if i % 2 == 1 { n += 1; if r[tgt] == gm { base += 1; } if let Some(m) = cell.get(&key(r)) { if mode(m) == r[tgt] { hit += 1; } } } }
    (hit as f64 / n as f64, base as f64 / n as f64)
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: f64 = a[1].parse().unwrap(); let k: u64 = a[2].parse().unwrap(); let e: u32 = a[3].parse().unwrap(); let x: u64 = 1 << e;
    let cj = [0.5f64, -1.0 / 8.0, 1.0 / 16.0, -5.0 / 128.0];
    let amax = ((2 * x) as f64).sqrt() as u64 + 2;
    let mut q: Vec<[u32; 4]> = (1..=amax).into_par_iter().flat_map_iter(|aa| {
        let lo = aa.max((x + aa - 1) / aa); let hi = (2 * x - 1) / aa; let mut out = vec![]; let mut b = lo;
        while b + k - 1 <= hi {
            let big_a = 2.0 * (n * aa as f64 * b as f64).sqrt(); let rho = k as f64 / b as f64; let mut r = [0u32; 4];
            for j in 1..=4usize { let v = (big_a * cj[j - 1] * rho.powi(j as i32)).round(); let m = (k as i128).pow(j as u32); r[j - 1] = ((v as i128).rem_euclid(m)) as u32; }
            out.push(r); b += k;
        }
        out.into_iter()
    }).collect();
    // shuffle so the even/odd split is not by a
    let mut s = 88172645463325252u64; for i in (1..q.len()).rev() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; q.swap(i, (s % (i as u64 + 1)) as usize); }
    println!("N={n:.1e} K={k} X=2^{e}: blocks={}", q.len());
    for (ctx, tgt, name) in [(vec![], 2usize, "q3 | -"), (vec![0, 1], 2, "q3 | q1,q2"), (vec![], 3, "q4 | -"), (vec![0, 1], 3, "q4 | q1,q2"), (vec![2], 3, "q4 | q3"), (vec![1, 2], 3, "q4 | q2,q3"), (vec![0, 1, 2], 3, "q4 | q1,q2,q3"), (vec![0, 1], 1, "q2 | q1")] {
        let tg = if name == "q2 | q1" { 1 } else { tgt }; let ctxv = if name == "q2 | q1" { vec![0] } else { ctx.clone() };
        let (h, hmm) = cond(&q, k, &ctxv, tg); let (acc, base) = accuracy(&q, k, &ctxv, tg);
        println!("H({name}) = {h:.3} bits (Miller-Madow {hmm:.3}); held-out mode-predictor accuracy {acc:.4} vs marginal-mode baseline {base:.4}");
    }
}
