// Parallel census of Li-table keys for all greedy length-K blocks of shell X<=aB<2X. Usage: diagkeys N K e
// q_j = round(2 sqrt(N a B) C(1/2,j) (K/B)^j) mod K^j, computed in f64 (abs error <~1e-4 in q_j: ~1e-4 of keys near a rounding boundary may flip).
use rayon::prelude::*;
use std::collections::HashMap;
fn ent(v: &HashMap<u64, u64>, n: f64) -> f64 { v.values().map(|&c| { let p = c as f64 / n; -p * p.log2() }).sum() }
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: f64 = a[1].parse().unwrap(); let k: u64 = a[2].parse().unwrap(); let e: u32 = a[3].parse().unwrap(); let x: u64 = 1 << e;
    let cj = [0.5f64, -1.0 / 8.0, 1.0 / 16.0, -5.0 / 128.0];
    let amax = ((2 * x) as f64).sqrt() as u64 + 2;
    let q: Vec<[u32; 4]> = (1..=amax).into_par_iter().flat_map_iter(|aa| {
        let lo = aa.max((x + aa - 1) / aa); let hi = (2 * x - 1) / aa; let mut out = vec![]; let mut b = lo;
        while b + k - 1 <= hi {
            let big_a = 2.0 * (n * aa as f64 * b as f64).sqrt(); let rho = k as f64 / b as f64; let mut r = [0u32; 4];
            for j in 1..=4usize { let v = (big_a * cj[j - 1] * rho.powi(j as i32)).round(); let m = (k as i128).pow(j as u32); r[j - 1] = ((v as i128).rem_euclid(m)) as u32; }
            out.push(r); b += k;
        }
        out.into_iter()
    }).collect();
    let nb = q.len() as f64; let k4 = k.pow(4);
    println!("N={n:.1e} K={k} shell X=2^{e}: blocks={}", q.len());
    let pack = |r: &[u32; 4]| ((r[0] as u64 * k * k + r[1] as u64) * k.pow(3) + r[2] as u64) * k4 + r[3] as u64;
    let mut keys: Vec<u64> = q.par_iter().map(pack).collect(); keys.par_sort_unstable(); keys.dedup();
    println!("distinct keys {} ({:.4} of blocks); key space K^10={:.3e}; used fraction {:.3e}", keys.len(), keys.len() as f64 / nb, (k as f64).powi(10), keys.len() as f64 / (k as f64).powi(10));
    let marg: Vec<HashMap<u64, u64>> = (0..4).map(|j| { let mut h = HashMap::new(); for r in &q { *h.entry(r[j] as u64).or_insert(0) += 1; } h }).collect();
    for j in 0..4 { println!("marginal q{}: used {} of {}; entropy {:.2} of max {:.2} bits", j + 1, marg[j].len(), k.pow(j as u32 + 1), ent(&marg[j], nb), ((k.pow(j as u32 + 1)) as f64).log2()); }
    for i in 0..4 { for j in (i + 1)..4 {
        let mut h = HashMap::new(); for r in &q { *h.entry(r[i] as u64 * k.pow(5) + r[j] as u64).or_insert(0u64) += 1; }
        println!("MI(q{},q{}) = {:.4} bits", i + 1, j + 1, ent(&marg[i], nb) + ent(&marg[j], nb) - ent(&h, nb));
    } }
    let mut forms: Vec<(f64, [u64; 4])> = (0..k.pow(4)).into_par_iter().filter_map(|c| {
        let l = [c % k, (c / k) % k, (c / k / k) % k, c / k / k / k];
        if l.iter().all(|&v| v == 0) { return None; }
        let mut cnt = vec![0u64; k as usize]; for r in &q { let s = (0..4).map(|j| l[j] * r[j] as u64).sum::<u64>() % k; cnt[s as usize] += 1; }
        let h: f64 = cnt.iter().filter(|&&c| c > 0).map(|&c| { let p = c as f64 / nb; -p * p.log2() }).sum();
        Some(((k as f64).log2() - h, l))
    }).collect();
    forms.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("top linear forms mod K by entropy deficit (bits): {:?}", &forms[..6.min(forms.len())]);
    println!("median deficit {:.3e}", forms[forms.len() / 2].0);
}
