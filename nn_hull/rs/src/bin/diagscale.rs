// Streaming distinct-key count for Li-table keys of all greedy length-K blocks of shell X<=aB<2X. Usage: diagscale N K e
use rayon::prelude::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: f64 = a[1].parse().unwrap(); let k: u64 = a[2].parse().unwrap(); let e: u32 = a[3].parse().unwrap(); let x: u64 = 1 << e;
    let cj = [0.5f64, -1.0 / 8.0, 1.0 / 16.0, -5.0 / 128.0];
    let amax = ((2 * x) as f64).sqrt() as u64 + 2; let k3 = k.pow(3); let k4 = k.pow(4);
    let (nb, mut keys): (u64, Vec<u64>) = (1..=amax).into_par_iter().fold(|| (0u64, Vec::<u64>::new()), |(mut cnt, mut v), aa| {
        let lo = aa.max((x + aa - 1) / aa); let hi = (2 * x - 1) / aa; let mut b = lo;
        while b + k - 1 <= hi {
            let big_a = 2.0 * (n * aa as f64 * b as f64).sqrt(); let rho = k as f64 / b as f64; let mut r = [0u64; 4];
            for j in 1..=4usize { let val = (big_a * cj[j - 1] * rho.powi(j as i32)).round(); let m = (k as i128).pow(j as u32); r[j - 1] = ((val as i128).rem_euclid(m)) as u64; }
            v.push(((r[0] * k * k + r[1]) * k3 + r[2]) * k4 + r[3]); cnt += 1; b += k;
            if v.len() > 2_000_000 { v.sort_unstable(); v.dedup(); }
        }
        (cnt, v)
    }).reduce(|| (0, vec![]), |(c1, mut v1), (c2, v2)| { v1.extend(v2); v1.par_sort_unstable(); v1.dedup(); (c1 + c2, v1) });
    keys.par_sort_unstable(); keys.dedup();
    println!("N={n:.0e} K={k} X=2^{e}: blocks={nb} distinct={} ratio={:.4} key space={:.2e} used={:.2e}", keys.len(), keys.len() as f64 / nb as f64, (k as f64).powi(10), keys.len() as f64 / (k as f64).powi(10));
}
