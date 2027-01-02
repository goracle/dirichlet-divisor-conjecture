// Distinct degree-R keys (q_j = round(c_j 2 sqrt(N a B) (K/B)^j) mod K^j, j<=R) over all greedy length-K blocks of shell X<=aB<2X. Usage: diagr N K e R
// Tests whether a lazy (occupied-only) table can be smaller than the block count at the H=N^(3/10) balance.
use rayon::prelude::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: f64 = a[1].parse().unwrap(); let k: u64 = a[2].parse().unwrap(); let e: u32 = a[3].parse().unwrap(); let r: usize = a[4].parse().unwrap(); let x: u64 = 1 << e;
    let mut cj = vec![0.5f64]; for j in 1..r { let p = cj[j - 1]; cj.push(p * (0.5 - j as f64) / (j as f64 + 1.0) * if j == 0 { 1.0 } else { 1.0 }); }
    // binomial C(1/2,j): c_1=1/2, c_j = c_{j-1} (1/2-(j-1))/j
    let mut c = vec![0.5f64]; for j in 2..=r { let p = c[j - 2]; c.push(p * (0.5 - (j as f64 - 1.0)) / j as f64); }
    let amax = ((2 * x) as f64).sqrt() as u64 + 2;
    let mut keys: Vec<u128> = (1..=amax).into_par_iter().flat_map_iter(|aa| {
        let lo = aa.max((x + aa - 1) / aa); let hi = (2 * x - 1) / aa; let mut out = vec![]; let mut b = lo;
        while b + k - 1 <= hi {
            let big_a = 2.0 * (n * aa as f64 * b as f64).sqrt(); let rho = k as f64 / b as f64; let mut key: u128 = 0;
            for j in 1..=r { let v = (big_a * c[j - 1] * rho.powi(j as i32)).round(); let m = (k as i128).pow(j as u32); let q = (v as i128).rem_euclid(m) as u128; key = key.wrapping_mul(0x9E3779B97F4A7C15F39CC0605CEDC835).wrapping_add(q + 1); }
            out.push(key); b += k;
        }
        out.into_iter()
    }).collect();
    let nb = keys.len(); keys.par_sort_unstable(); keys.dedup();
    println!("N={n:.1e} K={k} R={r} X=2^{e}: blocks={nb} distinct keys={} ({:.4} of blocks); full table K^{}={:.3e}", keys.len(), keys.len() as f64 / nb as f64, r * (r + 1) / 2, (k as f64).powi((r * (r + 1) / 2) as i32));
}
