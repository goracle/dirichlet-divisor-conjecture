// Aggregate coefficient per Li key: C[key] = sum over blocks with that key of w_b e(theta_b), w=(aB)^(-3/4), theta=frac(2 sqrt(N a B)).
// Output binary records (key u64, re f64, im f64) to path. Usage: diagc N K e out
use rayon::prelude::*; use std::collections::HashMap; use std::io::Write;
fn isqrt(n: u128) -> u128 { if n == 0 { return 0; } let mut x = (n as f64).sqrt() as u128; while x * x > n { x -= 1; } while (x + 1) * (x + 1) <= n { x += 1; } x }
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: u128 = a[1].parse::<f64>().unwrap() as u128; let k: u64 = a[2].parse().unwrap(); let e: u32 = a[3].parse().unwrap(); let x: u64 = 1 << e;
    let cj = [0.5f64, -1.0 / 8.0, 1.0 / 16.0, -5.0 / 128.0]; let amax = ((2 * x) as f64).sqrt() as u64 + 2; let (k3, k4) = (k.pow(3), k.pow(4));
    let maps: HashMap<u64, (f64, f64)> = (1..=amax).into_par_iter().fold(HashMap::new, |mut m: HashMap<u64, (f64, f64)>, aa| {
        let lo = aa.max((x + aa - 1) / aa); let hi = (2 * x - 1) / aa; let mut b = lo;
        while b + k - 1 <= hi {
            let ab = aa as u128 * b as u128; let big = isqrt(4 * n * ab * (1u128 << 32)); // 2 sqrt(N aB) * 2^16
            let theta = (big & 0xFFFF) as f64 / 65536.0; let af = 2.0 * (n as f64 * ab as f64).sqrt(); let rho = k as f64 / b as f64; let mut r = [0u64; 4];
            for j in 1..=4usize { let v = (af * cj[j - 1] * rho.powi(j as i32)).round(); let mm = (k as i128).pow(j as u32); r[j - 1] = ((v as i128).rem_euclid(mm)) as u64; }
            let key = ((r[0] * k * k + r[1]) * k3 + r[2]) * k4 + r[3];
            let w = (ab as f64).powf(-0.75); let ph = 2.0 * std::f64::consts::PI * theta; let ent = m.entry(key).or_insert((0.0, 0.0)); ent.0 += w * ph.cos(); ent.1 += w * ph.sin();
            b += k;
        }
        m
    }).reduce(HashMap::new, |mut m1, m2| { for (kk, v) in m2 { let en = m1.entry(kk).or_insert((0.0, 0.0)); en.0 += v.0; en.1 += v.1; } m1 });
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[4]).unwrap());
    for (kk, v) in &maps { f.write_all(&kk.to_le_bytes()).unwrap(); f.write_all(&v.0.to_le_bytes()).unwrap(); f.write_all(&v.1.to_le_bytes()).unwrap(); }
    println!("keys {}", maps.len());
}
