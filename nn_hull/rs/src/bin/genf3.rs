//! Rust/rayon generator for the g-block Fourier-target datasets (port of blockagg3.py make()).
//! Usage: genf3 g B SEED NT      -> data/f3raw{g}_{SEED}_{train,e20,e21}_{x,t,y}.bin + meta.json (raw, unnormalised features)
//!        genf3 verify g file    -> reads "N v0" lines, prints 120 features + 9 targets per line (for checking against numpy)
use rayon::prelude::*; use std::io::Write;
const H: usize = 4; const FP: usize = 128; const V: usize = 64;
fn sm(mut z: u64) -> u64 { z = z.wrapping_add(0x9E3779B97F4A7C15); z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); z ^ (z >> 31) }
fn u01(z: u64) -> f64 { (z >> 11) as f64 / (1u64 << 53) as f64 }
fn pm1(x: f64) -> f64 { x - x.floor() }
fn row(n: i64, v0: i64, g: i64, f: &mut [f32], t: &mut [f32]) {
    let two = 2.0 * std::f64::consts::PI;
    // targets
    let mut s = 0.0f64; let mut tr = [0f64; H]; let mut ti = [0f64; H];
    for j in 0..g { let v = v0 + j; let rem = n % v; let vf = v as f64; let r = rem as f64 / vf; s += r - 0.5;
        let (si, co) = (two * r).sin_cos(); let (mut cr, mut ci) = (1.0f64, 0.0f64);
        for h in 0..H { let (nr, ni) = (cr * co - ci * si, cr * si + ci * co); cr = nr; ci = ni; tr[h] += cr; ti[h] += ci; } }
    let sg_ = (g as f64).sqrt(); for h in 0..H { t[h] = (tr[h] / sg_) as f32; t[H + h] = (ti[h] / sg_) as f32; } t[2 * H] = (s / sg_) as f32;
    // features
    let nf = n as f64; let v0f = v0 as f64; let sq = nf.sqrt(); let gf = g as f64;
    let alpha = (n % v0) as f64 / v0f; let s2 = nf / (v0f * v0f); let beta = nf / (v0f * v0f * v0f); let sf = s2 - s2.floor();
    let mut ft: Vec<f64> = vec![alpha, sf, (two * alpha).sin(), (two * alpha).cos(), (two * sf).sin(), (two * sf).cos(), (beta * gf * gf + 1e-30).ln(), (v0f / sq).ln(), s2.ln(), nf.log10() - 18.0];
    let (mut x0, mut qm, mut q, mut dl) = (sf, 0.0f64, 1.0f64, 1.0f64);
    for k in 0..10 {
        if x0 < 1e-15 { x0 = 1e-15; } let inv = 1.0 / x0; let a = inv.floor(); let xr = inv - a; let qn = a * q + qm; qm = q; q = qn; if k > 0 { dl *= x0; }
        let qa = pm1(q * alpha);
        ft.extend_from_slice(&[a.ln(), (q / gf).ln(), (dl * gf + 1e-30).ln(), (two * qa).sin(), (two * qa).cos(), (beta * q * q + 1e-30).ln()]); x0 = xr; }
    let mut a_ = alpha; let mut sg = if 1.0 - sf < 1e-12 { 1e-12 } else { 1.0 - sf }; let mut gk = gf;
    for _ in 0..10 {
        let m = (sg * (gk - 1.0) + a_).floor(); let alive = gk > 1.0;
        if alive { ft.extend_from_slice(&[(gk + 1.0).ln(), a_, sg, (two * a_).sin(), (1.0 / sg.max(1e-9)).ln()]); } else { ft.extend_from_slice(&[0.0; 5]); }
        let inv = 1.0 / sg.max(1e-9);
        if alive { a_ = pm1(-a_ * inv); let fr = pm1(inv); sg = if fr < 1e-12 { 1e-12 } else { fr }; gk = m.max(0.0); } else { a_ = 0.0; sg = 0.5; gk = 0.0; } }
    for (i, x) in ft.iter().enumerate() { f[i] = *x as f32; }
}
fn draw(seed: u64, i: u64, lo: f64, hi: f64) -> (i64, i64) {
    let z = sm(seed ^ sm(i)); let n = 10f64.powf(lo.log10() + u01(z) * (hi.log10() - lo.log10())) as i64;
    let v0 = ((n as f64).sqrt() * (0.5 + 0.5 * u01(sm(z)))) as i64; (n, v0) }
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "verify" { let g: i64 = a[2].parse().unwrap(); let txt = std::fs::read_to_string(&a[3]).unwrap();
        for l in txt.lines() { let mut it = l.split_whitespace(); let n: i64 = it.next().unwrap().parse().unwrap(); let v0: i64 = it.next().unwrap().parse().unwrap();
            let mut f = vec![0f32; FP]; let mut t = vec![0f32; V]; row(n, v0, g, &mut f, &mut t);
            println!("{}", f[..120].iter().chain(t[..9].iter()).map(|x| format!("{x:.9e}")).collect::<Vec<_>>().join(" ")); } return; }
    let g: i64 = a[1].parse().unwrap(); let b: usize = a[2].parse().unwrap(); let seed: u64 = a[3].parse().unwrap(); let nt: usize = a[4].parse().unwrap();
    let tag = format!("f3raw{g}_{seed}");
    for (name, cnt, lo, hi, salt) in [("train", b, 1e16, 4e18, 1u64), ("e20", nt, 5e18, 9e18, 2), ("e21", nt, 1e16, 4e18, 3)] {
        let n = cnt / 4096 * 4096; let sd = sm(seed * 1000 + salt);
        let mut xs = vec![0f32; n * FP]; let mut ts = vec![0f32; n * V];
        xs.par_chunks_mut(FP).zip(ts.par_chunks_mut(V)).enumerate().for_each(|(i, (f, t))| { let (nn, v0) = draw(sd, i as u64, lo, hi); row(nn, v0, g, f, t); });
        let w = |suffix: &str, bytes: &[u8]| { std::fs::File::create(format!("data/{tag}_{name}_{suffix}.bin")).unwrap().write_all(bytes).unwrap(); };
        w("x", bytemuck::cast_slice(&xs)); w("t", bytemuck::cast_slice(&ts)); w("y", &vec![0u8; n * 4]);
    }
    std::fs::write(format!("data/{tag}_meta.json"), "{\"mode\": 98, \"Fp\": 128, \"V\": 64, \"sets\": {}}").unwrap();
    println!("{tag} done");
}
