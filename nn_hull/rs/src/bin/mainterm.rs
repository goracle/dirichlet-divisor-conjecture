//! Closed-form quadratic-phase main term for block sums T_h = sum_{j<g} e(h N/(v0+j)) (h=1..4) and S = sum (frac(N/v)-1/2).
//! Poisson (Euler midpoint) + Fresnel; no O(g) loop. Usage: mainterm test g count seed M Hs
use rayon::prelude::*;
const PI: f64 = std::f64::consts::PI;
type C = (f64, f64);
fn cm(a: C, b: C) -> C { (a.0*b.0 - a.1*b.1, a.0*b.1 + a.1*b.0) }
fn cd(a: C, b: C) -> C { let d = b.0*b.0 + b.1*b.1; ((a.0*b.0 + a.1*b.1)/d, (a.1*b.0 - a.0*b.1)/d) }
fn expi(t: f64) -> C { let (s, c) = (2.0*PI*t).sin_cos(); (c, s) }
/// Fresnel integrals C(x), S(x) with int_0^x cos/sin(pi t^2/2) dt (Numerical Recipes frenel, eps 1e-15)
pub fn fresnel(x: f64) -> (f64, f64) {
    let eps = 1e-16; let ax = x.abs();
    let (c, s);
    if ax < 1e-150 { c = ax; s = 0.0; }
    else if ax <= 1.5 {
        let (mut sum, mut sums, mut sumc) = (0.0, 0.0, ax); let mut sign = 1.0; let fact = PI/2.0*ax*ax; let mut odd = true; let mut term = ax; let mut n = 3.0;
        for k in 1..200 {
            term *= fact / k as f64; sum += sign*term/n; let test = sum.abs()*eps;
            if odd { sign = -sign; sums = sum; sum = sumc; } else { sumc = sum; sum = sums; }
            if term < test { break; } odd = !odd; n += 2.0; let _ = k;
        }
        s = sums; c = sumc;
    } else {
        let pix2 = PI*ax*ax; let mut b: C = (1.0, -pix2); let mut cc: C = (1e300, 0.0); let mut d = cd((1.0, 0.0), b); let mut h = d; let mut n = -1.0;
        for _ in 2..2000 {
            n += 2.0; let a = -n*(n+1.0); b = (b.0 + 4.0, b.1);
            let ad = cm((a, 0.0), d); d = cd((1.0, 0.0), (ad.0 + b.0, ad.1 + b.1));
            let ac = cd((a, 0.0), cc); cc = (b.0 + ac.0, b.1 + ac.1);
            let del = cm(cc, d); h = cm(h, del);
            if (del.0 - 1.0).abs() + del.1.abs() < eps { break; }
        }
        h = cm((ax, -ax), h);
        let e = (0.5*pix2).sin_cos(); let eh = cm((e.1, e.0), h);
        let cs = cm((0.5, 0.5), (1.0 - eh.0, -eh.1)); c = cs.0; s = cs.1;
    }
    if x < 0.0 { (-c, -s) } else { (c, s) }
}
/// I = int_0^g e(c2 y^2 - f y) dy
fn fres_int(c2: f64, f: f64, g: f64) -> C {
    let s = 2.0*c2.sqrt(); let x0 = f/(2.0*c2); let (u1, u2) = (s*(0.0 - x0), s*(g - x0));
    let (c2_, s2_) = fresnel(u2); let (c1_, s1_) = fresnel(u1);
    let i = (c2_ - c1_, s2_ - s1_); let ph = expi(-c2*x0*x0); let r = cm(ph, i); (r.0/s, r.1/s)
}
/// sum_{j<g} e(a0 - c1 j + c2 j^2) by Poisson with Fresnel, m range covering stationary points +- mext
pub fn quadsum(a0: f64, c1: f64, c2: f64, g: f64, mext: i64) -> C {
    let lo = -0.5; let mut tot: C = (0.0, 0.0);
    let mlo = (-c1 + 2.0*c2*lo).floor() as i64 - mext; let mhi = (-c1 + 2.0*c2*(g + lo)).ceil() as i64 + mext;
    for m in mlo..=mhi {
        let f = c1 + m as f64; let ph = a0 - f*lo + c2*lo*lo; let ff = f - 2.0*c2*lo;
        let t = cm(expi(ph), fres_int(c2, ff, g)); tot.0 += t.0; tot.1 += t.1;
    }
    tot
}
fn sm(mut z: u64) -> u64 { z = z.wrapping_add(0x9E3779B97F4A7C15); z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); z ^ (z >> 31) }
fn u01(z: u64) -> f64 { (z >> 11) as f64 / (1u64 << 53) as f64 }
fn draw(seed: u64, i: u64, lo: f64, hi: f64) -> (i64, i64) {
    let z = sm(seed ^ sm(i)); let n = 10f64.powf(lo.log10() + u01(z) * (hi.log10() - lo.log10())) as i64;
    let v0 = ((n as f64).sqrt() * (0.5 + 0.5 * u01(sm(z)))) as i64; (n, v0) }
/// main-term targets [T_h re (4), T_h im (4), S] unscaled, from quadratic Poisson; S via Fourier series up to hs terms
pub fn main_terms(n: i64, v0: i64, g: i64, mext: i64, hs: usize) -> [f64; 9] {
    let v2 = (v0 as u128)*(v0 as u128); let c1 = ((n as u128) % v2) as f64 / v2 as f64; let c2 = n as f64 / (v0 as f64).powi(3); let a0 = (n % v0) as f64 / v0 as f64;
    let mut out = [0f64; 9]; let mut s = 0.0;
    for h in 1..=hs { let hf = h as f64; let t = quadsum((hf*a0).fract(), (hf*c1).fract(), hf*c2, g as f64, mext);
        if h <= 4 { out[h-1] = t.0; out[4+h-1] = t.1; } s -= t.1/(PI*hf); }
    out[8] = s; out
}
fn truth(n: i64, v0: i64, g: i64) -> [f64; 9] {
    let mut tr = [0f64; 4]; let mut ti = [0f64; 4]; let mut s = 0.0;
    for j in 0..g { let v = v0 + j; let r = (n % v) as f64 / v as f64; s += r - 0.5; let (si, co) = (2.0*PI*r).sin_cos(); let (mut cr, mut ci) = (1.0, 0.0);
        for h in 0..4 { let (nr, ni) = (cr*co - ci*si, cr*si + ci*co); cr = nr; ci = ni; tr[h] += cr; ti[h] += ci; } }
    [tr[0],tr[1],tr[2],tr[3],ti[0],ti[1],ti[2],ti[3],s]
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "bench" { let g: i64 = a[2].parse().unwrap(); let cnt: u64 = a[3].parse().unwrap(); let mext: i64 = a[4].parse().unwrap(); let hs: usize = a[5].parse().unwrap();
        let rows: Vec<(i64,i64)> = (0..cnt).map(|i| draw(9, i, 1e16, 4e18)).collect();
        let t0 = std::time::Instant::now(); let mut acc = 0.0; for &(n, v0) in &rows { acc += main_terms(n, v0, g, mext, hs)[0]; } let tm = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now(); for &(n, v0) in rows.iter().take(200) { acc += truth(n, v0, g)[0]; } let tt = t1.elapsed().as_secs_f64();
        let mut nm = 0.0; for &(n, v0) in &rows { let v2 = (v0 as u128)*(v0 as u128); let c1 = ((n as u128) % v2) as f64 / v2 as f64; let c2 = n as f64/(v0 as f64).powi(3); nm += (g as f64*c2*2.0) + 2.0*mext as f64 + 2.0 + c1*0.0; }
        println!("main term (h<= {hs}, M={mext}): {:.1} us/block single thread; mean Poisson terms per h ~{:.0}; direct sum g={g}: {:.1} us/block ({:.0}x); acc {acc:.1}", tm/cnt as f64*1e6, nm/cnt as f64, tt/200.0*1e6, (tt/200.0)/(tm/cnt as f64)); return; }
    if a[1] == "diag" { let g: i64 = a[2].parse().unwrap(); let cnt: u64 = a[3].parse().unwrap(); let mext: i64 = a[4].parse().unwrap();
        // buckets by log10(c2 g^2): [numerics: quadbrute vs poisson], [cubic: truth vs quadbrute], [total]
        let r: Vec<(f64,[f64;3],f64)> = (0..cnt).into_par_iter().map(|i| { let (n, v0) = draw(11, i, 1e16, 4e18);
            let v2 = (v0 as u128)*(v0 as u128); let c1 = ((n as u128) % v2) as f64 / v2 as f64; let c2 = n as f64/(v0 as f64).powi(3); let a0 = (n % v0) as f64 / v0 as f64;
            let (mut qr, mut qi) = (0.0, 0.0); for j in 0..g { let jf = j as f64; let (si, co) = (2.0*PI*(a0 - c1*jf + c2*jf*jf).rem_euclid(1.0)).sin_cos(); qr += co; qi += si; }
            let p = quadsum(a0, c1, c2, g as f64, mext); let t = truth(n, v0, g);
            (c2*(g as f64).powi(2), [ (qr-p.0).powi(2)+(qi-p.1).powi(2), (t[0]-qr).powi(2)+(t[4]-qi).powi(2), (t[0]-p.0).powi(2)+(t[4]-p.1).powi(2) ], t[0]*t[0]+t[4]*t[4]) }).collect();
        let mut bk = vec![([0.0f64;3],0.0f64,0u32); 12];
        for (c, e, m2) in r.iter().map(|x| (x.0, x.1, x.2)) { let b = ((c.log10()+6.0).floor().max(0.0).min(11.0)) as usize; for k in 0..3 { bk[b].0[k] += e[k]; } bk[b].1 += m2; bk[b].2 += 1; }
        for (b, x) in bk.iter().enumerate() { if x.2 > 0 { println!("c2g2~1e{}: rows {} | poisson-vs-quadbrute {:.2e} | truth-vs-quadbrute(cubic+) {:.2e} | truth-vs-poisson {:.2e}", b as i32 - 6, x.2, x.0[0]/x.1, x.0[1]/x.1, x.0[2]/x.1); } } return; }
    let g: i64 = a[2].parse().unwrap(); let cnt: u64 = a[3].parse().unwrap(); let seed: u64 = a[4].parse().unwrap(); let mext: i64 = a[5].parse().unwrap(); let hs: usize = a[6].parse().unwrap();
    let (lo, hi) = (1e16, 4e18);
    let res: Vec<([f64;9],[f64;9])> = (0..cnt).into_par_iter().map(|i| { let (n, v0) = draw(seed, i, lo, hi); (truth(n, v0, g), main_terms(n, v0, g, mext, hs)) }).collect();
    if a.len() > 7 { let mut bk = vec![(0.0f64,0.0f64,0u32); 12];
        for (i, (t, m)) in res.iter().enumerate() { let (n, v0) = draw(seed, i as u64, lo, hi); let ph3 = 2.0*PI*n as f64*(g as f64).powi(3)/(v0 as f64).powi(4); let c2g2 = n as f64/(v0 as f64).powi(3)*(g as f64).powi(2); let b = if a.len() > 8 { ((c2g2.log10()+6.0).floor().max(0.0).min(11.0)) as usize } else { ((ph3.log10()+6.0).floor().max(0.0).min(11.0)) as usize };
            for k in 0..8 { bk[b].0 += (t[k]-m[k]).powi(2); bk[b].1 += t[k]*t[k]; } bk[b].2 += 1; }
        for (b, x) in bk.iter().enumerate() { if x.2 > 0 { println!("cubic phase 2pi N g^3/v0^4 ~1e{}: rows {} 1-R2(T) = {:.2e}", b as i32 - 6, x.2, x.0/x.1); } } return; }
    let names = ["T1re","T2re","T3re","T4re","T1im","T2im","T3im","T4im","S"];
    for k in 0..9 { let (mut e, mut m2) = (0.0, 0.0); for (t, m) in &res { e += (t[k]-m[k]).powi(2); m2 += t[k]*t[k]; } println!("{} : 1-R2 of main term = {:.3e}  (resid rms/sqrt(g) {:.3e}, target rms/sqrt(g) {:.3e})", names[k], e/m2, (e/cnt as f64).sqrt()/(g as f64).sqrt(), (m2/cnt as f64).sqrt()/(g as f64).sqrt()); }
}
