//! hoying928 -- SLOW REFERENCE implementation of the n^(9/28) Hoying-sum route.
//!
//!     a(n+1) = A_n = sum_{k<=n} (n+1-k) d(k) = round(Ahat)
//!
//! STATUS: a Rust port of HoyingSum.jl (which matched brute force at n = 100, 500, 2000).
//! This Rust code has NOT been compiled or run by its author.  Nothing here is certified:
//! quadrature errors are self-convergence estimates, not rigorous bounds.  The Lean proof
//! covers only the Lean-defined algorithm and only n+1 >= 2^65536.
//!
//! Correspondence with the Lean model (see the header of HoyingSum.jl for details):
//!   Ahat = 2*(small + block) - diag + loc
//!   f(m) = -(K1 Im(e^{i th_m} F_{3/2}) + K2 Re(e^{i th_m} F_{1/2}))
//!   loc  = ∫ eta(u) P(x(u)) du + sum over the window of d(k) corr(k)
//! The block oracle is the exact direct sum (idealised, as in Lean); the fast Bluestein /
//! moment-table evaluation is NOT implemented, so cost is ~ M log M quadratures.

use rayon::prelude::*;
use rug::float::Constant;
use rug::ops::Pow;
use rug::{Float, Integer};
use std::sync::Mutex;

static QERR: Mutex<f64> = Mutex::new(0.0);
const PMAX: usize = 1 << 12;
const GL_Q: usize = 24;

fn record_err(e: f64) {
    let mut g = QERR.lock().unwrap();
    if e > *g {
        *g = e;
    }
}

// ------------------------------------------------------------------ small integer helpers

fn isqrt_u64(n: u64) -> u64 {
    let mut r = (n as f64).sqrt() as u64;
    while r.checked_mul(r).map_or(true, |v| v > n) {
        r -= 1;
    }
    while (r + 1).checked_mul(r + 1).map_or(false, |v| v <= n) {
        r += 1;
    }
    r
}

fn floor_usize(x: &Float) -> usize {
    x.clone().floor().to_integer().unwrap().to_usize().unwrap()
}
fn ceil_usize(x: &Float) -> usize {
    x.clone().ceil().to_integer().unwrap().to_usize().unwrap()
}
fn floor_u64(x: &Float) -> u64 {
    x.clone().floor().to_integer().unwrap().to_u64().unwrap()
}
fn ceil_u64(x: &Float) -> u64 {
    x.clone().ceil().to_integer().unwrap().to_u64().unwrap()
}

// ------------------------------------------------------------------ factoring (u64 < 2^63)

fn mulmod(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % (m as u128)) as u64
}
fn powmod(mut b: u64, mut e: u64, m: u64) -> u64 {
    let mut r = 1 % m;
    b %= m;
    while e > 0 {
        if e & 1 == 1 {
            r = mulmod(r, b, m);
        }
        b = mulmod(b, b, m);
        e >>= 1;
    }
    r
}
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}
const MR_BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for &p in MR_BASES.iter() {
        if n % p == 0 {
            return n == p;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while d % 2 == 0 {
        d /= 2;
        s += 1;
    }
    'outer: for &a in MR_BASES.iter() {
        let mut x = powmod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 0..s - 1 {
            x = mulmod(x, x, n);
            if x == n - 1 {
                continue 'outer;
            }
        }
        return false;
    }
    true
}

fn rho(n: u64) -> u64 {
    if n % 2 == 0 {
        return 2;
    }
    let mut c = 1u64;
    loop {
        let f = |x: u64| (mulmod(x, x, n) + c) % n;
        let (mut x, mut y, mut d) = (2u64, 2u64, 1u64);
        while d == 1 {
            x = f(x);
            y = f(f(y));
            d = gcd(x.abs_diff(y), n);
        }
        if d != n {
            return d;
        }
        c += 1;
    }
}

fn factor_rec(n: u64, out: &mut Vec<u64>) {
    if n == 1 {
        return;
    }
    if is_prime(n) {
        out.push(n);
        return;
    }
    let d = rho(n);
    factor_rec(d, out);
    factor_rec(n / d, out);
}

/// Number of divisors of k (k >= 1, k < 2^63).
pub fn ndiv(mut k: u64) -> u64 {
    let mut res = 1u64;
    let mut p = 2u64;
    while p < 100 && p * p <= k {
        let mut e = 0u64;
        while k % p == 0 {
            k /= p;
            e += 1;
        }
        res *= e + 1;
        p += 1;
    }
    if k > 1 {
        let mut fs = Vec::new();
        factor_rec(k, &mut fs);
        fs.sort_unstable();
        let mut i = 0;
        while i < fs.len() {
            let mut j = i;
            while j < fs.len() && fs[j] == fs[i] {
                j += 1;
            }
            res *= (j - i) as u64 + 1;
            i = j;
        }
    }
    res
}

// ------------------------------------------------------------------ exact reference sums

/// Literal sum_{k<=n} (n+1-k) d(k) via a divisor sieve (small n only).
pub fn hoying_brute(n: usize) -> i128 {
    let mut d = vec![0u32; n + 1];
    for a in 1..=n {
        let mut m = a;
        while m <= n {
            d[m] += 1;
            m += a;
        }
    }
    (1..=n).map(|k| (n + 1 - k) as i128 * d[k] as i128).sum()
}

/// O(sqrt n) hyperbola formula (3) of the weighted-Sladkey note.
pub fn hoying_sqrt(n: u64) -> i128 {
    let m = isqrt_u64(n);
    let n1 = n as i128 + 1;
    let mut s: i128 = 0;
    for x in 1..=m {
        let q = (n / x) as i128;
        s += q * n1 - (x as i128) * q * (q + 1) / 2;
    }
    let mm = m as i128;
    let tm = mm * (mm + 1) / 2;
    2 * s - (mm * mm * n1 - tm * tm)
}

// ------------------------------------------------------------------ quadrature

pub struct Rule {
    x: Vec<Float>,
    w: Vec<Float>,
}

fn legendre_pair(q: usize, z: &Float, prec: u32) -> (Float, Float) {
    let mut p1 = Float::with_val(prec, 1);
    let mut p2 = Float::with_val(prec, 0);
    for j in 1..=q {
        let p3 = p2;
        p2 = p1;
        let a = Float::with_val(prec, z * (2 * j as u32 - 1)) * &p2;
        let b = Float::with_val(prec, &p3 * (j as u32 - 1));
        p1 = (a - b) / (j as u32);
    }
    (p1, p2)
}

fn leg_and_deriv(q: usize, z: &Float, prec: u32) -> (Float, Float) {
    let (p1, p2) = legendre_pair(q, z, prec);
    let zz = Float::with_val(prec, z * z);
    let denom = zz - 1u32;
    let num = (Float::with_val(prec, z * &p1) - &p2) * (q as u32);
    (p1, num / denom)
}

pub fn gl_rule(q: usize, prec: u32) -> Rule {
    let tol = Float::with_val(prec, 2).pow(8 - prec as i32);
    let mut xs = Vec::with_capacity(q);
    let mut ws = Vec::with_capacity(q);
    for i in 1..=q {
        let guess = (std::f64::consts::PI * (i as f64 - 0.25) / (q as f64 + 0.5)).cos();
        let mut z = Float::with_val(prec, guess);
        for _ in 0..200 {
            let (p1, pp) = leg_and_deriv(q, &z, prec);
            let dz = Float::with_val(prec, &p1 / &pp);
            z -= &dz;
            if dz.abs() < tol {
                break;
            }
        }
        let (_, pp) = leg_and_deriv(q, &z, prec);
        let one_minus = Float::with_val(prec, 1u32 - Float::with_val(prec, &z * &z));
        let w = Float::with_val(prec, 2u32) / (one_minus * &pp * &pp);
        xs.push(z);
        ws.push(w);
    }
    Rule { x: xs, w: ws }
}

fn zero_arr<const K: usize>(prec: u32) -> [Float; K] {
    std::array::from_fn(|_| Float::with_val(prec, 0))
}

fn quad_fixed<const K: usize, F>(
    f: &F,
    a: &Float,
    b: &Float,
    panels: usize,
    rule: &Rule,
    prec: u32,
) -> [Float; K]
where
    F: Fn(&Float) -> [Float; K],
{
    let h = Float::with_val(prec, b - a) / (panels as u32);
    let half = Float::with_val(prec, &h / 2u32);
    let mut acc: [Float; K] = zero_arr(prec);
    for p in 0..panels {
        let off = Float::with_val(prec, &h * (2 * p as u32 + 1)) / 2u32;
        let mid = Float::with_val(prec, a + &off);
        let mut panel: [Float; K] = zero_arr(prec);
        for i in 0..rule.x.len() {
            let xi = Float::with_val(prec, &mid + Float::with_val(prec, &half * &rule.x[i]));
            let v = f(&xi);
            for k in 0..K {
                panel[k] += Float::with_val(prec, &rule.w[i] * &v[k]);
            }
        }
        for k in 0..K {
            acc[k] += Float::with_val(prec, &half * &panel[k]);
        }
    }
    acc
}

/// Composite Gauss-Legendre with panel doubling until two successive rules agree to `tol`.
fn aquad<const K: usize, F>(
    f: &F,
    a: &Float,
    b: &Float,
    tol: &Float,
    rule: &Rule,
    prec: u32,
) -> [Float; K]
where
    F: Fn(&Float) -> [Float; K],
{
    if a == b {
        return zero_arr(prec);
    }
    let mut p = 2usize;
    let mut prev = quad_fixed(f, a, b, p, rule, prec);
    loop {
        let p2 = 2 * p;
        let cur = quad_fixed(f, a, b, p2, rule, prec);
        let mut err = Float::with_val(prec, 0);
        for k in 0..K {
            let d = Float::with_val(prec, &cur[k] - &prev[k]).abs();
            if d > err {
                err = d;
            }
        }
        if err <= *tol || p2 >= PMAX {
            record_err(err.to_f64());
            return cur;
        }
        prev = cur;
        p = p2;
    }
}

pub struct Quad {
    prec: u32,
    tol: Float,
    rule: Rule,
}

impl Quad {
    fn int1<F: Fn(&Float) -> Float>(&self, f: F, a: &Float, b: &Float) -> Float {
        let g = |x: &Float| [f(x)];
        let [v] = aquad(&g, a, b, &self.tol, &self.rule, self.prec);
        v
    }
    fn int2<F: Fn(&Float) -> (Float, Float)>(&self, f: F, a: &Float, b: &Float) -> (Float, Float) {
        let g = |x: &Float| {
            let (r, i) = f(x);
            [r, i]
        };
        let [r, i] = aquad(&g, a, b, &self.tol, &self.rule, self.prec);
        (r, i)
    }
}

/// bump(u) = exp(-1/(1-u^2)) on |u| < 1, else 0.
fn bump(u: &Float, prec: u32) -> Float {
    if u.clone().abs() >= 1 {
        return Float::with_val(prec, 0);
    }
    let t = Float::with_val(prec, u * u);
    let d = Float::with_val(prec, 1u32 - t);
    (-(Float::with_val(prec, 1u32) / d)).exp()
}

// ------------------------------------------------------------------ parameters

pub struct Params {
    pub n: u64,
    pub q: Quad,
    pub nn: Float,
    pub h: Float,
    pub l: Float,
    pub z: Float,
    pub etavar: Float,
    pub s: Float,
    pub delta: Float,
    pub mreal: Float,
    pub m: usize,
    pub x0: usize,
    pub j: usize,
    lo2: Float,
    hi2: Float,
    mbar: Float,
    pi: Float,
    gamma: Float,
}

pub fn make_params(n: u64, a_par: f64, m_override: Option<usize>, tol_exp: u32, prec: u32) -> Params {
    assert!(n >= 1 && n < (1u64 << 62), "need 1 <= n < 2^62");
    let rule = gl_rule(GL_Q, prec);
    let tol = Float::with_val(prec, 10u32).pow(-(tol_exp as i32));
    let q = Quad { prec, tol, rule };
    let nn = Float::with_val(prec, n) + 1u32;
    let e928 = Float::with_val(prec, 9u32) / 28u32;
    let h = nn.clone().pow(&e928);
    let l = h.clone() / (nn.clone().sqrt() * 4u32);
    let neg1 = Float::with_val(prec, -1);
    let one = Float::with_val(prec, 1);
    let z = q.int1(|u| bump(u, prec), &neg1, &one);
    let etavar = q.int1(|u| bump(u, prec) * Float::with_val(prec, u * u), &neg1, &one) / &z;
    let l2 = Float::with_val(prec, &l * &l);
    let s = (nn.clone() - Float::with_val(prec, &l2 * &etavar)).sqrt();
    let delta = Float::with_val(prec, &l / &s);
    let mreal = match m_override {
        Some(m) => Float::with_val(prec, m as u64),
        None => {
            let lg = nn.clone().ln();
            let t = (Float::with_val(prec, a_par) + 6u32) * lg;
            t.pow(4u32) * &nn / (Float::with_val(prec, &h * &h) * 4u32)
        }
    };
    let m = floor_usize(&mreal);
    let x0 = floor_usize(&h);
    let ratio = Float::with_val(prec, &mreal / &h);
    let lg = ratio.log2();
    let j = if lg <= 0 { 0 } else { ceil_usize(&lg) };
    assert!(m >= x0, "need M >= floor(N^(9/28)) = {x0} (Lean: X0n_le_Mn), got M = {m}");
    let sl_lo = Float::with_val(prec, &s - &l);
    let sl_hi = Float::with_val(prec, &s + &l);
    let lo2 = Float::with_val(prec, &sl_lo * &sl_lo);
    let hi2 = Float::with_val(prec, &sl_hi * &sl_hi);
    let mbar = Float::with_val(prec, &s * &s) + Float::with_val(prec, &l2 * &etavar);
    let pi = Float::with_val(prec, Constant::Pi);
    let gamma = Float::with_val(prec, Constant::Euler);
    Params { n, q, nn, h, l, z, etavar, s, delta, mreal, m, x0, j, lo2, hi2, mbar, pi, gamma }
}

impl Params {
    fn prec(&self) -> u32 {
        self.q.prec
    }

    /// schedS: min(floor(H 2^j), M)
    pub fn shell_hi(&self, j: usize) -> usize {
        let v = (self.h.clone() << (j as u32)).floor().to_integer().unwrap();
        if v > self.m {
            self.m
        } else {
            v.to_usize().unwrap()
        }
    }

    /// F_{e,delta}(xi) = ∫ eta(t) (1+delta t)^e exp(2 pi i xi t) dt, as (re, im).
    fn fs(&self, e: &Float, xi: &Float) -> (Float, Float) {
        let prec = self.prec();
        let tp = Float::with_val(prec, &self.pi * xi) * 2u32;
        let neg1 = Float::with_val(prec, -1);
        let one = Float::with_val(prec, 1);
        self.q.int2(
            |t| {
                let base = Float::with_val(prec, 1u32 + Float::with_val(prec, &self.delta * t));
                let w = bump(t, prec) / &self.z * base.pow(e);
                let x = Float::with_val(prec, &tp * t);
                let (sn, cs) = x.sin_cos(Float::new(prec));
                (Float::with_val(prec, &w * &cs), Float::with_val(prec, &w * &sn))
            },
            &neg1,
            &one,
        )
    }

    /// f(m) = -(K1 Im(e^{i th} F_{3/2}) + K2 Re(e^{i th} F_{1/2})).
    pub fn fdual(&self, m: usize) -> Float {
        let prec = self.prec();
        let sm = Float::with_val(prec, m as u64).sqrt();
        let xi = Float::with_val(prec, &self.l * &sm) * 2u32;
        let th = Float::with_val(prec, &self.pi * &sm) * &self.s * 4u32
            - Float::with_val(prec, &self.pi * 5u32) / 4u32;
        let (sn, cs) = th.sin_cos(Float::new(prec));
        let e32 = Float::with_val(prec, 3u32) / 2u32;
        let e12 = Float::with_val(prec, 1u32) / 2u32;
        let (r32, i32_) = self.fs(&e32, &xi);
        let (r12, i12) = self.fs(&e12, &xi);
        let imag = Float::with_val(prec, &cs * &i32_) + Float::with_val(prec, &sn * &r32);
        let real = Float::with_val(prec, &cs * &r12) - Float::with_val(prec, &sn * &i12);
        let mq = sm.clone().sqrt(); // m^(1/4)
        let sqs = self.s.clone().sqrt();
        let sqrt2 = Float::with_val(prec, 2u32).sqrt();
        let pi2 = Float::with_val(prec, &self.pi * &self.pi);
        let pi3 = Float::with_val(prec, &pi2 * &self.pi);
        let k1 = Float::with_val(prec, 1u32) / (sqrt2.clone() * 2u32 * &pi2)
            / mq.clone().pow(5u32)
            * sqs.clone().pow(3u32);
        let k2 = Float::with_val(prec, 15u32) / (sqrt2 * 64u32 * &pi3) / mq.pow(7u32) * &sqs;
        -(k1 * imag + k2 * real)
    }

    /// P(x) = x^2/2 (ln x + 2 gamma - 3/2) + x/4 - 1/144.
    fn pfun(&self, x: &Float) -> Float {
        let prec = self.prec();
        let inner = x.clone().ln() + Float::with_val(prec, &self.gamma * 2u32)
            - Float::with_val(prec, 3u32) / 2u32;
        Float::with_val(prec, x * x) / 2u32 * inner + Float::with_val(prec, x / 4u32)
            - Float::with_val(prec, 1u32) / 144u32
    }

    fn corr_weight(&self, k: u64) -> Float {
        let prec = self.prec();
        let kk = Float::with_val(prec, k);
        if kk <= self.lo2 || kk >= self.hi2 {
            return Float::with_val(prec, 0);
        }
        let ustar = (kk.clone().sqrt() - &self.s) / &self.l;
        let one = Float::with_val(prec, 1);
        let v = self.q.int1(
            |u| {
                let x = Float::with_val(prec, &self.s + Float::with_val(prec, &self.l * u));
                bump(u, prec) / &self.z * (Float::with_val(prec, &x * &x) - &kk)
            },
            &ustar,
            &one,
        );
        let d = Float::with_val(prec, &self.mbar - &kk);
        let d = if d > 0 { d } else { Float::with_val(prec, 0) };
        d - v
    }

    pub fn hn(&self) -> u64 {
        ceil_u64(&self.h)
    }
    pub fn loc_lo(&self) -> u64 {
        (self.n + 1).saturating_sub(self.hn() + 2)
    }
    pub fn loc_len(&self) -> u64 {
        2 * self.hn() + 5
    }

    /// loc = ∫ eta P(x(u)) du + sum over the window of d(k) corr(k).
    pub fn local_stage(&self) -> Float {
        let prec = self.prec();
        let neg1 = Float::with_val(prec, -1);
        let one = Float::with_val(prec, 1);
        let s1 = self.q.int1(
            |u| {
                let x = Float::with_val(prec, &self.s + Float::with_val(prec, &self.l * u));
                let x2 = Float::with_val(prec, &x * &x);
                bump(u, prec) / &self.z * self.pfun(&x2)
            },
            &neg1,
            &one,
        );
        let lo = self.loc_lo();
        let len = self.loc_len();
        let kfirst = floor_u64(&self.lo2) + 1;
        let klast = ceil_u64(&self.hi2) - 1;
        assert!(
            lo <= kfirst && klast < lo + len,
            "correction window [{lo}, {}) does not cover [{kfirst}, {klast}]",
            lo + len
        );
        let wts: Vec<Float> = (0..len)
            .into_par_iter()
            .map(|i| {
                let k = lo + i;
                if k >= 1 {
                    self.corr_weight(k) * (ndiv(k) as u32)
                } else {
                    Float::with_val(prec, 0)
                }
            })
            .collect();
        let mut acc = Float::with_val(prec, 0);
        for w in &wts {
            acc += w; // fixed order => deterministic
        }
        s1 + acc
    }
}

// ------------------------------------------------------------------ stages (Lean loops)

fn small_stage(f: &[Float], x0: usize, prec: u32) -> Float {
    let mut acc = Float::with_val(prec, 0);
    for a in 1..=isqrt_u64(x0 as u64) as usize {
        for b in a..=(x0 / a) {
            acc += &f[a * b - 1];
        }
    }
    acc
}

fn diag_stage(f: &[Float], m: usize, prec: u32) -> Float {
    let mut acc = Float::with_val(prec, 0);
    for a in 1..=isqrt_u64(m as u64) as usize {
        acc += &f[a * a - 1];
    }
    acc
}

fn block_stage(f: &[Float], p: &Params) -> Float {
    let prec = p.prec();
    let mut acc = Float::with_val(prec, 0);
    for j in 0..p.j {
        let lo = p.shell_hi(j);
        let hi = p.shell_hi(j + 1);
        for a in 1..=isqrt_u64(hi as u64) as usize {
            let rlo = std::cmp::max(a, lo / a + 1); // rowLo
            let rhi = hi / a + 1; // rowHi (exclusive)
            for b in rlo..rhi {
                acc += &f[a * b - 1];
            }
        }
    }
    acc
}

// ------------------------------------------------------------------ driver

pub struct Output {
    pub ahat: Float,
    pub rounded: Integer,
    pub margin: f64,
    pub qerr: f64,
    pub m: usize,
    pub window: (u64, u64),
}

pub fn hoying_ahat(
    n: u64,
    a_par: f64,
    m_override: Option<usize>,
    tol_exp: u32,
    prec_opt: Option<u32>,
    check: bool,
) -> Output {
    let lg = 64 - (n + 2).leading_zeros(); // ~ ceil(log2(n+2))
    let prec = prec_opt.unwrap_or(192 + 4 * lg);
    *QERR.lock().unwrap() = 0.0;
    let p = make_params(n, a_par, m_override, tol_exp, prec);
    if p.delta > 0.5 {
        eprintln!("warning: delta = L/s = {} > 1/2 (Lean oracle hypothesis)", p.delta.to_f64());
    }
    let ftab: Vec<Float> = (1..=p.m).into_par_iter().map(|m| p.fdual(m)).collect();
    let small = small_stage(&ftab, p.x0, prec);
    let blk = block_stage(&ftab, &p);
    let diag = diag_stage(&ftab, p.m, prec);
    let dualsum = (small + &blk) * 2u32 - &diag;
    if check {
        let mut d = vec![0u32; p.m + 1];
        for a in 1..=p.m {
            let mut mm = a;
            while mm <= p.m {
                d[mm] += 1;
                mm += a;
            }
        }
        let mut direct = Float::with_val(prec, 0);
        for mm in 1..=p.m {
            direct += Float::with_val(prec, &ftab[mm - 1] * d[mm]);
        }
        let diff = Float::with_val(prec, &direct - &dualsum).abs();
        assert!(diff < 1e-8, "pair-sum factorization mismatch: {}", diff.to_f64());
    }
    let ahat = dualsum + p.local_stage();
    let r = ahat.clone().round();
    let rounded = r.to_integer().unwrap();
    let margin = Float::with_val(prec, &ahat - &r).abs().to_f64();
    let qerr = *QERR.lock().unwrap();
    Output { ahat, rounded, margin, qerr, m: p.m, window: (p.loc_lo(), p.loc_len()) }
}

/// Adaptive cutoff: start at M0 = max(16*floor(N^(9/28)), 64) and double M until two
/// consecutive runs agree (same rounded value, |dAhat| < 0.05, margin < 0.25) or `max_m`
/// is hit.  Returns (last output, converged?).
/// HEURISTIC: agreement under doubling is evidence, not a bound on the truncation error.
pub fn hoying_ahat_auto(
    n: u64,
    tol_exp: u32,
    prec_opt: Option<u32>,
    check: bool,
    max_m: usize,
    verbose: bool,
) -> (Output, bool) {
    let x0f = ((n + 1) as f64).powf(9.0 / 28.0).floor() as usize;
    let mut m = (16 * x0f).max(64).min(max_m);
    let mut prev: Option<Output> = None;
    loop {
        let out = hoying_ahat(n, 2.0, Some(m), tol_exp, prec_opt, check);
        let mut converged = false;
        if let Some(p) = &prev {
            let prec = out.ahat.prec();
            let dd = Float::with_val(prec, &out.ahat - &p.ahat).abs().to_f64();
            converged = out.rounded == p.rounded && dd < 0.05 && out.margin < 0.25;
            if verbose {
                eprintln!("auto: M={} -> {}  round={} |dAhat|={:.3e} margin={:.3e}", p.m, m, out.rounded, dd, out.margin);
            }
        } else if verbose {
            eprintln!("auto: M={m} round={} margin={:.3e}", out.rounded, out.margin);
        }
        if converged {
            return (out, true);
        }
        if m >= max_m {
            return (out, false);
        }
        prev = Some(out);
        m = (m * 2).min(max_m);
    }
}

fn selftest() {
    for &n in &[100u64, 500, 2000] {
        let want = hoying_sqrt(n);
        for &m in &[200usize, 800, 3200] {
            let r = hoying_ahat(n, 2.0, Some(m), 12, None, true);
            let ok = r.rounded == Integer::from(want);
            println!(
                "n={n} M={m}  exact={want}  round={}  margin={:.3e}  qerr={:.3e}  {}",
                r.rounded,
                r.margin,
                r.qerr,
                if ok { "OK" } else { "MISMATCH" }
            );
        }
    }
}

fn usage() {
    eprintln!(
        "usage: hoying928 --selftest\n       hoying928 --n N [--m M] [--a A] [--tol E] [--prec BITS] [--no-check]\n\
         (default) adaptive M: start at 16*floor(N^(9/28)), double until the result stabilises\n\
         --m        fix the dual cutoff M (disables adaptive mode)\n\
         --max-m    adaptive cap on M (default 4194304)\n\
         --lean-m   use the Lean-model M = ((A+6) ln N)^4 N/(4 H^2) (usually astronomically large)\n\
         --a        accuracy knob A (only used with --lean-m)\n\
         --quiet    suppress per-step adaptive progress\n\
         --tol quadrature self-convergence target 10^-E (default 12)\n\
         --prec working precision in bits (default 192 + 4*log2(n))\n\
         set RAYON_NUM_THREADS to control the thread count"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--selftest") {
        selftest();
        return;
    }
    let get = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
    };
    let n: u64 = match get("--n").and_then(|s| s.parse().ok()) {
        Some(n) => n,
        None => {
            usage();
            std::process::exit(2);
        }
    };
    let m = get("--m").and_then(|s| s.parse::<usize>().ok());
    let a = get("--a").and_then(|s| s.parse::<f64>().ok()).unwrap_or(2.0);
    let tol = get("--tol").and_then(|s| s.parse::<u32>().ok()).unwrap_or(12);
    let prec = get("--prec").and_then(|s| s.parse::<u32>().ok());
    let check = !args.iter().any(|a| a == "--no-check");
    let lean = args.iter().any(|a| a == "--lean-m");
    let quiet = args.iter().any(|a| a == "--quiet");
    let max_m = get("--max-m").and_then(|s| s.parse::<usize>().ok()).unwrap_or(1 << 22);
    let (r, converged) = if m.is_some() || lean {
        (hoying_ahat(n, a, m, tol, prec, check), true)
    } else {
        hoying_ahat_auto(n, tol, prec, check, max_m, !quiet)
    };
    if !converged {
        eprintln!("warning: adaptive M hit --max-m = {max_m} without stabilising; raise --max-m");
    }
    println!("n        = {n}");
    println!("M        = {}", r.m);
    println!("window   = start {}, length {}", r.window.0, r.window.1);
    println!("Ahat     = {}", r.ahat.to_string_radix(10, Some(40)));
    println!("rounded  = {}", r.rounded);
    println!("margin   = {:.6e}   (want well below 0.25)", r.margin);
    println!("qerr     = {:.3e}   (largest quadrature self-convergence difference)", r.qerr);
    if n <= 4_000_000_000_000 {
        let want = hoying_sqrt(n);
        println!(
            "exact    = {want}   (O(sqrt n) formula)   {}",
            if r.rounded == Integer::from(want) { "MATCH" } else { "MISMATCH" }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gl_integrates_x_squared() {
        let prec = 128;
        let r = gl_rule(GL_Q, prec);
        let mut s = Float::with_val(prec, 0);
        for i in 0..r.x.len() {
            s += Float::with_val(prec, &r.w[i] * Float::with_val(prec, &r.x[i] * &r.x[i]));
        }
        let want = Float::with_val(prec, 2u32) / 3u32;
        assert!(Float::with_val(prec, &s - &want).abs() < 1e-30);
    }

    #[test]
    fn ndiv_matches_sieve() {
        let n = 5000usize;
        let mut d = vec![0u64; n + 1];
        for a in 1..=n {
            let mut m = a;
            while m <= n {
                d[m] += 1;
                m += a;
            }
        }
        for k in 1..=n {
            assert_eq!(ndiv(k as u64), d[k], "k = {k}");
        }
        assert_eq!(ndiv(1_000_000_007u64 * 998_244_353u64), 4);
    }

    #[test]
    fn sqrt_formula_matches_brute() {
        for n in 1..=300usize {
            assert_eq!(hoying_sqrt(n as u64), hoying_brute(n), "n = {n}");
        }
    }

    #[test]
    fn ahat_rounds_correctly_n100() {
        let r = hoying_ahat(100, 2.0, Some(800), 12, None, true);
        assert_eq!(r.rounded, Integer::from(21803));
    }
}
