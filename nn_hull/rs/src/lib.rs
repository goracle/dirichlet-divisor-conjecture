//! Lower convex hull ("hull walk") of the lattice points (x, floor(N/x)+1), x in [x0, x0+w).
pub type I128 = i128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Corner {
    pub x: i64,
    pub y: i64,
    /// N mod x (exact; lets downstream code reconstruct y*x - N = x - r without 128-bit N)
    pub r: i64,
}

/// Hull of the point set over [x0, x0+w). Memory is bounded by `max_corners` (error if exceeded).
pub fn hull(n: I128, x0: i64, w: i64, max_corners: usize) -> Result<Vec<Corner>, String> {
    let mut hx: Vec<i64> = Vec::new();
    let mut hy: Vec<i128> = Vec::new();
    for x in x0..x0 + w {
        let y: i128 = n / x as i128 + 1;
        while hx.len() >= 2 {
            let k = hx.len();
            let cr = (hx[k - 1] - hx[k - 2]) as i128 * (y - hy[k - 2])
                - (hy[k - 1] - hy[k - 2]) * (x - hx[k - 2]) as i128;
            if cr <= 0 { hx.pop(); hy.pop(); } else { break; }
        }
        if hx.len() >= max_corners { return Err(format!("corner cap {max_corners} exceeded at x={x}")); }
        hx.push(x);
        hy.push(y);
    }
    Ok(hx.iter().zip(&hy).map(|(&x, &y)| Corner { x, y: y as i64, r: (n % x as i128) as i64 }).collect())
}

pub fn parse_n(s: &str) -> i128 { s.parse().expect("N must be a decimal integer < 1.7e38") }
