use nn_hull_rs::*;
use std::io::{BufWriter, Write};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 { eprintln!("usage: hullgen N x0 W [max_corners=50000000]"); std::process::exit(2); }
    let n = parse_n(&a[1]); let x0: i64 = a[2].parse().unwrap(); let w: i64 = a[3].parse().unwrap();
    let cap: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(50_000_000);
    match hull(n, x0, w, cap) {
        Ok(h) => { let mut o = BufWriter::new(std::io::stdout().lock());
            for c in h { writeln!(o, "{} {} {}", c.x, c.y, c.r).unwrap(); } }
        Err(e) => { eprintln!("{e}"); std::process::exit(1); }
    }
}
