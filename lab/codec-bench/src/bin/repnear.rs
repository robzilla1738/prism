//! repnear FILE LEVEL: how many new offsets lie within +-3 of one of the
//! last four distances, and the bits their codes spend now.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let blocks = prism_lzx::enc::parse_blocks(&data, level);
    let mut reps = [1u32, 4, 8, 16];
    let (mut n, mut near, mut rep3, mut bits) = (0usize, 0usize, 0usize, 0f64);
    for (_, _, seqs) in &blocks {
        for s in seqs {
            let d = s.dist;
            if let Some(i) = reps[..3].iter().position(|&r| r == d) {
                let r = reps.remove_at(i); let _ = r;
                continue;
            }
            n += 1;
            if d == reps[3] { rep3 += 1; }
            else if reps[..2].iter().any(|&r| (r as i64 - d as i64).abs() <= 3) {
                near += 1;
                bits += (32 - d.leading_zeros()) as f64;
            }
            reps = [d, reps[0], reps[1], reps[2]];
        }
    }
    println!("{}: new offsets {}  4th-rep {} ({:.1}%)  within 3 of rep0/rep1 {} ({:.1}%), ~{:.1} KB of offset bits", a[1], n, rep3, rep3 as f64 * 100.0 / n as f64, near, near as f64 * 100.0 / n as f64, bits / 8000.0);
}
trait RemoveAt { fn remove_at(&mut self, i: usize) -> u32; }
impl RemoveAt for [u32; 4] {
    fn remove_at(&mut self, i: usize) -> u32 {
        let d = self[i];
        for k in (1..=i).rev() { self[k] = self[k - 1]; }
        self[0] = d;
        d
    }
}
