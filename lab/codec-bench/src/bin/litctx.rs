//! litctx FILE LEVEL: literal stream cost under adaptive models (ideal
//! arithmetic coding): order 0, order 1 on the previous output byte, order 2,
//! and a simple 50/50 mix of o1 and o2 in the log domain is NOT done; each is
//! reported alone. Also the whole Prism frame size for reference.
struct Ad { c: Vec<u32>, t: Vec<u32>, n: usize }
impl Ad {
    fn new(ctx: usize) -> Ad { Ad { c: vec![1; ctx * 256], t: vec![256; ctx], n: 256 } }
    fn cost(&mut self, ctx: usize, b: u8) -> f64 {
        let i = ctx * self.n + b as usize;
        let p = self.c[i] as f64 / self.t[ctx] as f64;
        self.c[i] += 24; self.t[ctx] += 24;
        if self.t[ctx] > 1 << 16 {
            let mut t = 0;
            for k in 0..256 { let v = &mut self.c[ctx * 256 + k]; *v = (*v + 1) / 2; t += *v; }
            self.t[ctx] = t;
        }
        -p.log2()
    }
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let blocks = prism_lzx::enc::parse_blocks(&data, level);
    let (mut m0, mut m1, mut m2, mut m1b) = (Ad::new(1), Ad::new(256), Ad::new(65536), Ad::new(64));
    let (mut b0, mut b1, mut b2, mut bmix, mut b1b) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let mut n = 0usize;
    let mut lit = |q: usize| {
        let b = data[q];
        let p1 = if q > 0 { data[q - 1] } else { 0 };
        let p2 = if q > 1 { data[q - 2] } else { 0 };
        let x0 = m0.cost(0, b);
        let x1 = m1.cost(p1 as usize, b);
        let x2 = m2.cost(((p2 as usize) << 8) | p1 as usize, b);
        let x1b = m1b.cost((p1 >> 2) as usize, b);
        b0 += x0; b1 += x1; b2 += x2; b1b += x1b; bmix += x0.min(x1).min(x2);
        n += 1;
    };
    for (bs, be, seqs) in &blocks {
        let mut p = *bs;
        for s in seqs {
            for q in p..p + s.ll as usize { lit(q); }
            p += (s.ll + s.ml) as usize;
        }
        for q in p..*be { lit(q); }
    }
    let kb = |b: f64| b / 8.0 / 1000.0;
    let c = prism_lzx::compress(&data, level);
    println!("{} L{} frame {} KB, {} literals", a[1], level, c.len() / 1000, n);
    println!("adaptive o0 {:.1} KB  o1 {:.1} KB  o1/64ctx {:.1} KB  o2 {:.1} KB  (oracle min of three {:.1} KB)", kb(b0), kb(b1), kb(b1b), kb(b2), kb(bmix));
}
