//! streamcost FILE LEVEL: where the bits go vs ideal models, same parse.
//! S = static entropy per parse block (no table cost), A = adaptive order-0,
//! C = adaptive with a small context. Bytes.
use prism_lzx::seq::*;
struct Ad { c: Vec<u32>, t: Vec<u32>, n: usize, inc: u32 }
impl Ad {
    fn new(ctx: usize, n: usize, inc: u32) -> Ad { Ad { c: vec![1; ctx * n], t: vec![n as u32; ctx], n, inc } }
    fn cost(&mut self, ctx: usize, s: usize) -> f64 {
        let i = ctx * self.n + s;
        let p = self.c[i] as f64 / self.t[ctx] as f64;
        self.c[i] += self.inc; self.t[ctx] += self.inc;
        if self.t[ctx] > 1 << 16 { let mut t = 0; for k in 0..self.n { let v = &mut self.c[ctx * self.n + k]; *v = (*v + 1) / 2; t += *v; } self.t[ctx] = t; }
        -p.log2()
    }
}
fn ent(h: &[u64]) -> f64 { let t: u64 = h.iter().sum(); h.iter().filter(|&&c| c > 0).map(|&c| c as f64 * (t as f64 / c as f64).log2()).sum() }
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let level: i32 = a[2].parse().unwrap();
    let real = prism_lzx::enc::compress(&data, level).len();
    let blocks = prism_lzx::enc::parse_blocks(&data, level);
    let names = ["lit", "cmd", "of", "llx", "mlx"];
    let mut s = [0f64; 5];
    let mut ad: Vec<Ad> = vec![Ad::new(1, 256, 24), Ad::new(1, 256, 24), Ad::new(1, 80, 24), Ad::new(1, 64, 24), Ad::new(1, 80, 24)];
    let mut aa = [0f64; 5];
    let mut cx_cmd = Ad::new(256, 256, 24); let mut cx_of = Ad::new(16, 80, 24); let mut cx_lit = Ad::new(256, 256, 24);
    let mut cc = [0f64; 5];
    let mut lv = [Ad::new(1024,256,24), Ad::new(64*4,256,24), Ad::new(4,256,24), Ad::new(65536,256,24)]; let mut lvc=[0f64;4];
    let mut xb = 0f64;
    let mut reps = [1u32, 4, 8];
    let mut prevcmd = 0usize;
    for (bs, _be, seqs) in &blocks {
        let mut h: Vec<Vec<u64>> = vec![vec![0; 256], vec![0; 256], vec![0; 80], vec![0; 64], vec![0; 80]];
        let mut p = *bs;
        let mut put = |k: usize, sym: usize, ctx: usize, h: &mut Vec<Vec<u64>>, ad: &mut Vec<Ad>, aa: &mut [f64; 5], cc: &mut [f64; 5], cxc: &mut Ad, cxo: &mut Ad, cxl: &mut Ad| {
            h[k][sym] += 1; aa[k] += ad[k].cost(0, sym);
            cc[k] += match k { 0 => cxl.cost(ctx, sym), 1 => cxc.cost(ctx, sym), 2 => cxo.cost(ctx, sym), _ => ad[k].cost(0, sym) * 0.0 + 0.0 };
        };
        for q in seqs {
            for i in 0..q.ll as usize {
                { let x=p+i; let b=data[x] as usize; let p1= if x>0 {data[x-1] as usize} else {0}; let p2= if x>1 {data[x-2] as usize} else {0};
                  lvc[0]+=lv[0].cost((x&3)<<8|p1,b); lvc[1]+=lv[1].cost((x&3)<<6|(p1>>2),b); lvc[2]+=lv[2].cost(x&3,b); lvc[3]+=lv[3].cost(p2<<8|p1,b); }
                let ctx = if p + i > 0 { data[p + i - 1] as usize } else { 0 };
                put(0, data[p + i] as usize, ctx, &mut h, &mut ad, &mut aa, &mut cc, &mut cx_cmd, &mut cx_of, &mut cx_lit);
            }
            p += q.ll as usize;
            if q.ml == 0 { continue; }
            let cs = cmd_sym(q.ll, q.ml) as usize;
            put(1, cs, prevcmd, &mut h, &mut ad, &mut aa, &mut cc, &mut cx_cmd, &mut cx_of, &mut cx_lit);
            prevcmd = cs;
            let lc = ll_class(q.ll); let mc = ml_class(q.ml);
            if lc == CMD_ESC { let (c, eb, _) = ll_code(q.ll); xb += eb as f64; put(3, c as usize, 0, &mut h, &mut ad, &mut aa, &mut cc, &mut cx_cmd, &mut cx_of, &mut cx_lit); cc[3] += 0.0; } else { xb += LL_CLASS[lc as usize].1 as f64; }
            if mc == CMD_ESC { let (c, eb, _) = ml_code(q.ml); xb += eb as f64; put(4, c as usize, 0, &mut h, &mut ad, &mut aa, &mut cc, &mut cx_cmd, &mut cx_of, &mut cx_lit); } else { xb += ML_CLASS[mc as usize].1 as f64; }
            let d = q.dist;
            let oc = if let Some(i) = reps.iter().position(|&r| r == d) {
                let v = reps[i]; for k in (1..=i).rev() { reps[k] = reps[k - 1]; } reps[0] = v; i as u32
            } else { let (c, eb, _) = of_code_dist(d); xb += eb as f64; reps = [d, reps[0], reps[1]]; c };
            put(2, oc as usize, (mc.min(15)) as usize, &mut h, &mut ad, &mut aa, &mut cc, &mut cx_cmd, &mut cx_of, &mut cx_lit);
            p += q.ml as usize;
        }
        for k in 0..5 { s[k] += ent(&h[k]); }
    }
    cc[3] = aa[3]; cc[4] = aa[4];
    println!("{}  real {} B", a[1].rsplit('/').next().unwrap(), real);
    for k in 0..5 { println!("  {:4} static {:9.0}  adaptive {:9.0}  ctx {:9.0}", names[k], s[k] / 8.0, aa[k] / 8.0, cc[k] / 8.0); }
    let st: f64 = s.iter().sum::<f64>() / 8.0; let at: f64 = aa.iter().sum::<f64>() / 8.0; let ct: f64 = cc.iter().sum::<f64>() / 8.0;
    println!("  lit variants pos4*o1 {:.0} pos4*o1hi6 {:.0} pos4 {:.0} o2 {:.0}", lvc[0]/8.0, lvc[1]/8.0, lvc[2]/8.0, lvc[3]/8.0);
    println!("  extra bits {:.0}  | totals static {:.0} adaptive {:.0} ctx {:.0}", xb / 8.0, st + xb / 8.0, at + xb / 8.0, ct + xb / 8.0);
}
