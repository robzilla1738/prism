//! Developer tool: compare DCT-grid coders on real JPEGs.
//! Usage: cargo run --release -p prism-peel --example dct_bench -- FILE.jpg...
use prism_peel::jpeg_peel::{jpeg_component_quant_tables, peel_jpeg_v2_verified};
use prism_vm::dct_adaptive::{dct_adaptive_decode, dct_adaptive_encode};
use prism_vm::dct_spatial::dct_spatial_encode;

fn main() {
    let (mut t_in, mut t_sp, mut t_ad) = (0usize, 0usize, 0usize);
    for path in std::env::args().skip(1) {
        let data = std::fs::read(&path).unwrap();
        let Some(p) = peel_jpeg_v2_verified(&data) else {
            println!("{path}: not peelable");
            continue;
        };
        let (mut sp, mut ad) = (p.recipe.len(), p.recipe.len());
        let qts = jpeg_component_quant_tables(&data).unwrap();
        for (ci, c) in p.components.iter().enumerate() {
            let qt = qts.get(ci).copied().unwrap_or([1u16; 64]);
            let (bw, bh) = (c.blocks_w as usize, c.blocks_h as usize);
            let s = dct_spatial_encode(&c.grid_le, bw, bh).unwrap();
            sp += s.dc_packed.len() + s.eob_packed.len() + s.ac_packed.len() + s.eob_nz_packed.len() + s.extra_bits.len();
            let t = std::time::Instant::now();
            let a = dct_adaptive_encode(&c.grid_le, bw, bh, &qt).unwrap();
            let te = t.elapsed();
            let t = std::time::Instant::now();
            let back = dct_adaptive_decode(&a, bw, bh, &qt, c.grid_le.len()).unwrap();
            let td = t.elapsed();
            assert_eq!(back, c.grid_le);
            if std::env::var_os("V").is_some() {
                println!("  comp {bw}x{bh} spatial={} adaptive={} enc={te:?} dec={td:?}", s.ac_packed.len() + s.dc_packed.len() + s.eob_packed.len() + s.eob_nz_packed.len() + s.extra_bits.len(), a.len());
            }
            ad += a.len();
        }
        println!(
            "{path}: {} B  spatial {} ({:.2}%)  adaptive {} ({:.2}%)",
            data.len(), sp, 100.0 * (1.0 - sp as f64 / data.len() as f64), ad, 100.0 * (1.0 - ad as f64 / data.len() as f64)
        );
        t_in += data.len();
        t_sp += sp;
        t_ad += ad;
    }
    println!(
        "TOTAL {} B  spatial {} ({:.2}%)  adaptive {} ({:.2}%)",
        t_in, t_sp, 100.0 * (1.0 - t_sp as f64 / t_in as f64), t_ad, 100.0 * (1.0 - t_ad as f64 / t_in as f64)
    );
}
