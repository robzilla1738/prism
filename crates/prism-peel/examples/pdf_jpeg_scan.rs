//! Dev tool: report how many bytes of the given PDFs are embedded JPEG images
//! that the JPEG peeler accepts. Usage: `pdf_jpeg_scan FILE...`
fn main() {
    let (mut total, mut found, mut peel) = (0usize, 0usize, 0usize);
    for path in std::env::args().skip(1) {
        let b = std::fs::read(&path).unwrap();
        total += b.len();
        for (s, e) in prism_peel::find_pdf_jpeg_streams(&b) {
            found += e - s;
            if prism_peel::peel_jpeg_v2_verified(&b[s..e]).is_some() {
                peel += e - s;
            }
        }
    }
    println!("pdf bytes {total}, embedded jpeg bytes {found}, peelable {peel}");
}
