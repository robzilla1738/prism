//! Isolate the effect of column prediction by holding the transformed bytes fixed.
#[allow(dead_code)]
#[path = "../compare.rs"]
mod compare;
use prism_lzx::{read_varint, table};
use std::path::PathBuf;

fn main() {
    let cache = PathBuf::from(std::env::args_os().nth(1).expect("cache directory"));
    println!("file,raw_bytes,header_bytes,column_bytes,lzx6,br5,br11,zstd3,zstd19,zstd22");
    for row in include_str!("manifest.tsv").lines().skip(1) {
        let name = row.split_once('\t').unwrap().0;
        let data = std::fs::read(cache.join(name)).unwrap();
        let frame = table::compress(&data);
        assert!(
            frame.starts_with(&table::MAGIC),
            "{name}: no column payload"
        );
        let mut header = table::MAGIC.len();
        assert_eq!(read_varint(&frame, &mut header).unwrap(), data.len() as u64);
        let columns = prism_lzx::decompress(&frame[header..]).unwrap();
        assert_eq!(table::decompress(&frame, data.len()).unwrap(), data);
        print!(
            "{name},{},{header},{},{}",
            data.len(),
            columns.len(),
            frame.len()
        );
        for (codec, level) in [
            ("br", 5),
            ("br", 11),
            ("zstd", 3),
            ("zstd", 19),
            ("zstd", 22),
        ] {
            let packed = compare::encode(codec, level, &columns);
            let unpacked = compare::decode(codec, &packed, columns.len());
            assert_eq!(unpacked, columns);
            // Charge each hypothetical variant the same version and size prefix.
            print!(",{}", header + packed.len());
        }
        println!();
    }
}
