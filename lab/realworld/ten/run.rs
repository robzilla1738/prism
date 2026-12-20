//! Reuse the web benchmark's one-shot APIs and the original conformance fixture.
#[allow(dead_code)]
#[path = "../compare.rs"]
mod native;
include!(env!("FIXTURE"));

use std::fs;
use std::io::Write;
use std::process::Command;
use std::time::Instant;

fn run(mut command: Command) -> u128 {
    let start = Instant::now();
    let result = command.output().unwrap();
    let ns = start.elapsed().as_nanos();
    assert!(
        result.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    ns
}

fn cli(codec: &str, round: usize, data: &[u8]) -> (usize, u128, u128) {
    let packed = format!("{codec}-{round}.bin");
    let restored = format!("{codec}-{round}.out");
    let (tool, encode, decode) = match codec {
        "br11" => (
            "brotli",
            vec!["-q", "11", "-w", "24", "-o", &packed, "data.jsonl"],
            vec!["-d", "-o", &restored, &packed],
        ),
        "zstd3" | "zstd19" => (
            "zstd",
            vec![
                "--single-thread",
                if codec == "zstd3" { "-3" } else { "-19" },
                "-o",
                &packed,
                "data.jsonl",
            ],
            vec!["-d", "-o", &restored, &packed],
        ),
        profile => (
            "release/prism",
            vec!["pack", "data.jsonl", &packed, "--profile", profile],
            vec!["cat", &packed, "data.jsonl", "-o", &restored],
        ),
    };
    let mut enc = Command::new(tool);
    enc.args(encode);
    let mut dec = Command::new(tool);
    dec.args(decode);
    let en = run(enc);
    let de = run(dec);
    assert!(fs::read(restored).unwrap() == data);
    (fs::metadata(packed).unwrap().len() as usize, en, de)
}

fn memory(spec: &str, data: &[u8]) -> (usize, u128, u128) {
    let (codec, level) = spec.split_once(':').unwrap();
    let level = level.parse().unwrap();
    let start = Instant::now();
    let frame = if codec == "lift" {
        prism_lift::encode_lifted_frame(data, level as usize).unwrap()
    } else {
        native::encode(codec, level, data)
    };
    let enc = start.elapsed().as_nanos();
    let start = Instant::now();
    let restored = if codec == "lift" {
        prism_vm::execute_cluster_frame(&frame).unwrap()
    } else {
        native::decode(codec, &frame, data.len())
    };
    let dec = start.elapsed().as_nanos();
    assert!(restored == data);
    (frame.len(), enc, dec)
}

fn measure(
    name: &str,
    data: &[u8],
    mut specs: Vec<&str>,
    bench: impl Fn(&str, usize, &[u8]) -> (usize, u128, u128),
) {
    let mut csv = fs::File::create(format!("{name}.csv")).unwrap();
    writeln!(
        csv,
        "round,codec,input_bytes,output_bytes,encode_ns,decode_ns"
    )
    .unwrap();
    for round in 0..=3 {
        for &spec in &specs {
            let (size, enc, dec) = bench(spec, round, data);
            writeln!(csv, "{round},{spec},{},{size},{enc},{dec}", data.len()).unwrap();
        }
        specs.rotate_left(1);
    }
}

fn main() {
    let data = fixture();
    fs::write("data.jsonl", &data).unwrap();
    let memory_run = |name: &str, data: &[u8]| {
        let mut specs = vec!["lift:32", "br:11", "zstd:19", "zstd:3", "lzx:22"];
        if prism_lift::encode_lifted_frame(data, 32).is_none() {
            assert_ne!(name, "memory");
            eprintln!("{name}: lift declined this input");
            specs.remove(0);
        }
        measure(name, data, specs, |spec, _, bytes| memory(spec, bytes));
    };
    memory_run("memory", &data);
    measure(
        "cli",
        &data,
        vec!["fast", "balanced", "dense", "br11", "zstd19", "zstd3"],
        cli,
    );
    for dir in std::env::args().skip(1) {
        for name in ["twitter", "citm_catalog"] {
            let json = fs::read(format!("{dir}/{name}.json")).unwrap();
            memory_run(name, &json);
        }
    }
}
