//! Any byte string handed to the cluster-frame VM must decode or fail cleanly.
#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = prism_vm::execute_cluster_frame(data);
});
