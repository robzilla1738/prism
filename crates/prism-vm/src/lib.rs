#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod archive_reader;
pub mod dct_adaptive;
pub mod dct_spatial;
pub mod deflate_replay;
pub mod jpeg_replay;
pub mod lz;
pub mod rans;
pub mod stitch;
pub mod transforms;

use alloc::vec::Vec;
use prism_isa::{DagNode, DagRecipe, InputRef, IsaError, Opcode};

use crate::dct_adaptive::{dct_adaptive_decode, dct_adaptive_encode};
use crate::dct_spatial::{dct_spatial_decode, dct_spatial_encode};
use crate::deflate_replay::replay_deflate_decode;
use crate::lz::{
    field_lz_decode, field_lz_decode_v2, field_lz_decode_v2_truectx, field_lz_encode,
    field_lz_encode_v2_fast, field_lz_encode_v2_optimal, pack_truectx_lz_literals,
};
use crate::rans::{
    context_rans_decode, context_rans_encode, rans_decode_4x, rans_encode_4x,
    CTX_MODE_HI4, CTX_MODE_LEX16, CTX_MODE_MAG16,
};
use crate::stitch::stitch_mask_decode;
use crate::transforms::{
    bcj_arm64_decode, bcj_x86_decode, bitpack_decode, delta_decode, dict_gather_decode,
    float_plane_decode, paeth2d_decode, rle_zero_decode, transpose_decode, xor_prev_decode,
    ycocg8_decode, zigzag_buf_decode,
};

/// Execute a self-describing Prism cluster frame (`[DagRecipe header][raw payload slices]`),
/// enforcing `<5 µs` zero-trust acyclic and working-set verification before decoding.
pub fn execute_cluster_frame(frame: &[u8]) -> Result<Vec<u8>, IsaError> {
    if frame.starts_with(b"PZS\x07") || frame.starts_with(b"PZX1") || frame.starts_with(b"CMX1") {
        return Err(IsaError::CorruptStream(
            "PZS v7/PZX1/CMX1 cluster frame requires prism-archive decoder",
        ));
    }
    let mut cur = 0usize;
    let recipe = DagRecipe::decode(frame, &mut cur)?;
    let payload = &frame[cur..];
    recipe.verify(payload.len())?;
    execute_dag(&recipe, payload)
}

#[inline]
fn resolve_input<'a>(inp: InputRef, payload: &'a [u8], outs: &'a [Vec<u8>]) -> &'a [u8] {
    match inp {
        InputRef::RawSlice { offset, len } => {
            let s = offset as usize;
            &payload[s..s + (len as usize)]
        }
        InputRef::Node(idx) => &outs[idx as usize],
    }
}

/// Universal 21-Opcode Acyclic Dataflow VM (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).
pub fn execute_dag(recipe: &DagRecipe, payload: &[u8]) -> Result<Vec<u8>, IsaError> {
    recipe.verify(payload.len())?;
    let mut outputs: Vec<Vec<u8>> = Vec::with_capacity(recipe.nodes.len());

    for node in &recipe.nodes {
        let out_len = node.out_len as usize;
        let result = match node.op {
            Opcode::Identity => {
                if node.inputs.len() != 1 {
                    return Err(IsaError::CorruptStream("Identity expects 1 input"));
                }
                let src = resolve_input(node.inputs[0], payload, &outputs);
                if src.len() != out_len {
                    return Err(IsaError::CorruptStream("Identity out_len mismatch"));
                }
                src.to_vec()
            }
            Opcode::Rans4x8 => {
                if node.inputs.len() != 1 {
                    return Err(IsaError::CorruptStream("Rans4x8 expects 1 input"));
                }
                let src = resolve_input(node.inputs[0], payload, &outputs);
                rans_decode_4x(src, out_len)?
            }
            Opcode::FieldLz => {
                let mode = node.params.first().copied().unwrap_or(0);
                if mode == 0 {
                    if node.inputs.len() != 4 {
                        return Err(IsaError::CorruptStream("FieldLz v1 expects 4 inputs"));
                    }
                    let lits = resolve_input(node.inputs[0], payload, &outputs);
                    let toks = resolve_input(node.inputs[1], payload, &outputs);
                    let exts = resolve_input(node.inputs[2], payload, &outputs);
                    let offs = resolve_input(node.inputs[3], payload, &outputs);
                    field_lz_decode(lits, toks, exts, offs, out_len)?
                } else if mode == 1 {
                    if node.inputs.len() != 5 {
                        return Err(IsaError::CorruptStream("FieldLz v2 expects 5 inputs"));
                    }
                    let lits = resolve_input(node.inputs[0], payload, &outputs);
                    let toks = resolve_input(node.inputs[1], payload, &outputs);
                    let exts = resolve_input(node.inputs[2], payload, &outputs);
                    let dslots = resolve_input(node.inputs[3], payload, &outputs);
                    let dbits = resolve_input(node.inputs[4], payload, &outputs);
                    field_lz_decode_v2(lits, toks, exts, dslots, dbits, out_len)?
                } else if mode == 2 {
                    if node.inputs.len() != 5 || node.params.len() < 2 {
                        return Err(IsaError::CorruptStream("FieldLz mode 2 expects 5 inputs and ctx_mode"));
                    }
                    let lits_packed = resolve_input(node.inputs[0], payload, &outputs);
                    let toks = resolve_input(node.inputs[1], payload, &outputs);
                    let exts = resolve_input(node.inputs[2], payload, &outputs);
                    let dslots = resolve_input(node.inputs[3], payload, &outputs);
                    let dbits = resolve_input(node.inputs[4], payload, &outputs);
                    field_lz_decode_v2_truectx(lits_packed, node.params[1], toks, exts, dslots, dbits, out_len)?
                } else {
                    return Err(IsaError::CorruptStream("unknown FieldLz mode"));
                }
            }
            Opcode::Transpose => {
                if node.inputs.len() != 1 || node.params.len() < 2 {
                    return Err(IsaError::CorruptStream("Transpose bad args"));
                }
                let stride = u16::from_le_bytes([node.params[0], node.params[1]]) as usize;
                let src = resolve_input(node.inputs[0], payload, &outputs);
                if src.len() != out_len {
                    return Err(IsaError::CorruptStream("Transpose length mismatch"));
                }
                transpose_decode(src, stride)
            }
            Opcode::FloatPlane => {
                if node.inputs.len() != 1 || node.params.is_empty() {
                    return Err(IsaError::CorruptStream("FloatPlane bad args"));
                }
                let src = resolve_input(node.inputs[0], payload, &outputs);
                float_plane_decode(src, node.params[0], out_len)?
            }
            Opcode::Delta => {
                if node.inputs.len() != 1 || node.params.len() < 2 {
                    return Err(IsaError::CorruptStream("Delta bad args"));
                }
                let src = resolve_input(node.inputs[0], payload, &outputs);
                if src.len() != out_len {
                    return Err(IsaError::CorruptStream("Delta length mismatch"));
                }
                delta_decode(src, node.params[0], node.params[1] as usize)
            }
            Opcode::ZigZag => {
                if node.inputs.len() != 1 || node.params.is_empty() {
                    return Err(IsaError::CorruptStream("ZigZag bad args"));
                }
                let src = resolve_input(node.inputs[0], payload, &outputs);
                if src.len() != out_len {
                    return Err(IsaError::CorruptStream("ZigZag length mismatch"));
                }
                zigzag_buf_decode(src, node.params[0])
            }
            Opcode::XorPrev => {
                if node.inputs.len() != 1 || node.params.is_empty() {
                    return Err(IsaError::CorruptStream("XorPrev bad args"));
                }
                let src = resolve_input(node.inputs[0], payload, &outputs);
                if src.len() != out_len {
                    return Err(IsaError::CorruptStream("XorPrev length mismatch"));
                }
                xor_prev_decode(src, node.params[0] as usize)
            }
            Opcode::RleZero => {
                if node.inputs.len() != 1 {
                    return Err(IsaError::CorruptStream("RleZero expects 1 input"));
                }
                let src = resolve_input(node.inputs[0], payload, &outputs);
                rle_zero_decode(src, out_len)?
            }
            Opcode::Bitpack => {
                if node.inputs.len() != 1 || node.params.is_empty() {
                    return Err(IsaError::CorruptStream("Bitpack bad args"));
                }
                let src = resolve_input(node.inputs[0], payload, &outputs);
                bitpack_decode(src, node.params[0], out_len)?
            }
            Opcode::DictGather => {
                if node.inputs.len() != 2 {
                    return Err(IsaError::CorruptStream("DictGather expects 2 inputs"));
                }
                let dict = resolve_input(node.inputs[0], payload, &outputs);
                let idxs = resolve_input(node.inputs[1], payload, &outputs);
                dict_gather_decode(dict, idxs, out_len)?
            }
            Opcode::SplitJoin => {
                let mut joined = Vec::with_capacity(out_len);
                for &inp in &node.inputs {
                    joined.extend_from_slice(resolve_input(inp, payload, &outputs));
                }
                if joined.len() != out_len {
                    return Err(IsaError::CorruptStream("SplitJoin length mismatch"));
                }
                joined
            }
            Opcode::StitchMask => {
                if node.inputs.len() != 7 {
                    return Err(IsaError::CorruptStream("StitchMask expects 7 inputs"));
                }
                stitch_mask_decode(
                    resolve_input(node.inputs[0], payload, &outputs),
                    resolve_input(node.inputs[1], payload, &outputs),
                    resolve_input(node.inputs[2], payload, &outputs),
                    resolve_input(node.inputs[3], payload, &outputs),
                    resolve_input(node.inputs[4], payload, &outputs),
                    resolve_input(node.inputs[5], payload, &outputs),
                    resolve_input(node.inputs[6], payload, &outputs),
                    out_len,
                )?
            }
            Opcode::Paeth2D => {
                if node.inputs.len() != 2 || node.params.len() < 6 {
                    return Err(IsaError::CorruptStream("Paeth2D bad args"));
                }
                let bpp = node.params[0] as usize;
                let stride = u32::from_le_bytes([
                    node.params[1],
                    node.params[2],
                    node.params[3],
                    node.params[4],
                ]) as usize;
                let emit_prefix = node.params[5] != 0;
                let filters = resolve_input(node.inputs[0], payload, &outputs);
                let pixels = resolve_input(node.inputs[1], payload, &outputs);
                let res = paeth2d_decode(filters, pixels, bpp, stride, emit_prefix)?;
                if res.len() != out_len {
                    return Err(IsaError::CorruptStream("Paeth2D out_len mismatch"));
                }
                res
            }
            Opcode::YCoCgR => {
                if node.inputs.len() != 1 || node.params.is_empty() {
                    return Err(IsaError::CorruptStream("YCoCgR bad args"));
                }
                let src = resolve_input(node.inputs[0], payload, &outputs);
                if src.len() != out_len {
                    return Err(IsaError::CorruptStream("YCoCgR length mismatch"));
                }
                ycocg8_decode(src, node.params[0] as usize)
            }
            Opcode::BcjX86 => {
                if node.inputs.len() != 1 {
                    return Err(IsaError::CorruptStream("BcjX86 expects 1 input"));
                }
                let src = resolve_input(node.inputs[0], payload, &outputs);
                if src.len() != out_len {
                    return Err(IsaError::CorruptStream("BcjX86 length mismatch"));
                }
                bcj_x86_decode(src)
            }
            Opcode::BcjArm64 => {
                if node.inputs.len() != 1 {
                    return Err(IsaError::CorruptStream("BcjArm64 expects 1 input"));
                }
                let src = resolve_input(node.inputs[0], payload, &outputs);
                if src.len() != out_len {
                    return Err(IsaError::CorruptStream("BcjArm64 length mismatch"));
                }
                bcj_arm64_decode(src)
            }
            Opcode::ReplayDeflate => {
                if node.inputs.len() != 2 {
                    return Err(IsaError::CorruptStream("ReplayDeflate expects 2 inputs"));
                }
                let plain = resolve_input(node.inputs[0], payload, &outputs);
                let rec = resolve_input(node.inputs[1], payload, &outputs);
                replay_deflate_decode(plain, rec, out_len)?
            }
            Opcode::ContextRans => {
                if node.inputs.len() != 1 {
                    return Err(IsaError::CorruptStream("ContextRans expects 1 input"));
                }
                let mode = node.params.first().copied().unwrap_or(0);
                let src = resolve_input(node.inputs[0], payload, &outputs);
                context_rans_decode(src, mode, out_len)?
            }
            Opcode::DctSpatial => {
                if node.inputs.len() != 5 || node.params.len() < 4 {
                    return Err(IsaError::CorruptStream("DctSpatial expects 5 inputs and 4 param bytes"));
                }
                let bw = u16::from_le_bytes([node.params[0], node.params[1]]) as usize;
                let bh = u16::from_le_bytes([node.params[2], node.params[3]]) as usize;
                dct_spatial_decode(
                    resolve_input(node.inputs[0], payload, &outputs),
                    resolve_input(node.inputs[1], payload, &outputs),
                    resolve_input(node.inputs[2], payload, &outputs),
                    resolve_input(node.inputs[3], payload, &outputs),
                    resolve_input(node.inputs[4], payload, &outputs),
                    bw,
                    bh,
                    out_len,
                )?
            }
            Opcode::DctAdaptive => {
                if node.inputs.len() != 1 || node.params.len() != 132 {
                    return Err(IsaError::CorruptStream("DctAdaptive expects 1 input and 132 param bytes"));
                }
                let bw = u16::from_le_bytes([node.params[0], node.params[1]]) as usize;
                let bh = u16::from_le_bytes([node.params[2], node.params[3]]) as usize;
                let mut quant = [0u16; 64];
                for (k, q) in quant.iter_mut().enumerate() {
                    *q = u16::from_le_bytes([node.params[4 + 2 * k], node.params[5 + 2 * k]]);
                }
                dct_adaptive_decode(resolve_input(node.inputs[0], payload, &outputs), bw, bh, &quant, out_len)?
            }
        };
        outputs.push(result);
    }

    Ok(outputs.pop().unwrap_or_default())
}

pub struct FrameBuilder {
    pub nodes: Vec<DagNode>,
    pub payload: Vec<u8>,
}

impl Default for FrameBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameBuilder {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            payload: Vec::new(),
        }
    }

    pub fn add_raw_slice(&mut self, bytes: &[u8]) -> InputRef {
        let offset = self.payload.len() as u32;
        let len = bytes.len() as u32;
        self.payload.extend_from_slice(bytes);
        InputRef::RawSlice { offset, len }
    }

    pub fn add_node(
        &mut self,
        op: Opcode,
        out_len: usize,
        params: Vec<u8>,
        inputs: Vec<InputRef>,
    ) -> InputRef {
        let idx = self.nodes.len() as u8;
        self.nodes.push(DagNode {
            op,
            out_len: out_len as u32,
            params,
            inputs,
        });
        InputRef::Node(idx)
    }

    pub fn add_rans_leaf(&mut self, raw: &[u8]) -> InputRef {
        let comp = rans_encode_4x(raw);
        let slice = self.add_raw_slice(&comp);
        self.add_node(Opcode::Rans4x8, raw.len(), Vec::new(), alloc::vec![slice])
    }

    /// Selects the strictly smallest leaf coder between Order-0 `Rans4x8` and Order-1 `ContextRans(ctx_mode)`.
    pub fn add_smart_entropy_leaf(&mut self, raw: &[u8], ctx_mode: u8, allow_ctx: bool) -> InputRef {
        let c0 = rans_encode_4x(raw);
        if allow_ctx && raw.len() >= 1024 {
            let c1 = context_rans_encode(raw, ctx_mode);
            if c1.len() + 6 < c0.len() {
                let s = self.add_raw_slice(&c1);
                return self.add_node(
                    Opcode::ContextRans,
                    raw.len(),
                    alloc::vec![ctx_mode],
                    alloc::vec![s],
                );
            }
        }
        let s = self.add_raw_slice(&c0);
        self.add_node(Opcode::Rans4x8, raw.len(), Vec::new(), alloc::vec![s])
    }

    /// Builds a Prism v1.0 `FieldLz` subgraph (automatically using Mode 1 log2-distance + Order-1 `ContextRans`
    /// when `chain_limit >= 16`, or fast direct-mapped Mode 1 when `chain_limit < 16`).
    pub fn add_lz_rans_subgraph(&mut self, raw: &[u8], chain_limit: usize) -> InputRef {
        self.add_lz_subgraph_with_ctx(raw, chain_limit, CTX_MODE_LEX16)
    }

    pub fn add_lz_mag_subgraph(&mut self, raw: &[u8], chain_limit: usize) -> InputRef {
        self.add_lz_subgraph_with_ctx(raw, chain_limit, CTX_MODE_MAG16)
    }

    pub fn add_lz_subgraph_with_ctx(&mut self, raw: &[u8], chain_limit: usize, ctx_mode: u8) -> InputRef {
        self.add_lz_subgraph_inner(raw, chain_limit, ctx_mode, true)
    }

    fn best_entropy_bytes(
        raw: &[u8],
        c0: Vec<u8>,
        allow_ctx: bool,
        try_all_modes: bool,
        preferred_mode: u8,
        min_ctx_len: usize,
    ) -> (Opcode, Vec<u8>, Vec<u8>) {
        let mut best_op = Opcode::Rans4x8;
        let mut best_params = Vec::new();
        let mut best_bytes = c0;
        if allow_ctx && raw.len() >= min_ctx_len {
            let modes: &[u8] = if try_all_modes {
                &[CTX_MODE_HI4, CTX_MODE_LEX16, CTX_MODE_MAG16]
            } else {
                &[preferred_mode]
            };
            for &m in modes {
                let cm = context_rans_encode(raw, m);
                if cm.len() + 6 < best_bytes.len() {
                    best_op = Opcode::ContextRans;
                    best_params = alloc::vec![m];
                    best_bytes = cm;
                }
            }
        }
        (best_op, best_params, best_bytes)
    }

    fn encode_stream_leaf_or_lz(
        &mut self,
        stream: &[u8],
        precomputed_entropy: (Opcode, Vec<u8>, Vec<u8>),
        allow_nested_lz: bool,
        nested_chain: usize,
        ctx_mode: u8,
    ) -> InputRef {
        // Reserve ample room below MAX_DAG_NODES (64) for enclosing graphs such as StitchMask.
        if allow_nested_lz && stream.len() >= 1024 && self.nodes.len() < 12 {
            let mut sub = FrameBuilder::new();
            sub.add_lz_subgraph_inner(stream, nested_chain, ctx_mode, false);
            let sub_overhead = sub.nodes.len() * 6 + sub.payload.len();
            let ent_cost = precomputed_entropy.2.len() + 6;
            if sub_overhead + 24 < ent_cost && self.nodes.len() + sub.nodes.len() <= 24 {
                let node_base = self.nodes.len() as u8;
                let pay_base = self.payload.len() as u32;
                self.payload.extend_from_slice(&sub.payload);
                for mut nd in sub.nodes {
                    for inp in &mut nd.inputs {
                        match inp {
                            InputRef::RawSlice { offset, .. } => *offset += pay_base,
                            InputRef::Node(idx) => *idx += node_base,
                        }
                    }
                    self.nodes.push(nd);
                }
                return InputRef::Node((self.nodes.len() - 1) as u8);
            }
        }
        let (op, params, bytes) = precomputed_entropy;
        self.add_field_input(stream, op, params, bytes)
    }

    fn add_field_input(&mut self, stream: &[u8], op: Opcode, params: Vec<u8>, bytes: Vec<u8>) -> InputRef {
        // A FieldLz input can reference the payload directly. An entropy
        // node that doesn't shrink it only adds a header and a decode pass.
        if bytes.len() >= stream.len() {
            return self.add_raw_slice(stream);
        }
        let s = self.add_raw_slice(&bytes);
        self.add_node(op, stream.len(), params, alloc::vec![s])
    }

    fn add_lz_subgraph_inner(
        &mut self,
        raw: &[u8],
        chain_limit: usize,
        ctx_mode: u8,
        allow_nested: bool,
    ) -> InputRef {
        if raw.len() < 64 {
            return self.add_rans_leaf(raw);
        }

        let allow_ctx = chain_limit >= 16;
        let looks_incompressible = if raw.len() >= 65536 {
            let mid = (raw.len() - 8192) / 2;
            let probe = field_lz_encode_v2_fast(&raw[mid..mid + 8192]);
            probe.literals.len() > 8064 && probe.tokens.len() < 16
        } else {
            false
        };
        let try_all_ctx = allow_nested && chain_limit >= 32 && !looks_incompressible;
        let use_dp = chain_limit >= 80 && !looks_incompressible;

        let lz2 = if chain_limit <= 12 || looks_incompressible {
            field_lz_encode_v2_fast(raw)
        } else {
            field_lz_encode_v2_optimal(raw, chain_limit, use_dp)
        };

        let c_lit0 = rans_encode_4x(&lz2.literals);
        let (lit_op, lit_params, c_lit) = Self::best_entropy_bytes(
            &lz2.literals,
            c_lit0,
            allow_ctx && !looks_incompressible,
            try_all_ctx,
            ctx_mode,
            1024,
        );

        let c_tok0 = rans_encode_4x(&lz2.tokens);
        let tok_ent = Self::best_entropy_bytes(
            &lz2.tokens,
            c_tok0,
            allow_ctx && !looks_incompressible,
            false,
            CTX_MODE_HI4,
            1024,
        );

        let c_ext0 = rans_encode_4x(&lz2.extras);
        let ext_ent = Self::best_entropy_bytes(
            &lz2.extras,
            c_ext0,
            allow_ctx && !looks_incompressible,
            try_all_ctx,
            CTX_MODE_HI4,
            1024,
        );

        let c_dsl0 = rans_encode_4x(&lz2.dist_slots);
        let dsl_ent = Self::best_entropy_bytes(
            &lz2.dist_slots,
            c_dsl0,
            allow_ctx && !looks_incompressible,
            false,
            CTX_MODE_HI4,
            1024,
        );

        let c_dbi = rans_encode_4x(&lz2.dist_extra_bits);
        let mut best_lz_total =
            c_lit.len() + tok_ent.2.len() + ext_ent.2.len() + dsl_ent.2.len() + c_dbi.len() + 32;

        // Also compare against pure entropy leaf (skip ContextRans when LZ already beat raw rANS by >2x)
        let pure0 = rans_encode_4x(raw);
        let (pure_op, pure_params, pure_best) = if allow_ctx && raw.len() >= 1024 && pure0.len() < best_lz_total.saturating_mul(2) {
            Self::best_entropy_bytes(raw, pure0, true, false, ctx_mode, 1024)
        } else {
            (Opcode::Rans4x8, Vec::new(), pure0)
        };

        // Compare legacy v1 FieldLz only on small/medium buffers where 4-input header is 8B lighter
        if raw.len() <= 32768 && chain_limit >= 24 {
            let lz1 = field_lz_encode(raw, chain_limit.min(64));
            let v1_lit = rans_encode_4x(&lz1.literals);
            let v1_tok = rans_encode_4x(&lz1.tokens);
            let v1_ext = rans_encode_4x(&lz1.extras);
            let v1_off = rans_encode_4x(&lz1.offsets);
            let v1_tot = v1_lit.len() + v1_tok.len() + v1_ext.len() + v1_off.len() + 24;
            if v1_tot < best_lz_total && v1_tot < pure_best.len() {
                let n0 = self.add_field_input(&lz1.literals, Opcode::Rans4x8, Vec::new(), v1_lit);
                let n1 = self.add_field_input(&lz1.tokens, Opcode::Rans4x8, Vec::new(), v1_tok);
                let n2 = self.add_field_input(&lz1.extras, Opcode::Rans4x8, Vec::new(), v1_ext);
                let n3 = self.add_field_input(&lz1.offsets, Opcode::Rans4x8, Vec::new(), v1_off);
                return self.add_node(Opcode::FieldLz, raw.len(), Vec::new(), alloc::vec![n0, n1, n2, n3]);
            }
        } else {
            let _ = &mut best_lz_total;
        }

        if pure_best.len() <= best_lz_total {
            let s = self.add_raw_slice(&pure_best);
            return self.add_node(pure_op, raw.len(), pure_params, alloc::vec![s]);
        }

        let mut best_truectx: Option<(u8, Vec<u8>)> = None;
        if allow_ctx && lz2.literals.len() >= 1024 {
            let tc_modes: &[u8] = if try_all_ctx {
                &[CTX_MODE_HI4, CTX_MODE_LEX16, CTX_MODE_MAG16]
            } else {
                &[ctx_mode]
            };
            let mut best_tc_len = c_lit.len().saturating_sub(4);
            for &m in tc_modes {
                let tc = pack_truectx_lz_literals(raw, &lz2.tokens, &lz2.extras, m);
                if tc.len() < best_tc_len {
                    best_tc_len = tc.len();
                    best_truectx = Some((m, tc));
                }
            }
        }

        let nested_ok = allow_nested && !looks_incompressible && chain_limit >= 32;
        let nested_chain = chain_limit.min(32);

        let n_tok = self.encode_stream_leaf_or_lz(&lz2.tokens, tok_ent, nested_ok, nested_chain, CTX_MODE_HI4);
        let n_ext = self.encode_stream_leaf_or_lz(&lz2.extras, ext_ent, nested_ok, nested_chain, CTX_MODE_HI4);
        let n_dsl = self.encode_stream_leaf_or_lz(&lz2.dist_slots, dsl_ent, nested_ok, nested_chain, CTX_MODE_HI4);
        let n_dbi = self.add_field_input(&lz2.dist_extra_bits, Opcode::Rans4x8, Vec::new(), c_dbi);

        if let Some((tc_mode, tc)) = best_truectx {
            let s_tc = self.add_raw_slice(&tc);
            self.add_node(
                Opcode::FieldLz,
                raw.len(),
                alloc::vec![2, tc_mode],
                alloc::vec![s_tc, n_tok, n_ext, n_dsl, n_dbi],
            )
        } else {
            let n_lit = self.encode_stream_leaf_or_lz(
                &lz2.literals,
                (lit_op, lit_params, c_lit),
                nested_ok,
                nested_chain,
                ctx_mode,
            );
            self.add_node(
                Opcode::FieldLz,
                raw.len(),
                alloc::vec![1],
                alloc::vec![n_lit, n_tok, n_ext, n_dsl, n_dbi],
            )
        }
    }

    pub fn add_dct_spatial_subgraph(
        &mut self,
        grid_le: &[u8],
        blocks_w: u16,
        blocks_h: u16,
    ) -> Option<InputRef> {
        let packed = dct_spatial_encode(grid_le, blocks_w as usize, blocks_h as usize)?;
        let s0 = self.add_raw_slice(&packed.dc_packed);
        let s1 = self.add_raw_slice(&packed.eob_packed);
        let s2 = self.add_raw_slice(&packed.ac_packed);
        let s3 = self.add_raw_slice(&packed.eob_nz_packed);
        let n4 = self.add_rans_leaf(&packed.extra_bits);

        let mut params = alloc::vec![0u8; 4];
        params[0..2].copy_from_slice(&blocks_w.to_le_bytes());
        params[2..4].copy_from_slice(&blocks_h.to_le_bytes());
        Some(self.add_node(
            Opcode::DctSpatial,
            grid_le.len(),
            params,
            alloc::vec![s0, s1, s2, s3, n4],
        ))
    }

    /// `DctAdaptive` (`0x14`) node over one component grid band. Returns
    /// `None` if the grid cannot be coded (bad size).
    pub fn add_dct_adaptive_subgraph(
        &mut self,
        grid_le: &[u8],
        blocks_w: u16,
        blocks_h: u16,
        quant: &[u16; 64],
    ) -> Option<InputRef> {
        let coded = dct_adaptive_encode(grid_le, blocks_w as usize, blocks_h as usize, quant)?;
        let s0 = self.add_raw_slice(&coded);
        let mut params = alloc::vec![0u8; 132];
        params[0..2].copy_from_slice(&blocks_w.to_le_bytes());
        params[2..4].copy_from_slice(&blocks_h.to_le_bytes());
        for (k, q) in quant.iter().enumerate() {
            params[4 + 2 * k..6 + 2 * k].copy_from_slice(&q.to_le_bytes());
        }
        Some(self.add_node(Opcode::DctAdaptive, grid_le.len(), params, alloc::vec![s0]))
    }

    pub fn finish(self) -> Vec<u8> {
        let recipe = DagRecipe { nodes: self.nodes };
        let mut out = Vec::with_capacity(64 + self.payload.len());
        recipe.encode(&mut out);
        out.extend_from_slice(&self.payload);
        out
    }
}

pub fn encode_basic_frame(raw: &[u8], chain_limit: usize) -> Vec<u8> {
    let mut fb = FrameBuilder::new();
    fb.add_lz_rans_subgraph(raw, chain_limit);
    let cand = fb.finish();

    let mut id_fb = FrameBuilder::new();
    let s = id_fb.add_raw_slice(raw);
    id_fb.add_node(Opcode::Identity, raw.len(), Vec::new(), alloc::vec![s]);
    let id_frame = id_fb.finish();

    if cand.len() < id_frame.len() {
        cand
    } else {
        id_frame
    }
}

#[test]
fn field_inputs_skip_redundant_entropy_nodes() {
    let mut builder = FrameBuilder::new();
    for stream in [&[][..], &[3], &[1, 4, 8, 16]] {
        let input = builder.add_field_input(stream, Opcode::Rans4x8, Vec::new(), rans_encode_4x(stream));
        assert!(matches!(input, InputRef::RawSlice { .. }));
        assert_eq!(resolve_input(input, &builder.payload, &[]), stream);
    }
    let repeated = [42; 512];
    let input = builder.add_field_input(&repeated, Opcode::Rans4x8, Vec::new(), rans_encode_4x(&repeated));
    assert!(matches!(input, InputRef::Node(_)));
    assert_eq!(execute_cluster_frame(&builder.finish()).unwrap(), repeated);
}
