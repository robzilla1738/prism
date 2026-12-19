#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod argon2;
pub mod crypto;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Magic header bytes at offset 0 of every `.pzm` v1 archive.
pub const PZM_MAGIC_HEAD: [u8; 4] = *b"PZM\x01";
/// Magic footer bytes at the final 4 bytes of every `.pzm` v1 archive.
pub const PZM_MAGIC_TAIL: [u8; 4] = *b"MZP\x01";

/// Archive header flag (`u32_le` at offset 4..8): all cluster frames & index frame are
/// encrypted with RFC 8439 ChaCha20-Poly1305 AEAD (`16-byte PBKDF2 salt` follows at offset `8..24`).
pub const PZM_FLAG_ENCRYPTED: u32 = 0x0000_0001;
/// Archive header flag (`u32_le` at offset 4..8): archive embeds a striped XOR parity recovery
/// frame immediately preceding the `ArchiveIndex` frame (`[8-byte magic "PZMPAR01"][u32_le plen][plen parity bytes]`)
/// enabling automatic self-healing of any single corrupted/bit-rotted cluster frame.
pub const PZM_FLAG_PARITY: u32 = 0x0000_0002;
/// Archive header flag (`u32_le` at offset 4..8): archive carries extended Unix filesystem metadata
/// (directories `0o040000`, symlinks `0o120000`, full mode bits, and `mtime`) in `FileEntry`.
pub const PZM_FLAG_EXT_FS_METADATA: u32 = 0x0000_0004;
/// Bitmask of all defined header flag bits in `.pzm` v1.0 / v1.1.
/// Format 1.2: the passphrase key is derived with Argon2id instead of
/// PBKDF2-HMAC-SHA256. Only valid together with [`PZM_FLAG_ENCRYPTED`]; the
/// 16-byte salt is followed by `m_kib:u32le t_cost:u32le lanes:u32le`.
pub const PZM_FLAG_KDF_ARGON2ID: u32 = 0x0000_0008;
pub const PZM_KNOWN_FLAGS: u32 =
    PZM_FLAG_ENCRYPTED | PZM_FLAG_PARITY | PZM_FLAG_EXT_FS_METADATA | PZM_FLAG_KDF_ARGON2ID;
/// Argon2id cost written into new encrypted archives: 64 MiB, 3 passes,
/// 4 lanes (RFC 9106 section 4, second recommended option).
pub const PZM_ARGON2_DEFAULT: argon2::Argon2Params =
    argon2::Argon2Params { m_kib: 64 * 1024, t_cost: 3, lanes: 4 };
/// Default PBKDF2-HMAC-SHA256 iteration count for `--password` key derivation.
pub const PZM_PBKDF2_ITERS: u32 = 32_768;
/// Reserved AEAD frame id for the Directory Index frame (`0xFFFF_FFFF`).
/// Cluster frames MUST NOT use this id; validate with [`validate_cluster_frame_id`].
pub const PZM_INDEX_FRAME_ID: u32 = 0xFFFF_FFFF;
/// Additional authenticated data (AAD) string used for v1 encrypted cluster frames.
pub const PZM_AAD_CLUSTER: &[u8] = b"PZM1-CLUSTER";
/// Additional authenticated data (AAD) string used for the v1 encrypted index frame.
pub const PZM_AAD_INDEX: &[u8] = b"PZM1-INDEX";
/// Magic prefix for optional striped XOR parity recovery frames (`PZMPAR01`).
pub const PZM_PARITY_MAGIC: [u8; 8] = *b"PZMPAR01";

/// Validate that a cluster's AEAD `frame_id` does not collide with [`PZM_INDEX_FRAME_ID`].
///
/// Finding M-2 (`SECURITY.md`): assigning `0xFFFF_FFFF` to a cluster frame would reuse the
/// Directory Index frame's ChaCha20-Poly1305 nonce (and therefore keystream and Poly1305
/// one-time key) under the archive key.
#[inline]
pub fn validate_cluster_frame_id(frame_id: u32) -> Result<u32, IsaError> {
    if frame_id == PZM_INDEX_FRAME_ID {
        return Err(IsaError::CorruptStream(
            "cluster frame_id collides with reserved PZM_INDEX_FRAME_ID",
        ));
    }
    Ok(frame_id)
}

/// Validate that a `.pzm` v1 header flags word contains only defined flag bits.
#[inline]
pub fn validate_flags(flags: u32) -> Result<u32, IsaError> {
    if (flags & !PZM_KNOWN_FLAGS) != 0 {
        return Err(IsaError::CorruptStream(
            "unknown archive header flag bits (written by a newer Prism; update Prism to open it)",
        ));
    }
    Ok(flags)
}

/// Parsed `.pzm` v1 container header (`8` bytes plaintext, `24` bytes encrypted
/// with PBKDF2, `36` bytes encrypted with Argon2id).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeaderV1 {
    pub flags: u32,
    pub salt: Option<[u8; 16]>,
    /// Argon2id cost when [`PZM_FLAG_KDF_ARGON2ID`] is set.
    pub argon2: Option<argon2::Argon2Params>,
    /// Byte offset immediately following the header: `8`, `24` or `36`.
    pub data_offset: usize,
}

impl HeaderV1 {
    #[inline]
    pub fn is_encrypted(&self) -> bool {
        (self.flags & PZM_FLAG_ENCRYPTED) != 0
    }

    #[inline]
    pub fn has_parity(&self) -> bool {
        (self.flags & PZM_FLAG_PARITY) != 0
    }

    #[inline]
    pub fn has_ext_fs_metadata(&self) -> bool {
        (self.flags & PZM_FLAG_EXT_FS_METADATA) != 0
    }

    /// Derive the archive's ChaCha20-Poly1305 key from `passphrase`, using
    /// Argon2id when the header says so and PBKDF2-HMAC-SHA256 otherwise.
    /// Returns `Ok(None)` for unencrypted archives.
    pub fn derive_key(&self, passphrase: &[u8]) -> Result<Option<[u8; 32]>, IsaError> {
        let Some(salt) = self.salt else { return Ok(None) };
        let mut key = [0u8; 32];
        if let Some(p) = self.argon2 {
            argon2::argon2id(passphrase, &salt, &[], b"PZM1-KDF", p, &mut key)?;
        } else {
            key = crypto::pbkdf2_hmac_sha256(passphrase, &salt, PZM_PBKDF2_ITERS);
        }
        Ok(Some(key))
    }
}

/// Serialize a container header (inverse of [`parse_header_v1`]).
pub fn write_header_v1(flags: u32, salt: Option<&[u8; 16]>, argon2: Option<argon2::Argon2Params>) -> Vec<u8> {
    let mut out = Vec::with_capacity(36);
    out.extend_from_slice(&PZM_MAGIC_HEAD);
    out.extend_from_slice(&flags.to_le_bytes());
    if let Some(s) = salt {
        out.extend_from_slice(s);
        if let Some(p) = argon2 {
            out.extend_from_slice(&p.m_kib.to_le_bytes());
            out.extend_from_slice(&p.t_cost.to_le_bytes());
            out.extend_from_slice(&p.lanes.to_le_bytes());
        }
    }
    out
}

/// Parse and strictly validate a `.pzm` v1 container header.
///
/// Rejects truncated headers, invalid magic bytes, and unknown flag bits outside
/// [`PZM_KNOWN_FLAGS`]. When [`PZM_FLAG_ENCRYPTED`] is set, requires all 24 bytes
/// (`magic[4] || flags[4] || salt[16]`), and 36 with [`PZM_FLAG_KDF_ARGON2ID`]
/// (`|| m_kib[4] || t_cost[4] || lanes[4]`, bounds-checked).
pub fn parse_header_v1(bytes: &[u8]) -> Result<HeaderV1, IsaError> {
    if bytes.len() < 8 {
        return Err(IsaError::UnexpectedEof);
    }
    if bytes[..4] != PZM_MAGIC_HEAD {
        return Err(IsaError::InvalidMagic);
    }
    let flags = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    validate_flags(flags)?;
    if (flags & PZM_FLAG_ENCRYPTED) == 0 {
        if (flags & PZM_FLAG_KDF_ARGON2ID) != 0 {
            return Err(IsaError::CorruptStream("KDF flag set on an unencrypted archive"));
        }
        return Ok(HeaderV1 { flags, salt: None, argon2: None, data_offset: 8 });
    }
    if bytes.len() < 24 {
        return Err(IsaError::UnexpectedEof);
    }
    let mut salt = [0u8; 16];
    salt.copy_from_slice(&bytes[8..24]);
    if (flags & PZM_FLAG_KDF_ARGON2ID) == 0 {
        return Ok(HeaderV1 { flags, salt: Some(salt), argon2: None, data_offset: 24 });
    }
    if bytes.len() < 36 {
        return Err(IsaError::UnexpectedEof);
    }
    let rd = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    let p = argon2::Argon2Params { m_kib: rd(24), t_cost: rd(28), lanes: rd(32) };
    p.validate()?;
    Ok(HeaderV1 { flags, salt: Some(salt), argon2: Some(p), data_offset: 36 })
}

/// Hard memory cap (128 MiB) enforced by the zero-trust DAG verifier per cluster decode.
pub const MAX_CLUSTER_WORKING_SET: usize = 128 * 1024 * 1024;
/// Maximum number of nodes permitted in a single cluster's acyclic dataflow recipe.
pub const MAX_DAG_NODES: usize = 64;
/// Maximum fan-in inputs to any single DAG node.
pub const MAX_NODE_INPUTS: usize = 8;

/// Explicit resource bounds for zero-trust DAG and container decoding.
///
/// `Default` matches the frozen v1.0/v1.1 ISA caps (`128 MiB` working set, `64` nodes,
/// `8` inputs) alongside conservative caps for recipe encoding, varints, index size,
/// file count, and UTF-8 path length. For remote/browser/untrusted inputs, prefer
/// [`DecodeLimits::strict_untrusted`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeLimits {
    pub max_working_set: usize,
    pub max_dag_nodes: usize,
    pub max_node_inputs: usize,
    pub max_recipe_bytes: usize,
    pub max_varint_bytes: usize,
    pub max_file_count: usize,
    pub max_index_bytes: usize,
    pub max_path_bytes: usize,
}

impl DecodeLimits {
    /// Default v1.0/v1.1 resource envelope.
    pub const fn default_limits() -> Self {
        Self {
            max_working_set: MAX_CLUSTER_WORKING_SET,
            max_dag_nodes: MAX_DAG_NODES,
            max_node_inputs: MAX_NODE_INPUTS,
            max_recipe_bytes: 64 * 1024,
            max_varint_bytes: 10,
            max_file_count: 1_000_000,
            max_index_bytes: 64 * 1024 * 1024,
            max_path_bytes: 4096,
        }
    }

    /// Tighter resource envelope intended for untrusted remote, browser, or embedded inputs.
    pub const fn strict_untrusted() -> Self {
        Self {
            max_working_set: 16 * 1024 * 1024,
            max_dag_nodes: MAX_DAG_NODES,
            max_node_inputs: MAX_NODE_INPUTS,
            max_recipe_bytes: 16 * 1024,
            max_varint_bytes: 10,
            max_file_count: 100_000,
            max_index_bytes: 16 * 1024 * 1024,
            max_path_bytes: 1024,
        }
    }
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self::default_limits()
    }
}

/// Acyclic Vector Dataflow Instruction Set: the frozen v1.0 opcodes `0x00..=0x13` plus `0x14` (`DctAdaptive`, added in format 1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Opcode {
    /// `0x00`: Leaf or zero-copy passthrough buffer.
    Identity = 0x00,
    /// `0x01`: 4-way interleaved byte-aligned rANS entropy decoder (12-bit scale).
    Rans4x8 = 0x01,
    /// `0x02`: Disaggregated LZ77 with 4-slot repeat-offset LRU (`params=[]` 4-input v1, `params=[1]` 5-input log2-slot optimal v1.0).
    FieldLz = 0x02,
    /// `0x03`: Fixed-stride byte transpose inverse (`params[0..2] = stride: u16`).
    Transpose = 0x03,
    /// `0x04`: IEEE-754 f32/f64 sign+exponent / mantissa plane reassembly (`params[0] = width: 4|8`).
    FloatPlane = 0x04,
    /// `0x05`: Strided wrapping delta inverse (`params[0] = word_bytes: 1|2|4|8`, `params[1] = stride`).
    Delta = 0x05,
    /// `0x06`: Unsigned-to-signed ZigZag decode (`params[0] = word_bytes: 1|2|4|8`).
    ZigZag = 0x06,
    /// `0x07`: Strided XOR-previous inverse (`params[0] = stride: 1..=64`).
    XorPrev = 0x07,
    /// `0x08`: Zero-run RLE expansion (`0x00, run_varint` -> `0x00 * (run + 1)`).
    RleZero = 0x08,
    /// `0x09`: Sub-byte bit-unpacking (`params[0] = bits_per_item: 1|2|4`).
    Bitpack = 0x09,
    /// `0x0A`: Dictionary token gather (`inputs = [DictBlob, VarintIndexStream]`).
    DictGather = 0x0A,
    /// `0x0B`: Sequential concatenation / split-join of N child streams.
    SplitJoin = 0x0B,
    /// `0x0C`: 1-pass lossless Skeleton-Value StitchMask (`7` inputs).
    StitchMask = 0x0C,
    /// `0x0D`: 2D PNG scanline filter inverse (`params = [bpp: u8, stride: u32_le, prefix: u8]`).
    Paeth2D = 0x0D,
    /// `0x0E`: Lossless reversible YCoCg-R -> RGB(A) color space inverse (`params[0] = channels: 3|4`).
    YCoCgR = 0x0E,
    /// `0x0F`: Reversible x86-64 `E8`/`E9` CALL/JMP absolute-to-relative filter inverse.
    BcjX86 = 0x0F,
    /// `0x10`: Reversible ARM64 `BL` (`0x94`/`0x97`) 26-bit PC-relative branch filter inverse.
    BcjArm64 = 0x10,
    /// `0x11`: Audited deterministic container re-emitter (`inputs = [CanonicalData, ReplayRecipe]`).
    ReplayDeflate = 0x11,
    /// `0x12`: Order-1 16-context bucketed 4-way rANS entropy decoder (`params = [mode: 0=Hi4 | 1=Lex16 | 2=SignedMag16]`).
    ContextRans = 0x12,
    /// `0x13`: 2D Spatial-DCT (`8x8` quantized `i16` block grid) Lakhani/MED neighbor predictor & context inverse (`params = [blocks_w: u16_le, blocks_h: u16_le]`, `5` inputs).
    DctSpatial = 0x13,
    /// `0x14`: Adaptive binary arithmetic DCT grid decoder with block-edge prediction (`params = [blocks_w: u16_le, blocks_h: u16_le, quant: 64 x u16_le zigzag]`, `1` input).
    DctAdaptive = 0x14,
}

impl Opcode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x00 => Some(Self::Identity),
            0x01 => Some(Self::Rans4x8),
            0x02 => Some(Self::FieldLz),
            0x03 => Some(Self::Transpose),
            0x04 => Some(Self::FloatPlane),
            0x05 => Some(Self::Delta),
            0x06 => Some(Self::ZigZag),
            0x07 => Some(Self::XorPrev),
            0x08 => Some(Self::RleZero),
            0x09 => Some(Self::Bitpack),
            0x0A => Some(Self::DictGather),
            0x0B => Some(Self::SplitJoin),
            0x0C => Some(Self::StitchMask),
            0x0D => Some(Self::Paeth2D),
            0x0E => Some(Self::YCoCgR),
            0x0F => Some(Self::BcjX86),
            0x10 => Some(Self::BcjArm64),
            0x11 => Some(Self::ReplayDeflate),
            0x12 => Some(Self::ContextRans),
            0x13 => Some(Self::DctSpatial),
            0x14 => Some(Self::DctAdaptive),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Identity => "Identity",
            Self::Rans4x8 => "Rans4x8",
            Self::FieldLz => "FieldLz",
            Self::Transpose => "Transpose",
            Self::FloatPlane => "FloatPlane",
            Self::Delta => "Delta",
            Self::ZigZag => "ZigZag",
            Self::XorPrev => "XorPrev",
            Self::RleZero => "RleZero",
            Self::Bitpack => "Bitpack",
            Self::DictGather => "DictGather",
            Self::SplitJoin => "SplitJoin",
            Self::StitchMask => "StitchMask",
            Self::Paeth2D => "Paeth2D",
            Self::YCoCgR => "YCoCgR",
            Self::BcjX86 => "BcjX86",
            Self::BcjArm64 => "BcjArm64",
            Self::ReplayDeflate => "ReplayDeflate",
            Self::ContextRans => "ContextRans",
            Self::DctSpatial => "DctSpatial",
            Self::DctAdaptive => "DctAdaptive",
        }
    }
}

/// Source binding for a DAG node input: either a raw slice inside the compressed frame payload
/// or the output buffer produced by an earlier node (`node_idx < current_node_idx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputRef {
    /// Raw byte range `[offset .. offset + len]` in the frame's payload section.
    RawSlice { offset: u32, len: u32 },
    /// Output of a strictly preceding node in topological order.
    Node(u8),
}

/// A single instruction in an acyclic Prism dataflow recipe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DagNode {
    pub op: Opcode,
    pub out_len: u32,
    pub params: Vec<u8>,
    pub inputs: Vec<InputRef>,
}

/// A self-describing, topologically sorted acyclic decode graph embedded in a `.pzm` frame header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DagRecipe {
    pub nodes: Vec<DagNode>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IsaError {
    UnexpectedEof,
    InvalidMagic,
    UnknownOpcode(u8),
    EmptyDag,
    TooManyNodes(usize),
    TooManyInputs(usize),
    CycleOrForwardRef { node: usize, target: usize },
    PayloadOutOfBounds { offset: u32, len: u32, payload_len: usize },
    WorkingSetExceeded { total: usize, limit: usize },
    CorruptStream(&'static str),
    ChecksumMismatch,
    AuthRequired,
    AuthFailed,
}

impl fmt::Display for IsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => write!(f, "unexpected end of buffer"),
            Self::InvalidMagic => write!(f, "invalid .pzm magic bytes"),
            Self::UnknownOpcode(op) => write!(
                f,
                "unknown Prism ISA opcode 0x{:02X} (archive is corrupt or needs a newer Prism)",
                op
            ),
            Self::EmptyDag => write!(f, "DAG recipe contains zero nodes"),
            Self::TooManyNodes(n) => write!(f, "DAG node count {} exceeds cap {}", n, MAX_DAG_NODES),
            Self::TooManyInputs(n) => write!(f, "node input count {} exceeds cap {}", n, MAX_NODE_INPUTS),
            Self::CycleOrForwardRef { node, target } => {
                write!(f, "DAG node {} references non-preceding node {} (cycle rejected)", node, target)
            }
            Self::PayloadOutOfBounds { offset, len, payload_len } => write!(
                f,
                "raw slice [{}..{}] exceeds frame payload {}",
                offset,
                offset.saturating_add(*len),
                payload_len
            ),
            Self::WorkingSetExceeded { total, limit } => {
                write!(f, "DAG working set {} bytes exceeds cap {} bytes", total, limit)
            }
            Self::CorruptStream(msg) => write!(f, "corrupt compressed stream: {}", msg),
            Self::ChecksumMismatch => write!(f, "integrity checksum / SHA-256 mismatch"),
            Self::AuthRequired => write!(f, "archive is ChaCha20-Poly1305 encrypted (--password required)"),
            Self::AuthFailed => write!(f, "ChaCha20-Poly1305 AEAD authentication failed (wrong password or tampered archive)"),
        }
    }
}

impl DagRecipe {
    /// Zero-trust static verification (<5 microseconds): guarantees termination (acyclic topological
    /// invariant), in-bounds frame payload slices, exact per-opcode shapes and parameter domains,
    /// and strictly bounded working memory under [`DecodeLimits::default`].
    pub fn verify(&self, payload_len: usize) -> Result<usize, IsaError> {
        self.verify_with_limits(payload_len, &DecodeLimits::default())
    }

    /// Zero-trust static verification parameterized by explicit [`DecodeLimits`].
    ///
    /// Enforces `limits.max_dag_nodes`, `limits.max_node_inputs`, and `limits.max_working_set`,
    /// per-opcode parameter byte lengths, input arities, parameter value domains matching the
    /// reference VM (`prism-vm`), acyclicity (`target < current`), and payload slice bounds.
    pub fn verify_with_limits(
        &self,
        payload_len: usize,
        limits: &DecodeLimits,
    ) -> Result<usize, IsaError> {
        if self.nodes.is_empty() {
            return Err(IsaError::EmptyDag);
        }
        if self.nodes.len() > limits.max_dag_nodes {
            return Err(IsaError::TooManyNodes(self.nodes.len()));
        }
        let mut total_working_bytes: usize = 0;
        for (idx, node) in self.nodes.iter().enumerate() {
            if node.inputs.len() > limits.max_node_inputs {
                return Err(IsaError::TooManyInputs(node.inputs.len()));
            }
            // Per-opcode shape AND parameter value domain validation, mirroring the exact
            // param bytes, input arity, and accepted domains of the reference VM (`prism-vm`).
            let shape_err: Option<&'static str> = match node.op {
                Opcode::Identity | Opcode::Rans4x8 | Opcode::RleZero | Opcode::BcjX86
                | Opcode::BcjArm64 | Opcode::DictGather | Opcode::SplitJoin
                | Opcode::StitchMask | Opcode::ReplayDeflate => {
                    if !node.params.is_empty() {
                        Some("opcode takes no params")
                    } else {
                        None
                    }
                }
                Opcode::Transpose => {
                    if node.params.len() != 2 {
                        Some("opcode expects 2 param bytes")
                    } else {
                        let stride = u16::from_le_bytes([node.params[0], node.params[1]]);
                        if stride == 0 {
                            Some("Transpose stride must be >= 1")
                        } else {
                            None
                        }
                    }
                }
                Opcode::Delta => {
                    if node.params.len() != 2 {
                        Some("opcode expects 2 param bytes")
                    } else {
                        let word = node.params[0];
                        let stride = node.params[1];
                        if !matches!(word, 1 | 2 | 4 | 8) {
                            Some("Delta word_bytes must be 1, 2, 4, or 8")
                        } else if stride == 0 {
                            Some("Delta stride must be >= 1")
                        } else {
                            None
                        }
                    }
                }
                Opcode::FloatPlane => {
                    if node.params.len() != 1 {
                        Some("opcode expects 1 param byte")
                    } else if !matches!(node.params[0], 4 | 8) {
                        Some("FloatPlane width must be 4 or 8")
                    } else {
                        None
                    }
                }
                Opcode::ZigZag => {
                    if node.params.len() != 1 {
                        Some("opcode expects 1 param byte")
                    } else if !matches!(node.params[0], 1 | 2 | 4 | 8) {
                        Some("ZigZag word_bytes must be 1, 2, 4, or 8")
                    } else {
                        None
                    }
                }
                Opcode::XorPrev => {
                    if node.params.len() != 1 {
                        Some("opcode expects 1 param byte")
                    } else {
                        let stride = node.params[0];
                        if stride == 0 || stride > 64 {
                            Some("XorPrev stride must be in 1..=64")
                        } else {
                            None
                        }
                    }
                }
                Opcode::Bitpack => {
                    if node.params.len() != 1 {
                        Some("opcode expects 1 param byte")
                    } else if !matches!(node.params[0], 1 | 2 | 4) {
                        Some("Bitpack bits must be 1, 2, or 4")
                    } else {
                        None
                    }
                }
                Opcode::YCoCgR => {
                    if node.params.len() != 1 {
                        Some("opcode expects 1 param byte")
                    } else if !matches!(node.params[0], 3 | 4) {
                        Some("YCoCgR channels must be 3 or 4")
                    } else {
                        None
                    }
                }
                Opcode::ContextRans => {
                    if node.params.len() != 1 {
                        Some("opcode expects 1 param byte")
                    } else if node.params[0] > 2 {
                        Some("ContextRans mode must be 0, 1, or 2")
                    } else {
                        None
                    }
                }
                Opcode::Paeth2D => {
                    if node.params.len() != 6 {
                        Some("Paeth2D expects 6 param bytes")
                    } else {
                        let bpp = node.params[0];
                        let stride = u32::from_le_bytes([
                            node.params[1],
                            node.params[2],
                            node.params[3],
                            node.params[4],
                        ]);
                        let emit_prefix = node.params[5];
                        if bpp == 0 {
                            Some("Paeth2D bpp must be >= 1")
                        } else if stride == 0 {
                            Some("Paeth2D stride must be >= 1")
                        } else if emit_prefix > 1 {
                            Some("Paeth2D emit_prefix must be 0 or 1")
                        } else {
                            None
                        }
                    }
                }
                Opcode::DctSpatial => {
                    if node.params.len() != 4 {
                        Some("DctSpatial expects 4 param bytes")
                    } else {
                        let bw = u16::from_le_bytes([node.params[0], node.params[1]]) as u64;
                        let bh = u16::from_le_bytes([node.params[2], node.params[3]]) as u64;
                        if bw == 0 || bh == 0 {
                            Some("DctSpatial dimensions must be >= 1")
                        } else {
                            let expected_bytes = bw
                                .checked_mul(bh)
                                .and_then(|blocks| blocks.checked_mul(128));
                            match expected_bytes {
                                Some(eb) if eb == node.out_len as u64 => None,
                                _ => Some("DctSpatial out_len != blocks_w * blocks_h * 128"),
                            }
                        }
                    }
                }
                Opcode::DctAdaptive => {
                    if node.params.len() != 132 {
                        Some("DctAdaptive expects 132 param bytes")
                    } else {
                        let bw = u16::from_le_bytes([node.params[0], node.params[1]]) as u64;
                        let bh = u16::from_le_bytes([node.params[2], node.params[3]]) as u64;
                        if bw == 0 || bh == 0 {
                            Some("DctAdaptive dimensions must be >= 1")
                        } else {
                            match bw.checked_mul(bh).and_then(|b| b.checked_mul(128)) {
                                Some(eb) if eb == node.out_len as u64 => None,
                                _ => Some("DctAdaptive out_len != blocks_w * blocks_h * 128"),
                            }
                        }
                    }
                }
                Opcode::FieldLz => {
                    let mode = node.params.first().copied().unwrap_or(0);
                    match mode {
                        0 => {
                            if !node.params.is_empty() {
                                Some("FieldLz bad mode/param length")
                            } else {
                                None
                            }
                        }
                        1 => {
                            if node.params.len() != 1 {
                                Some("FieldLz bad mode/param length")
                            } else {
                                None
                            }
                        }
                        2 => {
                            if node.params.len() != 2 {
                                Some("FieldLz bad mode/param length")
                            } else if node.params[1] > 2 {
                                Some("FieldLz mode 2 ctx_mode must be 0, 1, or 2")
                            } else {
                                None
                            }
                        }
                        _ => Some("FieldLz bad mode/param length"),
                    }
                }
            };
            if let Some(msg) = shape_err {
                return Err(IsaError::CorruptStream(msg));
            }
            let arity_ok = match node.op {
                Opcode::Identity | Opcode::Rans4x8 | Opcode::Transpose | Opcode::FloatPlane
                | Opcode::Delta | Opcode::ZigZag | Opcode::XorPrev | Opcode::RleZero
                | Opcode::Bitpack | Opcode::YCoCgR | Opcode::BcjX86 | Opcode::BcjArm64
                | Opcode::ContextRans | Opcode::DctAdaptive => node.inputs.len() == 1,
                Opcode::DictGather | Opcode::Paeth2D | Opcode::ReplayDeflate => {
                    node.inputs.len() == 2
                }
                Opcode::StitchMask => node.inputs.len() == 7,
                Opcode::DctSpatial => node.inputs.len() == 5,
                Opcode::SplitJoin => !node.inputs.is_empty(),
                Opcode::FieldLz => {
                    let mode = node.params.first().copied().unwrap_or(0);
                    if mode == 0 { node.inputs.len() == 4 } else { node.inputs.len() == 5 }
                }
            };
            if !arity_ok {
                return Err(IsaError::CorruptStream("opcode input arity mismatch"));
            }
            total_working_bytes = total_working_bytes
                .checked_add(node.out_len as usize)
                .ok_or(IsaError::WorkingSetExceeded {
                    total: usize::MAX,
                    limit: limits.max_working_set,
                })?;
            if total_working_bytes > limits.max_working_set {
                return Err(IsaError::WorkingSetExceeded {
                    total: total_working_bytes,
                    limit: limits.max_working_set,
                });
            }
            for inp in &node.inputs {
                match *inp {
                    InputRef::Node(target) => {
                        if (target as usize) >= idx {
                            return Err(IsaError::CycleOrForwardRef {
                                node: idx,
                                target: target as usize,
                            });
                        }
                    }
                    InputRef::RawSlice { offset, len } => {
                        let end = (offset as usize)
                            .checked_add(len as usize)
                            .ok_or(IsaError::PayloadOutOfBounds {
                                offset,
                                len,
                                payload_len,
                            })?;
                        if end > payload_len {
                            return Err(IsaError::PayloadOutOfBounds {
                                offset,
                                len,
                                payload_len,
                            });
                        }
                    }
                }
            }
        }
        Ok(total_working_bytes)
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        write_varint(self.nodes.len() as u64, out);
        for node in &self.nodes {
            out.push(node.op as u8);
            write_varint(node.out_len as u64, out);
            write_varint(node.params.len() as u64, out);
            out.extend_from_slice(&node.params);
            write_varint(node.inputs.len() as u64, out);
            for inp in &node.inputs {
                match *inp {
                    InputRef::RawSlice { offset, len } => {
                        out.push(0);
                        write_varint(offset as u64, out);
                        write_varint(len as u64, out);
                    }
                    InputRef::Node(idx) => {
                        out.push(1);
                        out.push(idx);
                    }
                }
            }
        }
    }

    pub fn decode(buf: &[u8], cursor: &mut usize) -> Result<Self, IsaError> {
        Self::decode_with_limits(buf, cursor, &DecodeLimits::default())
    }

    /// Decode a [`DagRecipe`] enforcing explicit [`DecodeLimits`] (recipe size, varint width,
    /// node count, input fan-in) before allocating buffers.
    pub fn decode_with_limits(
        buf: &[u8],
        cursor: &mut usize,
        limits: &DecodeLimits,
    ) -> Result<Self, IsaError> {
        let start = *cursor;
        if start > buf.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let max_recipe = limits.max_recipe_bytes;
        let max_varint = limits.max_varint_bytes;
        let check_recipe_budget = |cur: usize| -> Result<(), IsaError> {
            let consumed = cur.saturating_sub(start);
            if consumed > max_recipe {
                return Err(IsaError::CorruptStream("DAG recipe exceeds max_recipe_bytes"));
            }
            Ok(())
        };

        let count_u64 = read_varint_bounded(buf, cursor, max_varint)?;
        check_recipe_budget(*cursor)?;
        if count_u64 == 0 {
            return Err(IsaError::EmptyDag);
        }
        if count_u64 > limits.max_dag_nodes as u64 {
            return Err(IsaError::TooManyNodes(
                usize::try_from(count_u64).unwrap_or(usize::MAX),
            ));
        }
        let count = count_u64 as usize;
        let remaining = buf.len().saturating_sub(*cursor);
        let mut nodes = Vec::with_capacity(count.min(remaining));
        for _ in 0..count {
            if *cursor >= buf.len() {
                return Err(IsaError::UnexpectedEof);
            }
            check_recipe_budget(*cursor + 1)?;
            let op_byte = buf[*cursor];
            *cursor += 1;
            let op = Opcode::from_u8(op_byte).ok_or(IsaError::UnknownOpcode(op_byte))?;
            let out_len = read_varint_u32_bounded(buf, cursor, max_varint)?;
            check_recipe_budget(*cursor)?;
            let param_len = read_varint_usize_bounded(buf, cursor, max_varint)?;
            check_recipe_budget(*cursor)?;
            let param_end = cursor
                .checked_add(param_len)
                .ok_or(IsaError::UnexpectedEof)?;
            check_recipe_budget(param_end)?;
            if param_end > buf.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let params = buf[*cursor..param_end].to_vec();
            *cursor = param_end;
            let in_count_u64 = read_varint_bounded(buf, cursor, max_varint)?;
            check_recipe_budget(*cursor)?;
            if in_count_u64 > limits.max_node_inputs as u64 {
                return Err(IsaError::TooManyInputs(
                    usize::try_from(in_count_u64).unwrap_or(usize::MAX),
                ));
            }
            let in_count = in_count_u64 as usize;
            let in_rem = buf.len().saturating_sub(*cursor);
            let mut inputs = Vec::with_capacity(in_count.min(in_rem));
            for _ in 0..in_count {
                if *cursor >= buf.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                check_recipe_budget(*cursor + 1)?;
                let tag = buf[*cursor];
                *cursor += 1;
                match tag {
                    0 => {
                        let offset = read_varint_u32_bounded(buf, cursor, max_varint)?;
                        let len = read_varint_u32_bounded(buf, cursor, max_varint)?;
                        check_recipe_budget(*cursor)?;
                        inputs.push(InputRef::RawSlice { offset, len });
                    }
                    1 => {
                        if *cursor >= buf.len() {
                            return Err(IsaError::UnexpectedEof);
                        }
                        check_recipe_budget(*cursor + 1)?;
                        let idx = buf[*cursor];
                        *cursor += 1;
                        inputs.push(InputRef::Node(idx));
                    }
                    _ => return Err(IsaError::CorruptStream("invalid DAG input ref tag")),
                }
            }
            nodes.push(DagNode {
                op,
                out_len,
                params,
                inputs,
            });
        }
        Ok(Self { nodes })
    }

    /// Human-readable pipeline summary (e.g., `ContextRans -> FieldLz -> StitchMask`).
    pub fn describe_pipeline(&self) -> String {
        let mut names: Vec<&'static str> = Vec::new();
        for n in &self.nodes {
            if !names.contains(&n.op.name()) {
                names.push(n.op.name());
            }
        }
        names.join(" -> ")
    }
}

// ---------------------------------------------------------------------------
// Fast LEB128 & ZigZag Varint Utilities
// ---------------------------------------------------------------------------

#[inline]
pub fn zig_zag_encode(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
pub fn zig_zag_decode(v: u64) -> i64 {
    ((v >> 1) as i64) ^ (-((v & 1) as i64))
}

#[inline]
pub fn write_varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Read a canonical unsigned LEB128 varint.
///
/// Rejects (a) encodings longer than 10 bytes or carrying bits beyond bit 63
/// ("varint overflow") and (b) non-canonical overlong encodings whose most-significant
/// 7-bit group is zero (e.g. `0` as `[0x80, 0x00]`). The reference encoder
/// ([`write_varint`]) always emits the minimal form, so canonical-only acceptance does
/// not affect archives produced by this implementation; it removes malleability where
/// two byte strings decode to the same header fields.
#[inline]
pub fn read_varint(buf: &[u8], cursor: &mut usize) -> Result<u64, IsaError> {
    read_varint_bounded(buf, cursor, 10)
}

#[inline]
fn read_varint_bounded(buf: &[u8], cursor: &mut usize, max_bytes: usize) -> Result<u64, IsaError> {
    let cap = max_bytes.min(10);
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    let mut bytes_read: usize = 0;
    loop {
        if bytes_read >= cap {
            return Err(IsaError::CorruptStream("varint byte limit exceeded"));
        }
        if *cursor >= buf.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let b = buf[*cursor];
        *cursor += 1;
        bytes_read += 1;
        if shift == 63 && (b & 0x7E) != 0 {
            // 10th byte: only bit 63 remains; any higher payload bit overflows u64
            // (this also rejects a continuation bit, handled below by mask 0x7E).
            return Err(IsaError::CorruptStream("varint overflow"));
        }
        result |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            if bytes_read > 1 && (b & 0x7F) == 0 {
                return Err(IsaError::CorruptStream("non-canonical varint"));
            }
            return Ok(result);
        }
        shift += 7;
        if shift >= 64 {
            return Err(IsaError::CorruptStream("varint overflow"));
        }
    }
}

#[inline]
fn read_varint_usize_bounded(buf: &[u8], cursor: &mut usize, max_bytes: usize) -> Result<usize, IsaError> {
    let v = read_varint_bounded(buf, cursor, max_bytes)?;
    usize::try_from(v).map_err(|_| IsaError::CorruptStream("varint exceeds usize"))
}

#[inline]
fn read_varint_u32_bounded(buf: &[u8], cursor: &mut usize, max_bytes: usize) -> Result<u32, IsaError> {
    let v = read_varint_bounded(buf, cursor, max_bytes)?;
    u32::try_from(v).map_err(|_| IsaError::CorruptStream("varint exceeds u32"))
}

// ---------------------------------------------------------------------------
// Pure Safe Rust #![no_std] Integrity Primitives: CRC32, Adler32, SHA-256
// ---------------------------------------------------------------------------

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

pub fn crc32_ieee(data: &[u8]) -> u32 {
    crc32_update(0, data)
}

/// Slice-by-16 tables: `CRC32_SLICE[k][b]` is the CRC of byte `b` followed by
/// `k` zero bytes. Same polynomial and results as the bytewise table.
const CRC32_SLICE: [[u32; 256]; 16] = {
    let mut t = [[0u32; 256]; 16];
    t[0] = CRC32_TABLE;
    let mut k = 1;
    while k < 16 {
        let mut i = 0;
        while i < 256 {
            let prev = t[k - 1][i];
            t[k][i] = (prev >> 8) ^ CRC32_TABLE[(prev & 0xFF) as usize];
            i += 1;
        }
        k += 1;
    }
    t
};

pub fn crc32_update(init: u32, data: &[u8]) -> u32 {
    let mut crc = !init;
    let mut chunks = data.chunks_exact(16);
    for c in &mut chunks {
        let a = crc ^ u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let t = &CRC32_SLICE;
        crc = t[15][(a & 0xFF) as usize]
            ^ t[14][((a >> 8) & 0xFF) as usize]
            ^ t[13][((a >> 16) & 0xFF) as usize]
            ^ t[12][(a >> 24) as usize]
            ^ t[11][c[4] as usize]
            ^ t[10][c[5] as usize]
            ^ t[9][c[6] as usize]
            ^ t[8][c[7] as usize]
            ^ t[7][c[8] as usize]
            ^ t[6][c[9] as usize]
            ^ t[5][c[10] as usize]
            ^ t[4][c[11] as usize]
            ^ t[3][c[12] as usize]
            ^ t[2][c[13] as usize]
            ^ t[1][c[14] as usize]
            ^ t[0][c[15] as usize];
    }
    for &b in chunks.remainder() {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

pub fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub const fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.compress_block(&block);
            self.buf_len = 0;
            data = &data[need..];
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress_block(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len * 8;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            self.compress_block(&block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress_block(&block);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress_block(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn hex_sha256(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn node(op: Opcode, params: Vec<u8>, inputs: Vec<InputRef>) -> DagNode {
        DagNode { op, out_len: 4, params, inputs }
    }
    fn raw() -> InputRef { InputRef::RawSlice { offset: 0, len: 4 } }

    #[test]
    fn varint_rejects_noncanonical_overlong() {
        // 0 encoded in two bytes; 1 encoded in two bytes.
        for enc in [&[0x80u8, 0x00][..], &[0x81, 0x00][..], &[0x80, 0x80, 0x00][..]] {
            let mut cur = 0;
            assert!(matches!(read_varint(enc, &mut cur), Err(IsaError::CorruptStream(_))), "enc={enc:?}");
        }
    }

    #[test]
    fn varint_rejects_overflow_beyond_u64() {
        // 10th byte payload > 1 => bits beyond 64.
        let enc = [0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02];
        let mut cur = 0;
        assert!(matches!(read_varint(&enc, &mut cur), Err(IsaError::CorruptStream(_))));
        // 11 bytes with continuation on 10th.
        let enc11 = [0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x81,0x00];
        let mut cur = 0;
        assert!(matches!(read_varint(&enc11, &mut cur), Err(IsaError::CorruptStream(_))));
        // u64::MAX canonical 10-byte encoding still accepted.
        let mut buf = Vec::new();
        write_varint(u64::MAX, &mut buf);
        let mut cur = 0;
        assert_eq!(read_varint(&buf, &mut cur).unwrap(), u64::MAX);
    }

    #[test]
    fn decode_rejects_param_len_overflow_without_panic() {
        // count=1, op=Identity(0), out_len=0, param_len = u64::MAX
        let mut buf = Vec::new();
        write_varint(1, &mut buf);
        buf.push(0);
        write_varint(0, &mut buf);
        write_varint(u64::MAX, &mut buf);
        let mut cur = 0;
        assert_eq!(DagRecipe::decode(&buf, &mut cur), Err(IsaError::UnexpectedEof));
    }

    #[test]
    fn decode_rejects_u32_truncation() {
        // out_len = 2^32 + 5 must not truncate to 5.
        let mut buf = Vec::new();
        write_varint(1, &mut buf);
        buf.push(0);
        write_varint((1u64 << 32) + 5, &mut buf);
        write_varint(0, &mut buf);
        write_varint(1, &mut buf);
        buf.push(0);
        write_varint(0, &mut buf);
        write_varint(0, &mut buf);
        let mut cur = 0;
        assert!(DagRecipe::decode(&buf, &mut cur).is_err());
    }

    #[test]
    fn verify_rejects_bad_params_and_arity_per_opcode() {
        // FloatPlane with no params (VM indexes params[0]).
        let r = DagRecipe { nodes: vec![node(Opcode::FloatPlane, vec![], vec![raw()])] };
        assert!(r.verify(4).is_err(), "empty FloatPlane params");
        // Identity with spurious params.
        let r = DagRecipe { nodes: vec![node(Opcode::Identity, vec![9], vec![raw()])] };
        assert!(r.verify(4).is_err(), "Identity params must be empty");
        // Identity with 0 inputs.
        let r = DagRecipe { nodes: vec![node(Opcode::Identity, vec![], vec![])] };
        assert!(r.verify(4).is_err(), "Identity arity");
        // SplitJoin with 0 inputs.
        let r = DagRecipe { nodes: vec![node(Opcode::SplitJoin, vec![], vec![])] };
        assert!(r.verify(4).is_err(), "SplitJoin arity");
        // FieldLz mode 2 but only 1 param byte, and mode 3.
        let r = DagRecipe { nodes: vec![node(Opcode::FieldLz, vec![2], vec![raw(); 5])] };
        assert!(r.verify(4).is_err(), "FieldLz mode2 params");
        let r = DagRecipe { nodes: vec![node(Opcode::FieldLz, vec![3], vec![raw(); 5])] };
        assert!(r.verify(4).is_err(), "FieldLz mode3");
        // Paeth2D arity/params.
        let r = DagRecipe { nodes: vec![node(Opcode::Paeth2D, vec![0; 6], vec![raw()])] };
        assert!(r.verify(4).is_err(), "Paeth2D arity");
    }

    #[test]
    fn verify_accepts_wellformed_per_opcode_shapes() {
        let cases: Vec<DagNode> = vec![
            node(Opcode::Identity, vec![], vec![raw()]),
            node(Opcode::Rans4x8, vec![], vec![raw()]),
            node(Opcode::Transpose, vec![4, 0], vec![raw()]),
            node(Opcode::FloatPlane, vec![4], vec![raw()]),
            node(Opcode::FloatPlane, vec![8], vec![raw()]),
            node(Opcode::Delta, vec![1, 1], vec![raw()]),
            node(Opcode::Delta, vec![8, 4], vec![raw()]),
            node(Opcode::ZigZag, vec![2], vec![raw()]),
            node(Opcode::XorPrev, vec![8], vec![raw()]),
            node(Opcode::RleZero, vec![], vec![raw()]),
            node(Opcode::Bitpack, vec![2], vec![raw()]),
            node(Opcode::DictGather, vec![], vec![raw(), raw()]),
            node(Opcode::SplitJoin, vec![], vec![raw(), raw()]),
            node(Opcode::StitchMask, vec![], vec![raw(); 7]),
            node(Opcode::Paeth2D, vec![3, 4, 0, 0, 0, 0], vec![raw(), raw()]),
            node(Opcode::Paeth2D, vec![4, 8, 0, 0, 0, 1], vec![raw(), raw()]),
            node(Opcode::YCoCgR, vec![3], vec![raw()]),
            node(Opcode::YCoCgR, vec![4], vec![raw()]),
            node(Opcode::BcjX86, vec![], vec![raw()]),
            node(Opcode::BcjArm64, vec![], vec![raw()]),
            node(Opcode::ReplayDeflate, vec![], vec![raw(), raw()]),
            node(Opcode::ContextRans, vec![0], vec![raw()]),
            node(Opcode::ContextRans, vec![1], vec![raw()]),
            node(Opcode::ContextRans, vec![2], vec![raw()]),
            DagNode {
                op: Opcode::DctSpatial,
                out_len: 128,
                params: vec![1, 0, 1, 0],
                inputs: vec![raw(); 5],
            },
            node(Opcode::FieldLz, vec![], vec![raw(); 4]),
            node(Opcode::FieldLz, vec![1], vec![raw(); 5]),
            node(Opcode::FieldLz, vec![2, 0], vec![raw(); 5]),
            node(Opcode::FieldLz, vec![2, 2], vec![raw(); 5]),
        ];
        for n in cases {
            let r = DagRecipe { nodes: vec![n] };
            assert!(r.verify(4).is_ok(), "should accept {:?}", r.nodes[0].op);
        }
    }

    #[test]
    fn verify_rejects_invalid_param_domains() {
        let bad: Vec<DagNode> = vec![
            node(Opcode::Transpose, vec![0, 0], vec![raw()]),
            node(Opcode::FloatPlane, vec![0], vec![raw()]),
            node(Opcode::FloatPlane, vec![2], vec![raw()]),
            node(Opcode::FloatPlane, vec![16], vec![raw()]),
            node(Opcode::Delta, vec![3, 1], vec![raw()]),
            node(Opcode::Delta, vec![4, 0], vec![raw()]),
            node(Opcode::ZigZag, vec![0], vec![raw()]),
            node(Opcode::ZigZag, vec![3], vec![raw()]),
            node(Opcode::XorPrev, vec![0], vec![raw()]),
            node(Opcode::XorPrev, vec![65], vec![raw()]),
            node(Opcode::Bitpack, vec![0], vec![raw()]),
            node(Opcode::Bitpack, vec![3], vec![raw()]),
            node(Opcode::Bitpack, vec![8], vec![raw()]),
            node(Opcode::YCoCgR, vec![1], vec![raw()]),
            node(Opcode::YCoCgR, vec![5], vec![raw()]),
            node(Opcode::ContextRans, vec![3], vec![raw()]),
            node(Opcode::ContextRans, vec![255], vec![raw()]),
            node(Opcode::Paeth2D, vec![0, 4, 0, 0, 0, 0], vec![raw(), raw()]),
            node(Opcode::Paeth2D, vec![3, 0, 0, 0, 0, 0], vec![raw(), raw()]),
            node(Opcode::Paeth2D, vec![3, 4, 0, 0, 0, 2], vec![raw(), raw()]),
            DagNode {
                op: Opcode::DctSpatial,
                out_len: 128,
                params: vec![0, 0, 1, 0],
                inputs: vec![raw(); 5],
            },
            DagNode {
                op: Opcode::DctSpatial,
                out_len: 128,
                params: vec![1, 0, 0, 0],
                inputs: vec![raw(); 5],
            },
            DagNode {
                op: Opcode::DctSpatial,
                out_len: 64,
                params: vec![1, 0, 1, 0],
                inputs: vec![raw(); 5],
            },
            DagNode {
                op: Opcode::DctSpatial,
                out_len: 128,
                params: vec![0xFF, 0xFF, 0xFF, 0xFF],
                inputs: vec![raw(); 5],
            },
            node(Opcode::FieldLz, vec![2, 3], vec![raw(); 5]),
        ];
        for n in bad {
            let r = DagRecipe { nodes: vec![n] };
            assert!(r.verify(4).is_err(), "should reject {:?}", r.nodes[0]);
        }
    }

    #[test]
    fn frame_id_reservation_m2() {
        assert_eq!(PZM_INDEX_FRAME_ID, 0xFFFF_FFFF);
        assert_eq!(crate::crypto::INDEX_FRAME_ID, PZM_INDEX_FRAME_ID);
        assert_eq!(validate_cluster_frame_id(0), Ok(0));
        assert_eq!(validate_cluster_frame_id(1), Ok(1));
        assert_eq!(validate_cluster_frame_id(0xFFFF_FFFE), Ok(0xFFFF_FFFE));
        assert!(matches!(
            validate_cluster_frame_id(PZM_INDEX_FRAME_ID),
            Err(IsaError::CorruptStream(_))
        ));
    }

    #[test]
    fn header_v1_and_flags_validation() {
        assert_eq!(validate_flags(0), Ok(0));
        assert_eq!(validate_flags(PZM_FLAG_ENCRYPTED), Ok(PZM_FLAG_ENCRYPTED));
        assert_eq!(validate_flags(PZM_FLAG_PARITY), Ok(PZM_FLAG_PARITY));
        assert_eq!(
            validate_flags(PZM_FLAG_EXT_FS_METADATA),
            Ok(PZM_FLAG_EXT_FS_METADATA)
        );
        assert_eq!(validate_flags(PZM_KNOWN_FLAGS), Ok(PZM_KNOWN_FLAGS));
        for bad_bit in [0x0000_0010u32, 0x0000_0020, 0x8000_0000, 0xFFFF_FFF0] {
            assert!(matches!(
                validate_flags(bad_bit),
                Err(IsaError::CorruptStream(_))
            ));
        }

        // Truncated headers.
        for len in 0..8 {
            assert_eq!(parse_header_v1(&vec![0u8; len]), Err(IsaError::UnexpectedEof));
        }
        // Bad magic.
        assert_eq!(
            parse_header_v1(b"PZM\x02\x00\x00\x00\x00"),
            Err(IsaError::InvalidMagic)
        );
        // Plain header.
        let mut plain = vec![];
        plain.extend_from_slice(&PZM_MAGIC_HEAD);
        plain.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            parse_header_v1(&plain),
            Ok(HeaderV1 {
                flags: 0,
                salt: None,
                argon2: None,
                data_offset: 8,
            })
        );
        // Parity + ext_fs header.
        let mut pf = vec![];
        pf.extend_from_slice(&PZM_MAGIC_HEAD);
        pf.extend_from_slice(&(PZM_FLAG_PARITY | PZM_FLAG_EXT_FS_METADATA).to_le_bytes());
        let h = parse_header_v1(&pf).unwrap();
        assert!(!h.is_encrypted());
        assert!(h.has_parity());
        assert!(h.has_ext_fs_metadata());
        assert_eq!(h.data_offset, 8);
        // Encrypted header truncated (< 24 bytes).
        let mut enc = vec![];
        enc.extend_from_slice(&PZM_MAGIC_HEAD);
        enc.extend_from_slice(&PZM_FLAG_ENCRYPTED.to_le_bytes());
        enc.extend_from_slice(&[0xAAu8; 15]);
        assert_eq!(parse_header_v1(&enc), Err(IsaError::UnexpectedEof));
        // Valid encrypted header (24 bytes).
        enc.push(0xAA);
        let h = parse_header_v1(&enc).unwrap();
        assert!(h.is_encrypted());
        assert_eq!(h.salt, Some([0xAAu8; 16]));
        assert_eq!(h.data_offset, 24);
        assert_eq!(h.argon2, None);
        // KDF flag without encryption is rejected.
        let mut bad = vec![];
        bad.extend_from_slice(&PZM_MAGIC_HEAD);
        bad.extend_from_slice(&PZM_FLAG_KDF_ARGON2ID.to_le_bytes());
        assert!(matches!(parse_header_v1(&bad), Err(IsaError::CorruptStream(_))));
        // Argon2id header round-trips; truncated params and absurd cost are rejected.
        let a = write_header_v1(PZM_FLAG_ENCRYPTED | PZM_FLAG_KDF_ARGON2ID, Some(&[7u8; 16]), Some(PZM_ARGON2_DEFAULT));
        assert_eq!(a.len(), 36);
        let h = parse_header_v1(&a).unwrap();
        assert_eq!((h.argon2, h.data_offset, h.salt), (Some(PZM_ARGON2_DEFAULT), 36, Some([7u8; 16])));
        assert_eq!(parse_header_v1(&a[..35]), Err(IsaError::UnexpectedEof));
        let mut huge = a.clone();
        huge[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(parse_header_v1(&huge), Err(IsaError::CorruptStream(_))));
        assert_eq!(write_header_v1(PZM_FLAG_ENCRYPTED, Some(&[0xAA; 16]), None), enc);
        // Unknown flags rejected.
        let mut bad = vec![];
        bad.extend_from_slice(&PZM_MAGIC_HEAD);
        bad.extend_from_slice(&0x0000_0010u32.to_le_bytes());
        assert!(matches!(
            parse_header_v1(&bad),
            Err(IsaError::CorruptStream(_))
        ));
    }

    #[test]
    fn decode_and_verify_with_limits_enforcement() {
        let def = DecodeLimits::default();
        assert_eq!(def.max_working_set, MAX_CLUSTER_WORKING_SET);
        assert_eq!(def.max_dag_nodes, MAX_DAG_NODES);
        assert_eq!(def.max_node_inputs, MAX_NODE_INPUTS);
        let strict = DecodeLimits::strict_untrusted();
        assert!(strict.max_working_set < def.max_working_set);
        assert!(strict.max_recipe_bytes < def.max_recipe_bytes);
        assert!(strict.max_file_count < def.max_file_count);
        assert!(strict.max_index_bytes < def.max_index_bytes);
        assert!(strict.max_path_bytes < def.max_path_bytes);

        let r = DagRecipe {
            nodes: vec![
                DagNode {
                    op: Opcode::Identity,
                    out_len: 1024,
                    params: vec![],
                    inputs: vec![InputRef::RawSlice { offset: 0, len: 1024 }],
                },
                DagNode {
                    op: Opcode::Identity,
                    out_len: 1024,
                    params: vec![],
                    inputs: vec![InputRef::Node(0)],
                },
            ],
        };
        let mut enc = Vec::new();
        r.encode(&mut enc);

        // Working set cap.
        let mut lim = def;
        lim.max_working_set = 2047;
        assert!(matches!(
            r.verify_with_limits(1024, &lim),
            Err(IsaError::WorkingSetExceeded { total: 2048, limit: 2047 })
        ));
        lim.max_working_set = 2048;
        assert_eq!(r.verify_with_limits(1024, &lim), Ok(2048));

        // Node cap.
        let mut lim = def;
        lim.max_dag_nodes = 1;
        let mut cur = 0;
        assert!(matches!(
            DagRecipe::decode_with_limits(&enc, &mut cur, &lim),
            Err(IsaError::TooManyNodes(2))
        ));
        assert!(matches!(
            r.verify_with_limits(1024, &lim),
            Err(IsaError::TooManyNodes(2))
        ));

        // Input cap.
        let sj = DagRecipe {
            nodes: vec![node(Opcode::SplitJoin, vec![], vec![raw(), raw(), raw()])],
        };
        let mut sj_enc = Vec::new();
        sj.encode(&mut sj_enc);
        let mut lim = def;
        lim.max_node_inputs = 2;
        let mut cur = 0;
        assert!(matches!(
            DagRecipe::decode_with_limits(&sj_enc, &mut cur, &lim),
            Err(IsaError::TooManyInputs(3))
        ));
        assert!(matches!(
            sj.verify_with_limits(4, &lim),
            Err(IsaError::TooManyInputs(3))
        ));

        // Recipe byte budget.
        let mut lim = def;
        lim.max_recipe_bytes = enc.len() - 1;
        let mut cur = 0;
        assert!(matches!(
            DagRecipe::decode_with_limits(&enc, &mut cur, &lim),
            Err(IsaError::CorruptStream(_))
        ));
        lim.max_recipe_bytes = enc.len();
        let mut cur = 0;
        assert_eq!(DagRecipe::decode_with_limits(&enc, &mut cur, &lim).unwrap(), r);

        // Varint byte limit.
        let mut lim = def;
        lim.max_varint_bytes = 1;
        let mut cur = 0;
        assert!(matches!(
            DagRecipe::decode_with_limits(&enc, &mut cur, &lim),
            Err(IsaError::CorruptStream(_))
        ));
        // out_len = 1024 needs 2 bytes, so max_varint_bytes = 2 accepts.
        lim.max_varint_bytes = 2;
        let mut cur = 0;
        assert!(DagRecipe::decode_with_limits(&enc, &mut cur, &lim).is_ok());

        // Huge param_len rejected before allocation under strict recipe budget.
        let mut evil = Vec::new();
        write_varint(1, &mut evil);
        evil.push(0);
        write_varint(4, &mut evil);
        write_varint(100_000, &mut evil);
        let mut cur = 0;
        assert!(matches!(
            DagRecipe::decode_with_limits(&evil, &mut cur, &strict),
            Err(IsaError::CorruptStream(_))
        ));
    }

    #[test]
    fn fuzz_mutation_50k_zero_panics() {
        // Deterministic xorshift64* PRNG for reproducible fuzzing inside #![no_std].
        let mut state: u64 = 0x505A_4D31_2026_1218;
        let mut next_u64 = || -> u64 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };

        let seed_recipe = DagRecipe {
            nodes: vec![
                DagNode {
                    op: Opcode::Rans4x8,
                    out_len: 16,
                    params: vec![],
                    inputs: vec![InputRef::RawSlice { offset: 0, len: 12 }],
                },
                DagNode {
                    op: Opcode::Delta,
                    out_len: 16,
                    params: vec![1, 1],
                    inputs: vec![InputRef::Node(0)],
                },
                DagNode {
                    op: Opcode::FloatPlane,
                    out_len: 16,
                    params: vec![4],
                    inputs: vec![InputRef::Node(1)],
                },
            ],
        };
        let mut seed_bytes = Vec::new();
        seed_recipe.encode(&mut seed_bytes);

        let mut seed_hdr = Vec::new();
        seed_hdr.extend_from_slice(&PZM_MAGIC_HEAD);
        seed_hdr.extend_from_slice(&PZM_FLAG_ENCRYPTED.to_le_bytes());
        seed_hdr.extend_from_slice(&[0x42u8; 16]);

        let limits = DecodeLimits::strict_untrusted();
        let mut buf = Vec::with_capacity(128);
        let mut accepted = 0usize;
        for i in 0..50_000usize {
            buf.clear();
            if (i & 3) == 0 {
                // Fresh random bytes.
                let len = (next_u64() % 96) as usize;
                for _ in 0..len {
                    buf.push((next_u64() & 0xFF) as u8);
                }
            } else {
                // Mutated seed recipe.
                buf.extend_from_slice(&seed_bytes);
                let flips = 1 + (next_u64() % 4) as usize;
                for _ in 0..flips {
                    let op = next_u64() % 4;
                    if op == 0 && !buf.is_empty() {
                        let idx = (next_u64() as usize) % buf.len();
                        buf[idx] ^= 1u8 << ((next_u64() % 8) as u8);
                    } else if op == 1 && !buf.is_empty() {
                        let idx = (next_u64() as usize) % buf.len();
                        buf[idx] = (next_u64() & 0xFF) as u8;
                    } else if op == 2 && buf.len() > 1 {
                        let new_len = (next_u64() as usize) % buf.len();
                        buf.truncate(new_len);
                    } else {
                        buf.push((next_u64() & 0xFF) as u8);
                    }
                }
            }

            let mut cur = 0;
            if let Ok(rec) = DagRecipe::decode_with_limits(&buf, &mut cur, &limits) {
                let payload_len = buf.len().saturating_sub(cur);
                if rec.verify_with_limits(payload_len, &limits).is_ok() {
                    accepted += 1;
                }
            }

            // Also mutate header bytes every iteration.
            let mut hbuf = seed_hdr.clone();
            let hlen = (next_u64() % 30) as usize;
            hbuf.truncate(hlen.min(hbuf.len()));
            if !hbuf.is_empty() {
                let idx = (next_u64() as usize) % hbuf.len();
                hbuf[idx] ^= (next_u64() & 0xFF) as u8;
            }
            let _ = parse_header_v1(&hbuf);
        }
        assert!(accepted < 50_000, "fuzz mutations should mostly be rejected");
    }

    fn hex_encode(bytes: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0F) as usize] as char);
        }
        s
    }

    fn hex_decode(s: &str) -> Vec<u8> {
        let b = s.as_bytes();
        (0..b.len() / 2)
            .map(|i| u8::from_str_radix(core::str::from_utf8(&b[i * 2..i * 2 + 2]).unwrap(), 16).unwrap())
            .collect()
    }

    pub(crate) fn build_conformance_vectors_json() -> String {
        use alloc::format;
        use crate::crypto::{
            aead_seal_frame, aead_seal_with_nonce, chacha20_block, frame_nonce, hmac_sha256,
            pbkdf2_hmac_sha256, pbkdf2_hmac_sha256_salt, poly1305_mac,
        };

        let mut out = String::new();
        out.push_str("{\n");
        out.push_str("  \"schema\": \"prism-conformance-vectors/1\",\n");
        out.push_str("  \"format_version\": \"1.2.0\",\n");
        out.push_str("  \"isa_opcodes\": 21,\n");

        // 1. Varint & ZigZag
        out.push_str("  \"varint\": {\n");
        let valid_varints: &[u64] = &[0, 1, 127, 128, 300, 16383, 16384, u32::MAX as u64, u64::MAX];
        out.push_str("    \"valid\": [\n");
        for (i, &v) in valid_varints.iter().enumerate() {
            let mut b = Vec::new();
            write_varint(v, &mut b);
            let mut cur = 0;
            assert_eq!(read_varint(&b, &mut cur).unwrap(), v);
            let comma = if i + 1 == valid_varints.len() { "" } else { "," };
            out.push_str(&format!(
                "      {{ \"value\": {}, \"hex\": \"{}\" }}{}\n",
                v,
                hex_encode(&b),
                comma
            ));
        }
        out.push_str("    ],\n");
        let invalid_varints: &[(&str, &str)] = &[
            ("overlong_zero_2b", "8000"),
            ("overlong_one_2b", "8100"),
            ("overlong_zero_3b", "808000"),
            ("overflow_10th_byte_bit64", "80808080808080808002"),
            ("overflow_11_bytes", "8080808080808080808100"),
            ("truncated_continuation", "80"),
        ];
        out.push_str("    \"invalid\": [\n");
        for (i, &(name, hx)) in invalid_varints.iter().enumerate() {
            let b = hex_decode(hx);
            let mut cur = 0;
            assert!(read_varint(&b, &mut cur).is_err(), "expected invalid varint {name}");
            let comma = if i + 1 == invalid_varints.len() { "" } else { "," };
            out.push_str(&format!(
                "      {{ \"name\": \"{}\", \"hex\": \"{}\" }}{}\n",
                name, hx, comma
            ));
        }
        out.push_str("    ],\n");
        let zigzag_vals: &[i64] = &[0, -1, 1, -2, 2, -2147483648, 2147483647, i64::MIN, i64::MAX];
        out.push_str("    \"zigzag\": [\n");
        for (i, &s) in zigzag_vals.iter().enumerate() {
            let u = zig_zag_encode(s);
            assert_eq!(zig_zag_decode(u), s);
            let comma = if i + 1 == zigzag_vals.len() { "" } else { "," };
            out.push_str(&format!(
                "      {{ \"signed\": {}, \"unsigned\": {} }}{}\n",
                s, u, comma
            ));
        }
        out.push_str("    ]\n");
        out.push_str("  },\n");

        // 2. Header v1
        out.push_str("  \"header_v1\": {\n");
        let enc_salt = [0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10];
        let hdr_valid: Vec<(&str, Vec<u8>, u32, usize, Option<&[u8]>)> = vec![
            ("plain", [PZM_MAGIC_HEAD.as_slice(), &0u32.to_le_bytes()].concat(), 0, 8, None),
            ("parity", [PZM_MAGIC_HEAD.as_slice(), &PZM_FLAG_PARITY.to_le_bytes()].concat(), PZM_FLAG_PARITY, 8, None),
            ("ext_fs", [PZM_MAGIC_HEAD.as_slice(), &PZM_FLAG_EXT_FS_METADATA.to_le_bytes()].concat(), PZM_FLAG_EXT_FS_METADATA, 8, None),
            ("encrypted", [PZM_MAGIC_HEAD.as_slice(), &PZM_FLAG_ENCRYPTED.to_le_bytes(), enc_salt.as_slice()].concat(), PZM_FLAG_ENCRYPTED, 24, Some(&enc_salt)),
            ("encrypted_argon2id", write_header_v1(PZM_FLAG_ENCRYPTED | PZM_FLAG_KDF_ARGON2ID, Some(&enc_salt), Some(PZM_ARGON2_DEFAULT)), PZM_FLAG_ENCRYPTED | PZM_FLAG_KDF_ARGON2ID, 36, Some(&enc_salt)),
            ("all_flags", write_header_v1(PZM_KNOWN_FLAGS, Some(&enc_salt), Some(PZM_ARGON2_DEFAULT)), PZM_KNOWN_FLAGS, 36, Some(&enc_salt)),
        ];
        out.push_str("    \"valid\": [\n");
        for (i, (name, raw, flags, data_off, salt)) in hdr_valid.iter().enumerate() {
            let parsed = parse_header_v1(raw).unwrap();
            assert_eq!(parsed.flags, *flags);
            assert_eq!(parsed.data_offset, *data_off);
            let salt_json = match salt {
                Some(s) => format!("\"{}\"", hex_encode(s)),
                None => String::from("null"),
            };
            let comma = if i + 1 == hdr_valid.len() { "" } else { "," };
            out.push_str(&format!(
                "      {{ \"name\": \"{}\", \"hex\": \"{}\", \"flags\": {}, \"data_offset\": {}, \"salt_hex\": {} }}{}\n",
                name,
                hex_encode(raw),
                flags,
                data_off,
                salt_json,
                comma
            ));
        }
        out.push_str("    ],\n");
        let hdr_invalid: Vec<(&str, Vec<u8>)> = vec![
            ("truncated_7b", vec![0x50, 0x5a, 0x4d, 0x01, 0x00, 0x00, 0x00]),
            ("bad_magic_v2", [b"PZM\x02".as_slice(), &0u32.to_le_bytes()].concat()),
            ("encrypted_truncated_23b", [PZM_MAGIC_HEAD.as_slice(), &PZM_FLAG_ENCRYPTED.to_le_bytes(), &enc_salt[..15]].concat()),
            ("argon2id_without_encryption", [PZM_MAGIC_HEAD.as_slice(), &PZM_FLAG_KDF_ARGON2ID.to_le_bytes()].concat()),
            ("argon2id_truncated_35b", write_header_v1(PZM_FLAG_ENCRYPTED | PZM_FLAG_KDF_ARGON2ID, Some(&enc_salt), Some(PZM_ARGON2_DEFAULT))[..35].to_vec()),
            ("argon2id_memory_too_large", write_header_v1(PZM_FLAG_ENCRYPTED | PZM_FLAG_KDF_ARGON2ID, Some(&enc_salt), Some(argon2::Argon2Params { m_kib: argon2::Argon2Params::MAX_M_KIB + 1, t_cost: 3, lanes: 4 }))),
            ("unknown_flag_0x10", [PZM_MAGIC_HEAD.as_slice(), &0x0000_0010u32.to_le_bytes()].concat()),
            ("unknown_flag_msb", [PZM_MAGIC_HEAD.as_slice(), &0x8000_0000u32.to_le_bytes()].concat()),
        ];
        out.push_str("    \"invalid\": [\n");
        for (i, (name, raw)) in hdr_invalid.iter().enumerate() {
            assert!(parse_header_v1(raw).is_err(), "expected invalid header {name}");
            let comma = if i + 1 == hdr_invalid.len() { "" } else { "," };
            out.push_str(&format!(
                "      {{ \"name\": \"{}\", \"hex\": \"{}\" }}{}\n",
                name,
                hex_encode(raw),
                comma
            ));
        }
        out.push_str("    ]\n");
        out.push_str("  },\n");

        // 3. Integrity primitives: CRC32, Adler32, SHA-256
        out.push_str("  \"integrity\": {\n");
        let inputs: &[(&str, &[u8])] = &[
            ("empty", b""),
            ("123456789", b"123456789"),
            ("Wikipedia", b"Wikipedia"),
            ("abc", b"abc"),
        ];
        out.push_str("    \"crc32_ieee\": [\n");
        for (i, &(name, data)) in inputs[..3].iter().enumerate() {
            let comma = if i + 1 == 3 { "" } else { "," };
            out.push_str(&format!(
                "      {{ \"input_ascii\": \"{}\", \"hex_u32\": \"{:08x}\" }}{}\n",
                name,
                crc32_ieee(data),
                comma
            ));
        }
        out.push_str("    ],\n");
        out.push_str("    \"adler32\": [\n");
        for (i, &(name, data)) in inputs[..3].iter().enumerate() {
            let comma = if i + 1 == 3 { "" } else { "," };
            out.push_str(&format!(
                "      {{ \"input_ascii\": \"{}\", \"hex_u32\": \"{:08x}\" }}{}\n",
                name,
                adler32(data),
                comma
            ));
        }
        out.push_str("    ],\n");
        let sha_inputs: &[(&str, &[u8])] = &[
            ("empty", b""),
            ("abc", b"abc"),
            ("fips_56b", b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        ];
        out.push_str("    \"sha256\": [\n");
        for (i, &(name, data)) in sha_inputs.iter().enumerate() {
            let comma = if i + 1 == sha_inputs.len() { "" } else { "," };
            out.push_str(&format!(
                "      {{ \"name\": \"{}\", \"input_hex\": \"{}\", \"digest_hex\": \"{}\" }}{}\n",
                name,
                hex_encode(data),
                hex_sha256(&sha256(data)),
                comma
            ));
        }
        out.push_str("    ]\n");
        out.push_str("  },\n");

        // 4. Cryptography vectors
        out.push_str("  \"crypto\": {\n");
        let ch_key: [u8; 32] = hex_decode("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f").try_into().unwrap();
        let ch_nonce: [u8; 12] = hex_decode("000000090000004a00000000").try_into().unwrap();
        let ch_block = chacha20_block(&ch_key, 1, &ch_nonce);
        out.push_str(&format!(
            "    \"chacha20_block_rfc8439_2_3_2\": {{\n      \"key_hex\": \"{}\",\n      \"counter\": 1,\n      \"nonce_hex\": \"{}\",\n      \"block_hex\": \"{}\"\n    }},\n",
            hex_encode(&ch_key),
            hex_encode(&ch_nonce),
            hex_encode(&ch_block)
        ));

        let p_key: [u8; 32] = hex_decode("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b").try_into().unwrap();
        let p_msg = b"Cryptographic Forum Research Group";
        let p_tag = poly1305_mac(&p_key, p_msg);
        out.push_str(&format!(
            "    \"poly1305_rfc8439_2_5_2\": {{\n      \"key_hex\": \"{}\",\n      \"msg_hex\": \"{}\",\n      \"tag_hex\": \"{}\"\n    }},\n",
            hex_encode(&p_key),
            hex_encode(p_msg),
            hex_encode(&p_tag)
        ));

        let mut rfc_tag = [0u8; 32];
        argon2::argon2id(&[1u8; 32], &[2u8; 16], &[3u8; 8], &[4u8; 12], argon2::Argon2Params { m_kib: 32, t_cost: 3, lanes: 4 }, &mut rfc_tag).unwrap();
        let kdf_hdr = parse_header_v1(&write_header_v1(PZM_FLAG_ENCRYPTED | PZM_FLAG_KDF_ARGON2ID, Some(&enc_salt), Some(argon2::Argon2Params { m_kib: 64, t_cost: 1, lanes: 1 }))).unwrap();
        let kdf_key = kdf_hdr.derive_key(b"password").unwrap().unwrap();
        out.push_str(&format!(
            "    \"argon2id_rfc9106_5_3\": {{\n      \"password_hex\": \"{}\",\n      \"salt_hex\": \"{}\",\n      \"secret_hex\": \"{}\",\n      \"ad_hex\": \"{}\",\n      \"m_kib\": 32,\n      \"t_cost\": 3,\n      \"lanes\": 4,\n      \"tag_hex\": \"{}\"\n    }},\n",
            hex_encode(&[1u8; 32]),
            hex_encode(&[2u8; 16]),
            hex_encode(&[3u8; 8]),
            hex_encode(&[4u8; 12]),
            hex_encode(&rfc_tag)
        ));
        out.push_str(&format!(
            "    \"pzm_argon2id_archive_key\": {{\n      \"password_ascii\": \"password\",\n      \"salt_hex\": \"{}\",\n      \"ad_ascii\": \"PZM1-KDF\",\n      \"m_kib\": 64,\n      \"t_cost\": 1,\n      \"lanes\": 1,\n      \"key_hex\": \"{}\"\n    }},\n",
            hex_encode(&enc_salt),
            hex_encode(&kdf_key)
        ));

        let a_key: [u8; 32] = hex_decode("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f").try_into().unwrap();
        let a_nonce: [u8; 12] = hex_decode("070000004041424344454647").try_into().unwrap();
        let a_aad = hex_decode("50515253c0c1c2c3c4c5c6c7");
        let a_pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let a_sealed = aead_seal_with_nonce(&a_key, &a_nonce, &a_aad, a_pt);
        out.push_str(&format!(
            "    \"aead_rfc8439_a5_1\": {{\n      \"key_hex\": \"{}\",\n      \"nonce_hex\": \"{}\",\n      \"aad_hex\": \"{}\",\n      \"plaintext_hex\": \"{}\",\n      \"ciphertext_hex\": \"{}\",\n      \"tag_hex\": \"{}\"\n    }},\n",
            hex_encode(&a_key),
            hex_encode(&a_nonce),
            hex_encode(&a_aad),
            hex_encode(a_pt),
            hex_encode(&a_sealed[..a_sealed.len() - 16]),
            hex_encode(&a_sealed[a_sealed.len() - 16..])
        ));

        let h1_key = [0x0bu8; 20];
        let h1_data = b"Hi There";
        let h6_key = [0xaau8; 131];
        let h6_data = b"Test Using Larger Than Block-Size Key - Hash Key First";
        out.push_str(&format!(
            "    \"hmac_sha256_rfc4231\": [\n      {{ \"case\": 1, \"key_hex\": \"{}\", \"data_hex\": \"{}\", \"mac_hex\": \"{}\" }},\n      {{ \"case\": 6, \"key_hex\": \"{}\", \"data_hex\": \"{}\", \"mac_hex\": \"{}\" }}\n    ],\n",
            hex_encode(&h1_key),
            hex_encode(h1_data),
            hex_encode(&hmac_sha256(&h1_key, h1_data)),
            hex_encode(&h6_key),
            hex_encode(h6_data),
            hex_encode(&hmac_sha256(&h6_key, h6_data))
        ));

        let salt16: [u8; 16] = *b"saltsaltsaltsalt";
        out.push_str(&format!(
            "    \"pbkdf2_hmac_sha256\": [\n      {{ \"password_ascii\": \"password\", \"salt_ascii\": \"salt\", \"iterations\": 1, \"dk_hex\": \"{}\" }},\n      {{ \"password_ascii\": \"password\", \"salt_ascii\": \"salt\", \"iterations\": 2, \"dk_hex\": \"{}\" }},\n      {{ \"password_ascii\": \"password\", \"salt_ascii\": \"salt\", \"iterations\": 4096, \"dk_hex\": \"{}\" }},\n      {{ \"password_ascii\": \"password\", \"salt_ascii\": \"saltsaltsaltsalt\", \"iterations\": 1, \"dk_hex\": \"{}\" }},\n      {{ \"password_ascii\": \"password\", \"salt_ascii\": \"saltsaltsaltsalt\", \"iterations\": 2, \"dk_hex\": \"{}\" }}\n    ],\n",
            hex_encode(&pbkdf2_hmac_sha256_salt(b"password", b"salt", 1)),
            hex_encode(&pbkdf2_hmac_sha256_salt(b"password", b"salt", 2)),
            hex_encode(&pbkdf2_hmac_sha256_salt(b"password", b"salt", 4096)),
            hex_encode(&pbkdf2_hmac_sha256(b"password", &salt16, 1)),
            hex_encode(&pbkdf2_hmac_sha256(b"password", &salt16, 2))
        ));

        let f_key = pbkdf2_hmac_sha256(b"password", &salt16, 2);
        let f_pt = b"prism-v1-conformance";
        let f_cluster_sealed = aead_seal_frame(&f_key, 0, PZM_AAD_CLUSTER, f_pt);
        let f_index_sealed = aead_seal_frame(&f_key, PZM_INDEX_FRAME_ID, PZM_AAD_INDEX, f_pt);
        out.push_str(&format!(
            "    \"prism_framing\": {{\n      \"aad_cluster_ascii\": \"PZM1-CLUSTER\",\n      \"aad_cluster_hex\": \"{}\",\n      \"aad_index_ascii\": \"PZM1-INDEX\",\n      \"aad_index_hex\": \"{}\",\n      \"index_frame_id\": {},\n      \"parity_magic_hex\": \"{}\",\n      \"pbkdf2_default_iters\": {},\n      \"frame_nonces\": [\n        {{ \"frame_id\": 0, \"nonce_hex\": \"{}\" }},\n        {{ \"frame_id\": 1, \"nonce_hex\": \"{}\" }},\n        {{ \"frame_id\": 42, \"nonce_hex\": \"{}\" }},\n        {{ \"frame_id\": {}, \"nonce_hex\": \"{}\" }}\n      ],\n      \"cluster_frame_sample\": {{\n        \"key_hex\": \"{}\",\n        \"frame_id\": 0,\n        \"plaintext_hex\": \"{}\",\n        \"sealed_hex\": \"{}\"\n      }},\n      \"index_frame_sample\": {{\n        \"key_hex\": \"{}\",\n        \"frame_id\": {},\n        \"plaintext_hex\": \"{}\",\n        \"sealed_hex\": \"{}\"\n      }}\n    }}\n",
            hex_encode(PZM_AAD_CLUSTER),
            hex_encode(PZM_AAD_INDEX),
            PZM_INDEX_FRAME_ID,
            hex_encode(&PZM_PARITY_MAGIC),
            PZM_PBKDF2_ITERS,
            hex_encode(&frame_nonce(0)),
            hex_encode(&frame_nonce(1)),
            hex_encode(&frame_nonce(42)),
            PZM_INDEX_FRAME_ID,
            hex_encode(&frame_nonce(PZM_INDEX_FRAME_ID)),
            hex_encode(&f_key),
            hex_encode(f_pt),
            hex_encode(&f_cluster_sealed),
            hex_encode(&f_key),
            PZM_INDEX_FRAME_ID,
            hex_encode(f_pt),
            hex_encode(&f_index_sealed)
        ));
        out.push_str("  },\n");

        // 5. DAG recipe encodings (valid minimal recipes for all 21 opcodes + invalid cases)
        out.push_str("  \"dag_recipes\": {\n");
        let r_raw = InputRef::RawSlice { offset: 0, len: 4 };
        let valid_recipes: Vec<(&str, DagRecipe, usize)> = vec![
            ("identity", DagRecipe { nodes: vec![node(Opcode::Identity, vec![], vec![r_raw])] }, 4),
            ("rans4x8", DagRecipe { nodes: vec![node(Opcode::Rans4x8, vec![], vec![r_raw])] }, 4),
            ("field_lz_mode0", DagRecipe { nodes: vec![node(Opcode::FieldLz, vec![], vec![r_raw; 4])] }, 4),
            ("field_lz_mode1", DagRecipe { nodes: vec![node(Opcode::FieldLz, vec![1], vec![r_raw; 5])] }, 4),
            ("field_lz_mode2_lex16", DagRecipe { nodes: vec![node(Opcode::FieldLz, vec![2, 1], vec![r_raw; 5])] }, 4),
            ("transpose_stride4", DagRecipe { nodes: vec![node(Opcode::Transpose, vec![4, 0], vec![r_raw])] }, 4),
            ("float_plane_f32", DagRecipe { nodes: vec![node(Opcode::FloatPlane, vec![4], vec![r_raw])] }, 4),
            ("delta_w1_s1", DagRecipe { nodes: vec![node(Opcode::Delta, vec![1, 1], vec![r_raw])] }, 4),
            ("zigzag_w4", DagRecipe { nodes: vec![node(Opcode::ZigZag, vec![4], vec![r_raw])] }, 4),
            ("xor_prev_s8", DagRecipe { nodes: vec![node(Opcode::XorPrev, vec![8], vec![r_raw])] }, 4),
            ("rle_zero", DagRecipe { nodes: vec![node(Opcode::RleZero, vec![], vec![r_raw])] }, 4),
            ("bitpack_2b", DagRecipe { nodes: vec![node(Opcode::Bitpack, vec![2], vec![r_raw])] }, 4),
            ("dict_gather", DagRecipe { nodes: vec![node(Opcode::DictGather, vec![], vec![r_raw, r_raw])] }, 4),
            ("split_join_2", DagRecipe { nodes: vec![node(Opcode::SplitJoin, vec![], vec![r_raw, r_raw])] }, 4),
            ("stitch_mask", DagRecipe { nodes: vec![node(Opcode::StitchMask, vec![], vec![r_raw; 7])] }, 4),
            ("paeth2d_rgb", DagRecipe { nodes: vec![node(Opcode::Paeth2D, vec![3, 12, 0, 0, 0, 0], vec![r_raw, r_raw])] }, 4),
            ("ycocgr_rgba", DagRecipe { nodes: vec![node(Opcode::YCoCgR, vec![4], vec![r_raw])] }, 4),
            ("bcj_x86", DagRecipe { nodes: vec![node(Opcode::BcjX86, vec![], vec![r_raw])] }, 4),
            ("bcj_arm64", DagRecipe { nodes: vec![node(Opcode::BcjArm64, vec![], vec![r_raw])] }, 4),
            ("replay_deflate", DagRecipe { nodes: vec![node(Opcode::ReplayDeflate, vec![], vec![r_raw, r_raw])] }, 4),
            ("context_rans_hi4", DagRecipe { nodes: vec![node(Opcode::ContextRans, vec![0], vec![r_raw])] }, 4),
            ("dct_spatial_1x1", DagRecipe { nodes: vec![DagNode { op: Opcode::DctSpatial, out_len: 128, params: vec![1, 0, 1, 0], inputs: vec![r_raw; 5] }] }, 4),
            ("dct_adaptive_1x1_q1", DagRecipe { nodes: vec![DagNode { op: Opcode::DctAdaptive, out_len: 128, params: { let mut p = vec![1, 0, 1, 0]; for _ in 0..64 { p.extend_from_slice(&[1, 0]); } p }, inputs: vec![r_raw] }] }, 4),
        ];
        out.push_str("    \"valid\": [\n");
        for (i, (name, rec, payload_len)) in valid_recipes.iter().enumerate() {
            let mut enc = Vec::new();
            rec.encode(&mut enc);
            let mut cur = 0;
            let dec = DagRecipe::decode_with_limits(&enc, &mut cur, &DecodeLimits::default()).unwrap();
            assert_eq!(cur, enc.len());
            assert_eq!(&dec, rec);
            let ws = dec.verify_with_limits(*payload_len, &DecodeLimits::default()).unwrap();
            let comma = if i + 1 == valid_recipes.len() { "" } else { "," };
            out.push_str(&format!(
                "      {{ \"name\": \"{}\", \"opcode\": {}, \"payload_len\": {}, \"working_set\": {}, \"hex\": \"{}\" }}{}\n",
                name,
                rec.nodes[0].op as u8,
                payload_len,
                ws,
                hex_encode(&enc),
                comma
            ));
        }
        out.push_str("    ],\n");

        // Invalid recipe cases (both decode-stage and verify-stage rejections).
        let mut inv_too_many_nodes = Vec::new();
        write_varint((MAX_DAG_NODES + 1) as u64, &mut inv_too_many_nodes);

        let mut inv_too_many_inputs = Vec::new();
        write_varint(1, &mut inv_too_many_inputs);
        inv_too_many_inputs.push(Opcode::SplitJoin as u8);
        write_varint(4, &mut inv_too_many_inputs);
        write_varint(0, &mut inv_too_many_inputs);
        write_varint((MAX_NODE_INPUTS + 1) as u64, &mut inv_too_many_inputs);

        let mut inv_param_overflow = Vec::new();
        write_varint(1, &mut inv_param_overflow);
        inv_param_overflow.push(Opcode::Identity as u8);
        write_varint(4, &mut inv_param_overflow);
        write_varint(u64::MAX, &mut inv_param_overflow);

        let inv_bad_opcode = vec![1u8, 0x15u8];

        let mut inv_cycle = Vec::new();
        DagRecipe {
            nodes: vec![DagNode {
                op: Opcode::Identity,
                out_len: 4,
                params: vec![],
                inputs: vec![InputRef::Node(0)],
            }],
        }
        .encode(&mut inv_cycle);

        let mut inv_ws_overflow = Vec::new();
        DagRecipe {
            nodes: vec![
                DagNode { op: Opcode::Identity, out_len: u32::MAX, params: vec![], inputs: vec![r_raw] },
                DagNode { op: Opcode::Identity, out_len: u32::MAX, params: vec![], inputs: vec![InputRef::Node(0)] },
            ],
        }
        .encode(&mut inv_ws_overflow);

        let mut inv_bad_param_len = Vec::new();
        DagRecipe {
            nodes: vec![node(Opcode::FloatPlane, vec![], vec![r_raw])],
        }
        .encode(&mut inv_bad_param_len);

        let mut inv_bad_param_domain_bitpack = Vec::new();
        DagRecipe {
            nodes: vec![node(Opcode::Bitpack, vec![3], vec![r_raw])],
        }
        .encode(&mut inv_bad_param_domain_bitpack);

        let mut inv_bad_param_domain_float = Vec::new();
        DagRecipe {
            nodes: vec![node(Opcode::FloatPlane, vec![2], vec![r_raw])],
        }
        .encode(&mut inv_bad_param_domain_float);

        let mut inv_bad_param_domain_dct = Vec::new();
        DagRecipe {
            nodes: vec![DagNode { op: Opcode::DctSpatial, out_len: 128, params: vec![0, 0, 1, 0], inputs: vec![r_raw; 5] }],
        }
        .encode(&mut inv_bad_param_domain_dct);

        let mut inv_bad_param_len_dct_adaptive = Vec::new();
        DagRecipe {
            nodes: vec![DagNode { op: Opcode::DctAdaptive, out_len: 128, params: vec![1, 0, 1, 0], inputs: vec![r_raw] }],
        }
        .encode(&mut inv_bad_param_len_dct_adaptive);

        let mut inv_bad_param_domain_fieldlz = Vec::new();
        DagRecipe {
            nodes: vec![node(Opcode::FieldLz, vec![2, 3], vec![r_raw; 5])],
        }
        .encode(&mut inv_bad_param_domain_fieldlz);

        let invalid_recipes: Vec<(&str, &str, Vec<u8>, usize)> = vec![
            ("empty_dag", "decode", vec![0x00], 4),
            ("unknown_opcode_0x15", "decode", inv_bad_opcode, 4),
            ("too_many_nodes", "decode", inv_too_many_nodes, 4),
            ("too_many_inputs", "decode", inv_too_many_inputs, 4),
            ("param_len_u64_max", "decode", inv_param_overflow, 4),
            ("self_cycle", "verify", inv_cycle, 4),
            ("working_set_overflow", "verify", inv_ws_overflow, 4),
            ("bad_param_len_float_plane", "verify", inv_bad_param_len, 4),
            ("bad_param_domain_bitpack_3", "verify", inv_bad_param_domain_bitpack, 4),
            ("bad_param_domain_float_2", "verify", inv_bad_param_domain_float, 4),
            ("bad_param_domain_dct_zero_w", "verify", inv_bad_param_domain_dct, 4),
            ("bad_param_len_dct_adaptive", "verify", inv_bad_param_len_dct_adaptive, 4),
            ("bad_param_domain_fieldlz_ctx3", "verify", inv_bad_param_domain_fieldlz, 4),
        ];
        out.push_str("    \"invalid\": [\n");
        for (i, (name, stage, raw, payload_len)) in invalid_recipes.iter().enumerate() {
            let mut cur = 0;
            let res = DagRecipe::decode_with_limits(raw, &mut cur, &DecodeLimits::default())
                .and_then(|rec| rec.verify_with_limits(*payload_len, &DecodeLimits::default()));
            assert!(res.is_err(), "expected invalid recipe {name}");
            let comma = if i + 1 == invalid_recipes.len() { "" } else { "," };
            out.push_str(&format!(
                "      {{ \"name\": \"{}\", \"stage\": \"{}\", \"payload_len\": {}, \"hex\": \"{}\" }}{}\n",
                name,
                stage,
                payload_len,
                hex_encode(raw),
                comma
            ));
        }
        out.push_str("    ]\n");
        out.push_str("  }\n");
        out.push_str("}\n");
        out
    }

    #[test]
    fn conformance_vectors_json_matches_implementation() {
        let generated = build_conformance_vectors_json();
        let on_disk = include_str!("../../../docs/conformance-vectors.json");
        assert_eq!(
            on_disk, generated,
            "docs/conformance-vectors.json drifted from prism-isa implementation"
        );
    }

    #[test]
    #[ignore]
    fn print_conformance_vectors_json() {
        extern crate std;
        std::println!("{}", build_conformance_vectors_json());
    }

    #[test]
    fn decode_rejects_unknown_opcode_and_bad_input_tag() {
        let mut buf = vec![1u8, 0x7f]; // count=1, opcode 0x7f unknown
        let mut cur = 0;
        assert_eq!(DagRecipe::decode(&buf, &mut cur), Err(IsaError::UnknownOpcode(0x7f)));
        buf.clear();
        write_varint(1, &mut buf); buf.push(0); write_varint(4, &mut buf);
        write_varint(0, &mut buf); write_varint(1, &mut buf); buf.push(9);
        let mut cur = 0;
        assert!(matches!(DagRecipe::decode(&buf, &mut cur), Err(IsaError::CorruptStream(_))));
    }

    #[test]
    fn verify_working_set_and_forward_ref() {
        // Sum overflow: two nodes out_len near u32::MAX must error, not wrap (debug panic / release wrap).
        let big = DagNode { op: Opcode::Identity, out_len: u32::MAX, params: vec![], inputs: vec![raw()] };
        let r = DagRecipe { nodes: vec![big.clone(), DagNode { op: Opcode::Identity, out_len: u32::MAX, params: vec![], inputs: vec![InputRef::Node(0)] }] };
        assert!(matches!(r.verify(4), Err(IsaError::WorkingSetExceeded { .. })));
        // Self-reference.
        let r = DagRecipe { nodes: vec![DagNode { op: Opcode::Identity, out_len: 1, params: vec![], inputs: vec![InputRef::Node(0)] }] };
        assert!(matches!(r.verify(4), Err(IsaError::CycleOrForwardRef { .. })));
    }
}
