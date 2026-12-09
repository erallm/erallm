//! Authoritative Layer-1 `FRT1-g128` (`stq_lmh_frt1.bin` / `stq_lmh_frt1_v2.bin`) shared primitives:
//! deterministic Rademacher [`sign128`], normalized [`fwht128`], FNV-1a weight checksums
//! ([`chk_stq_lm`], [`chk_aff8_lm`]), and native 24-byte `S1v1`/`S1v2` header codecs.
#![forbid(unsafe_code)]

use erallm_format::{FormatError, Result};

/// Metal `stq_lmh_frt1.bin` 24-byte header magic (`[magic:4, vocab:u32, chk:u64, hidden_dim:u64]`).
pub const FRT1_MAGIC_V1: &[u8; 4] = b"S1v1";
/// CUDA `stq_lmh_frt1_v2.bin` 24-byte header magic (`[magic:4, vocab:u32, chk:u64, hidden_dim:u64]`).
pub const FRT1_MAGIC_V2: &[u8; 4] = b"S1v2";
/// Hadamard transform block length (`g = 128`).
pub const FRT1_GROUP_SIZE: usize = 128;
/// Byte length of `S1v1` cache header (`4 + 4 + 8 + 8 = 24`, matching `stq_head.rs`).
pub const FRT1_HEADER_V1_BYTES: usize = 24;
/// Byte length of `S1v2` cache header (`4 + 4 + 8 + 8 = 24`, matching `frt1_draft_core.h`).
pub const FRT1_HEADER_V2_BYTES: usize = 24;

const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x100_0000_01b3;

/// Deterministic SplitMix64 Rademacher signs (`+/-1.0`) for one 128-element Hadamard block,
/// matching both `erallm-metal` (`lmf1`) and `erallm-cuda` (`frt1_draft_core.h`).
pub fn sign128() -> [f32; FRT1_GROUP_SIZE] {
    let mut z: u64 = 0x9E37_79B9_7F4A_7C15;
    std::array::from_fn(|_| {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = z;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        if (x ^ (x >> 31)) & 1 == 1 {
            1.0
        } else {
            -1.0
        }
    })
}

/// In-place orthonormal 128-point Fast Walsh-Hadamard Transform (`H_128 / sqrt(128)`),
/// bit-identical to `erallm-metal` (`lmf1`) and `erallm-cuda` (`frt1_draft_core.h`).
pub fn fwht128(v: &mut [f32; FRT1_GROUP_SIZE]) {
    let mut h = 1usize;
    while h < FRT1_GROUP_SIZE {
        for i in (0..FRT1_GROUP_SIZE).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (v[j], v[j + h]);
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let s = 1.0f32 / (FRT1_GROUP_SIZE as f32).sqrt();
    for x in v.iter_mut() {
        *x *= s;
    }
}

/// FNV-1a checksum over STQ `lm_head` trellis (`step 9973`), `suh` (all), and `svh` (`step 97`).
pub fn chk_stq_lm(tr: &[u16], suh: &[u16], svh: &[u16]) -> u64 {
    let mut h = FNV1A_OFFSET;
    for i in (0..tr.len()).step_by(9973) {
        h = (h ^ tr[i] as u64).wrapping_mul(FNV1A_PRIME);
    }
    for &v in suh {
        h = (h ^ v as u64).wrapping_mul(FNV1A_PRIME);
    }
    for i in (0..svh.len()).step_by(97) {
        h = (h ^ svh[i] as u64).wrapping_mul(FNV1A_PRIME);
    }
    h
}

/// FNV-1a checksum over affine-8 `lm_head` packed scales/biases (`step 997`) and codes (`step 9973`).
pub fn chk_aff8_lm(qs: &[u8], sb: &[u32]) -> u64 {
    let mut h = FNV1A_OFFSET;
    for i in (0..sb.len()).step_by(997) {
        h = (h ^ sb[i] as u64).wrapping_mul(FNV1A_PRIME);
    }
    for i in (0..qs.len()).step_by(9973) {
        h = (h ^ qs[i] as u64).wrapping_mul(FNV1A_PRIME);
    }
    h
}

/// Encode a 24-byte native FRT1 cache header: `[magic:4, vocab:u32 LE, chk:u64 LE, hidden_dim:u64 LE]`.
pub fn encode_frt1_header(
    magic: &[u8; 4],
    vocab: u32,
    chk: u64,
    hidden_dim: u64,
) -> [u8; FRT1_HEADER_V2_BYTES] {
    let mut out = [0u8; FRT1_HEADER_V2_BYTES];
    out[0..4].copy_from_slice(magic);
    out[4..8].copy_from_slice(&vocab.to_le_bytes());
    out[8..16].copy_from_slice(&chk.to_le_bytes());
    out[16..24].copy_from_slice(&hidden_dim.to_le_bytes());
    out
}

/// Decode and validate a 24-byte native FRT1 cache header `(vocab, chk, hidden_dim)`.
pub fn decode_frt1_header(buf: &[u8], expected_magic: &[u8; 4]) -> Result<(u32, u64, u64)> {
    if buf.len() < FRT1_HEADER_V2_BYTES {
        return Err(FormatError::Contract(format!(
            "FRT1 header truncated: {} < {FRT1_HEADER_V2_BYTES} bytes",
            buf.len()
        )));
    }
    if &buf[0..4] != expected_magic {
        return Err(FormatError::Contract(format!(
            "FRT1 header magic mismatch: got {:?}, expected {:?}",
            &buf[0..4],
            expected_magic
        )));
    }
    let vocab = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    let chk = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let hidden_dim = u64::from_le_bytes(buf[16..24].try_into().unwrap());
    Ok((vocab, chk, hidden_dim))
}

/// Encode a Metal `S1v1` 24-byte cache header (`[S1v1, vocab:u32, chk:u64, hidden_dim:u64]`).
pub fn encode_s1v1_header(vocab: u32, chk: u64, hidden_dim: u64) -> [u8; FRT1_HEADER_V1_BYTES] {
    encode_frt1_header(FRT1_MAGIC_V1, vocab, chk, hidden_dim)
}

/// Decode a Metal `S1v1` 24-byte cache header `(vocab, chk, hidden_dim)`.
pub fn decode_s1v1_header(buf: &[u8]) -> Result<(u32, u64, u64)> {
    decode_frt1_header(buf, FRT1_MAGIC_V1)
}

/// Encode a CUDA `S1v2` 24-byte cache header (`[S1v2, vocab:u32, chk:u64, hidden_dim:u64]`).
pub fn encode_s1v2_header(vocab: u32, chk: u64, hidden_dim: u64) -> [u8; FRT1_HEADER_V2_BYTES] {
    encode_frt1_header(FRT1_MAGIC_V2, vocab, chk, hidden_dim)
}

/// Decode a CUDA `S1v2` 24-byte cache header `(vocab, chk, hidden_dim)`.
pub fn decode_s1v2_header(buf: &[u8]) -> Result<(u32, u64, u64)> {
    decode_frt1_header(buf, FRT1_MAGIC_V2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign128_and_fwht128_match_cross_platform_involution() {
        let sg = sign128();
        assert!(sg.iter().all(|&x| x == 1.0 || x == -1.0));
        assert_eq!(sg[0], -1.0);
        let pos_count = sg.iter().filter(|&&x| x > 0.0).count();
        assert!(
            pos_count > 40 && pos_count < 88,
            "balanced signs: {pos_count}"
        );

        let orig: [f32; 128] = std::array::from_fn(|i| (i as f32 * 0.125) - 8.0);
        let mut v = orig;
        fwht128(&mut v);
        fwht128(&mut v);
        for (a, b) in orig.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-4, "fwht128 involution drift: {a} vs {b}");
        }
    }

    #[test]
    fn checksums_and_native_s1v1_s1v2_headers_match_literal_wire_bytes() {
        let tr = vec![0x1234u16; 10_000];
        let mut suh = vec![0x3C00u16; 128];
        let svh = vec![0x3800u16; 256];
        let h0 = chk_stq_lm(&tr, &suh, &svh);
        suh[17] ^= 1;
        assert_ne!(h0, chk_stq_lm(&tr, &suh, &svh));

        let aff0 = chk_aff8_lm(&[1u8; 20_000], &[2u32; 2_000]);
        assert_ne!(aff0, chk_aff8_lm(&[3u8; 20_000], &[2u32; 2_000]));

        // Literal wire bytes matching CUDA `frt1_draft_core.h:612-616` and Metal `stq_head.rs:165-169`:
        // magic("S1v2" / "S1v1"), vocab=248320 (0x0003_CA00), chk=0x0123_4567_89AB_CDEF, d=2048 (0x0800).
        let native_s1v2: [u8; 24] = [
            b'S', b'1', b'v', b'2', // magic
            0x00, 0xCA, 0x03, 0x00, // vocab = 248320 u32 LE
            0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01, // chk u64 LE
            0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // d = 2048 u64 LE
        ];
        let native_s1v1: [u8; 24] = [
            b'S', b'1', b'v', b'1', // magic
            0x00, 0xCA, 0x03, 0x00, // vocab = 248320 u32 LE
            0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01, // chk u64 LE
            0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // d = 2048 u64 LE
        ];
        assert_eq!(FRT1_HEADER_V1_BYTES, 24);
        assert_eq!(FRT1_HEADER_V2_BYTES, 24);
        assert_eq!(
            encode_s1v2_header(248_320, 0x0123_4567_89AB_CDEF, 2048),
            native_s1v2
        );
        assert_eq!(
            decode_s1v2_header(&native_s1v2).unwrap(),
            (248_320, 0x0123_4567_89AB_CDEF, 2048)
        );
        assert_eq!(
            encode_s1v1_header(248_320, 0x0123_4567_89AB_CDEF, 2048),
            native_s1v1
        );
        assert_eq!(
            decode_s1v1_header(&native_s1v1).unwrap(),
            (248_320, 0x0123_4567_89AB_CDEF, 2048)
        );
        assert!(decode_s1v2_header(&native_s1v1).is_err());
        assert!(decode_s1v1_header(&native_s1v2).is_err());
        assert!(decode_s1v2_header(&native_s1v2[..20]).is_err());
    }
}
