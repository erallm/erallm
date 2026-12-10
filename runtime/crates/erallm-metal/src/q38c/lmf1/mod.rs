//! q38-8qd: Had128 + FRT1-g128 (89.4 MB) -> GPU Top-2048 -> Exact aff8 Rescore for 248k lm_head
//! Reference: big/research_radar/RADAR_R8.md & big/lmh38/src/lib.rs.
//!
//! Pipeline (fixed grids, ZERO CPU sync, handles BOTH greedy argmax AND Top-p/Top-K sampling via top_logits[2048]):
//!   1. k_had128      (20 TGs x 64 thr):    x_had = blkdiag(H_128)(sgn * x)
//!   2. k_frt1_scan   (970 TGs x 256 thr):  1-plane FRT1-g128 scan of all V=248,320 rows (89.4 MB coalesced!)
//!                                          5 K-blocks x 4 groups (8 KB float T[128][16] -> 4 TGs/core, zero K-split!)
//!                                          -> scores[V] (0.99 MB, SLC-hot) + tg_minmax[970]
//!      (Also provides k_frt1_scan_obc: 2 K-blocks x 10 groups using OBC halved half T[320][8] = 5 KB!)
//!   3. k_stats       (1 TG x 256 thr):     global [g_min, g_max, inv_scale] + zeroes hist[2048] & cnt[2]
//!   4. k_hist        (243 TGs x 256 thr):  2048-bin linear histogram of SLC-hot scores[V] (8 KB TG local hist)
//!   5. k_cutoff      (1 TG x 256 thr):     finds exact bucket b_cut, n_strict, n_tie for TOPK=2048
//!   6. k_compact     (243 TGs x 256 thr):  emits exact 2048 unique candidate row IDs into cand[2048]
//!   7. k_aff8_rescore(256 TGs x 256 thr):  8 simdgroups/TG, exact lmh38 `affrow` on 2048 rows (5.57 MB)
//!                                          -> top_logits[2048] + tg_best[256]
//!   8. k_argmax_final(1 TG x 256 thr):     final argmax over 256 TGs (ties -> lowest row)
//!
//! Also provides dense reference (`k_aff8_dense` + `k_argmax_dense`) using identical `affrow` arithmetic.
use crate::lmh38;
use std::fmt::Write;

pub const V: usize = 248320;
pub const D: usize = 2560;
pub const G128: usize = D / 128; // 20
pub const NG64: usize = D / 64; // 40
pub const TOPK: usize = 2048;
/// rows always rescored (largest FRT1 reconstruction error), after the TOPK candidates
pub const NF: usize = 256;
pub const NTG_SCAN: usize = V / 256; // 970
pub const NTG_HIST: usize = (V + 1023) / 1024; // 243
pub const NTG_RESCORE: usize = TOPK / 8; // 256
pub const NTG_DENSE: usize = 640;

mod frt1;
mod msl;
mod msl_argmax;
mod stq_head;
#[cfg(test)]
mod tests_argmax;
#[cfg(all(test, target_os = "macos"))]
mod tests_frt1_gpu;

pub use frt1::Frt1;
use frt1::{fwht128, sign128};
use metal::*;
use msl::scan_m;
pub use msl::{lmh_frt1_msl, lmh_frt1_msl_for, mmax_lm, MMAX_LM};
pub use msl_argmax::{
    k6_lm_argmax_msl, lm_argmax_batch_out_offs, lm_argmax_from_env, lm_argmax_kernel_name,
    lm_argmax_kernel_names, lm_argmax_partial_bytes, lm_argmax_uniform_x_stride,
    lmh_argmax_msl_for, validate_lm_argmax_shape, ENV_WAVE6_LM_ARGMAX, LM_ARGMAX_M_MAX,
    LM_ARGMAX_REDUCE, LM_ARGMAX_REDUCE_THREADS, LM_ARGMAX_THREADS, PART_BAD, PART_BYTES,
    PART_NO_FINITE,
};
pub use stq_head::StqLmHead;

/// the greedy lm_head of the drivers: lmh38 (certified exact pruning), FRT1 top-K + exact aff8 (Q38_LMH=frt1), or STQ-K6
pub enum Lm {
    L38(lmh38::Lmh38),
    F1(Frt1),
    Stq(StqLmHead),
}
impl Lm {
    pub fn encode(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        out: &BufferRef,
        out_off: u64,
    ) {
        match self {
            Lm::L38(l) => l.encode(e, x, x_off, out, out_off),
            Lm::F1(f) => f.encode(e, x, x_off, out, out_off),
            Lm::Stq(s) => s.encode(e, x, x_off, out, out_off),
        }
    }
    /// M = 1 MTP draft lm_head: STQ uses FRT1-g128 top-128 + exact STQ-K6 block rescore; aff8 delegates to `encode`.
    pub fn encode_draft(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        x_off: u64,
        out: &BufferRef,
        out_off: u64,
    ) {
        match self {
            Lm::Stq(s) => s.encode_draft(e, x, x_off, out, out_off),
            _ => self.encode(e, x, x_off, out, out_off),
        }
    }
    /// M tokens (x + xo[t] -> out + oo[t]): FRT1 shares one scan pass; STQ runs exact k_stq_k6_mma; lmh38 runs per token
    pub fn encode_m(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        xo: &[u64],
        out: &BufferRef,
        oo: &[u64],
    ) {
        match self {
            Lm::F1(f) if xo.len() >= 2 && !f.obc => f.encode_m(e, x, xo, out, oo),
            Lm::Stq(s) => s.encode_mg(e, x, xo, out, oo, None),
            _ => {
                for t in 0..xo.len() {
                    self.encode(e, x, xo[t], out, oo[t])
                }
            }
        }
    }
    pub fn encode_phat(&self, e: &ComputeCommandEncoderRef, out: &BufferRef, off: u64) {
        match self {
            Lm::F1(f) => f.encode_phat(e, out, off),
            Lm::Stq(s) => s.encode_phat(e, out, off),
            Lm::L38(_) => panic!("Q38_MTP_DYN needs Q38_LMH=frt1 or STQ lm_head"),
        }
    }
    /// encode_m with the R51 S2 gate (FRT1 and STQ; lmh38 runs unmasked)
    pub fn encode_mg(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &BufferRef,
        xo: &[u64],
        out: &BufferRef,
        oo: &[u64],
        gate: Option<(&BufferRef, &dyn Fn(usize, usize) -> Option<u64>)>,
    ) {
        match self {
            Lm::F1(f) if xo.len() >= 2 && !f.obc => f.encode_mg(e, x, xo, out, oo, gate),
            Lm::Stq(s) => s.encode_mg(e, x, xo, out, oo, gate),
            _ => self.encode_m(e, x, xo, out, oo),
        }
    }
}

/// Read a regular FRT1 cache file without following symlinks or blocking on FIFOs.
pub(super) fn read_cache_nofollow(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    use std::io::{Error, ErrorKind, Read};
    use std::os::unix::fs::OpenOptionsExt;

    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let meta = f.metadata()?;
    if !meta.file_type().is_file() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "FRT1 cache path is not a regular file",
        ));
    }
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    f.read_to_end(&mut buf)?;
    Ok(buf)
}

/// Atomically publish an FRT1 cache file via a sibling `O_EXCL | O_NOFOLLOW` file + `sync_all` + `rename`.
/// Refuses to overwrite an existing symlink or non-regular target and removes the sibling file on failure.
pub(super) fn write_cache_atomic(path: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind, Write};
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    let leaf = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "invalid FRT1 cache file name"))?;
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if !meta.file_type().is_file() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "FRT1 cache target must be a regular file (symlinks rejected)",
            ));
        }
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let pid = std::process::id();
    let mut created: Option<(std::path::PathBuf, std::fs::File)> = None;
    for _ in 0..32 {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = parent.join(format!(".{leaf}.{pid}.{seq}.part"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&cand)
        {
            Ok(file) => {
                created = Some((cand, file));
                break;
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    let (stage_path, mut file) = created.ok_or_else(|| {
        Error::new(
            ErrorKind::AlreadyExists,
            "failed to allocate unique FRT1 staging file",
        )
    })?;
    let publish = (|| -> std::io::Result<()> {
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&stage_path, path)?;
        Ok(())
    })();
    if publish.is_err() {
        let _ = std::fs::remove_file(&stage_path);
    }
    publish
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct ScratchDir(PathBuf);

    impl ScratchDir {
        fn new(tag: &str) -> Self {
            static ID: AtomicU64 = AtomicU64::new(0);
            let n = ID.fetch_add(1, Ordering::Relaxed);
            let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../target/ref_audit")
                .join(format!("lmf1_{tag}_{}_{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn frt1_supports_cfg_guards_hidden_dim_and_vocab() {
        assert!(Frt1::supports_cfg(
            &crate::model_cfg::ModelCfg::qwen38_125b()
        ));
        assert!(!Frt1::supports_cfg(&crate::model_cfg::ModelCfg::qwen4_35b()));
    }

    #[test]
    fn frt1_cache_atomic_write_and_nofollow_read_roundtrip() {
        let dir = ScratchDir::new("roundtrip");
        let path = dir.0.join("stq_lmh_frt1.bin");
        write_cache_atomic(&path, b"first-payload").unwrap();
        assert_eq!(read_cache_nofollow(&path).unwrap(), b"first-payload");
        write_cache_atomic(&path, b"updated-payload-bytes").unwrap();
        assert_eq!(
            read_cache_nofollow(&path).unwrap(),
            b"updated-payload-bytes"
        );
        let entries: Vec<_> = std::fs::read_dir(&dir.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["stq_lmh_frt1.bin"]);
    }

    #[test]
    fn frt1_cache_rejects_symlinks_on_read_and_write() {
        let dir = ScratchDir::new("symlink");
        let target = dir.0.join("real_target.bin");
        let link = dir.0.join("stq_lmh_frt1.bin");
        std::fs::write(&target, b"untouched-secret").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();

        assert!(read_cache_nofollow(&link).is_err());
        assert!(write_cache_atomic(&link, b"overwrite-attempt").is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"untouched-secret");
        assert!(std::fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink());
        let part_files: Vec<_> = std::fs::read_dir(&dir.0)
            .unwrap()
            .filter_map(|e| {
                let name = e.ok()?.file_name().to_string_lossy().into_owned();
                name.ends_with(".part").then_some(name)
            })
            .collect();
        assert!(part_files.is_empty(), "leftover part files: {part_files:?}");
    }

    #[test]
    fn f1v2_header_validates_magic_v_hash_d_and_length() {
        let (v, h, d) = (V, 0x0123_4567_89ab_cdefu64, D);
        let mut hdr = Vec::with_capacity(28);
        hdr.extend_from_slice(b"F1v2");
        hdr.extend_from_slice(&(v as u32).to_le_bytes());
        hdr.extend_from_slice(&h.to_le_bytes());
        hdr.extend_from_slice(&(d as u64).to_le_bytes());
        hdr.extend_from_slice(&[0xaa; 4]);
        assert!(frt1::validate_f1v2_header(&hdr, v, h, d, 28));
        assert!(!frt1::validate_f1v2_header(&hdr, v, h, d, 29));
        assert!(!frt1::validate_f1v2_header(&hdr, v + 1, h, d, 28));
        assert!(!frt1::validate_f1v2_header(&hdr, v, h ^ 1, d, 28));
        assert!(!frt1::validate_f1v2_header(&hdr, v, h, d + 128, 28));
        let mut bad_magic = hdr.clone();
        bad_magic[3] = b'1';
        assert!(!frt1::validate_f1v2_header(&bad_magic, v, h, d, 28));
    }
}
