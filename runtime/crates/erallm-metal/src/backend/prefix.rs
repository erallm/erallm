//! Metal-specific hybrid prefix snapshot payload ([`MetalSnapshotFingerprint`],
//! [`MetalLayerSnapshot`], [`MetalMtpSnapshot`], [`MetalPrefixSnapshot`]) stored inside
//! shared Layer-1 [`erallm_runtime::engine::HybridPrefixCache`] (ADR-0004).

use erallm_runtime::{Result, RuntimeError};

/// Fixed byte length of QSA raw key ring (`[8][128]` FP32 = `4096 B`, matching `eng::IXR_BYTES`).
pub(crate) const SNAPSHOT_IXR_BYTES: usize = 8 * 128 * 4;

/// Complete architectural and KV/GDN runtime fingerprint guarding snapshot compatibility.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MetalSnapshotFingerprint {
    pub nl: usize,
    pub d: usize,
    pub h: usize,
    pub gdn_vh: usize,
    pub gdn_kd: usize,
    pub gdn_vd_head: usize,
    pub gdn_ch: usize,
    pub qsa_kvh: usize,
    pub qsa_hd: usize,
    pub kv_row_bytes: usize,
    pub kv_q: u32,
    pub kv16: bool,
    pub kvb_mtp: bool,
    pub qsa_on: bool,
    pub idx_hd: usize,
    pub idx_cr: usize,
    pub gdn_mode: Option<(String, usize, usize)>,
    pub has_mtp: bool,
    pub layer_is_gdn: Vec<bool>,
    pub layer_has_ple: Vec<bool>,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
impl MetalSnapshotFingerprint {
    pub(crate) fn gdn_state_bytes(&self) -> usize {
        self.gdn_vh * self.gdn_kd * self.gdn_vd_head * 4
    }

    pub(crate) fn gdn_conv_bytes(&self) -> usize {
        3 * self.gdn_ch * 4
    }

    pub(crate) fn ring_bytes(&self) -> usize {
        16 * self.h * 4
    }

    pub(crate) fn h0_bytes(&self) -> usize {
        self.h * 4
    }

    pub(crate) fn mtp_kv_row_bytes(&self) -> Option<usize> {
        if self.kvb_mtp {
            self.qsa_hd.checked_mul(if self.kv16 { 2 } else { 4 })
        } else {
            Some(self.kv_row_bytes)
        }
    }

    pub(crate) fn ik_bytes_for_len(&self, len: usize) -> usize {
        if self.qsa_on && self.idx_cr > 0 {
            (len / self.idx_cr) * self.idx_hd * 4
        } else {
            0
        }
    }

    pub(crate) fn ixr_bytes(&self) -> usize {
        if self.qsa_on {
            SNAPSHOT_IXR_BYTES
        } else {
            0
        }
    }

    /// Compute exact host-RAM payload bytes for a snapshot at `prefix_len` using checked
    /// arithmetic BEFORE any buffer allocation or Metal copy (M5).
    pub(crate) fn estimate_snapshot_bytes(&self, prefix_len: usize) -> Result<usize> {
        if prefix_len == 0 {
            return Err(RuntimeError::Runtime(
                "cannot estimate snapshot bytes for prefix_len=0".into(),
            ));
        }
        let ov = || RuntimeError::Runtime("Metal prefix snapshot byte size overflow".into());
        let gdn_state = self
            .gdn_vh
            .checked_mul(self.gdn_kd)
            .and_then(|n| n.checked_mul(self.gdn_vd_head))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(ov)?;
        let gdn_conv = self.gdn_ch.checked_mul(12).ok_or_else(ov)?;
        let gdn_layer = gdn_state.checked_add(gdn_conv).ok_or_else(ov)?;

        let kv_per_tensor = self
            .qsa_kvh
            .checked_mul(prefix_len)
            .and_then(|n| n.checked_mul(self.kv_row_bytes))
            .ok_or_else(ov)?;
        let kv_pair = kv_per_tensor.checked_mul(2).ok_or_else(ov)?;
        let ik_b = if self.qsa_on && self.idx_cr > 0 {
            (prefix_len / self.idx_cr)
                .checked_mul(self.idx_hd)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(ov)?
        } else {
            0
        };
        let attn_layer = kv_pair
            .checked_add(ik_b)
            .and_then(|n| n.checked_add(self.ixr_bytes()))
            .ok_or_else(ov)?;

        let mut total = 0usize;
        for &is_gdn in &self.layer_is_gdn {
            total = total
                .checked_add(if is_gdn { gdn_layer } else { attn_layer })
                .ok_or_else(ov)?;
        }
        let ring = self.h.checked_mul(64).ok_or_else(ov)?;
        let h0 = self.h.checked_mul(4).ok_or_else(ov)?;
        total = total
            .checked_add(ring)
            .and_then(|n| n.checked_add(h0))
            .ok_or_else(ov)?;

        if self.has_mtp {
            let mtp_len = prefix_len - 1;
            let mtp_row_b = self.mtp_kv_row_bytes().ok_or_else(ov)?;
            let mtp_kv = self
                .qsa_kvh
                .checked_mul(mtp_len)
                .and_then(|n| n.checked_mul(mtp_row_b))
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(ov)?;
            let mtp_ik = if self.qsa_on && self.idx_cr > 0 {
                (mtp_len / self.idx_cr)
                    .checked_mul(self.idx_hd)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(ov)?
            } else {
                0
            };
            total = total
                .checked_add(mtp_kv)
                .and_then(|n| n.checked_add(mtp_ik))
                .and_then(|n| n.checked_add(self.ixr_bytes()))
                .ok_or_else(ov)?;
        }
        Ok(total)
    }
}

/// Per-layer captured recurrent or attention state.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Debug)]
pub(crate) enum MetalLayerSnapshot {
    Gdn {
        sf: Vec<u8>,
        conv: Vec<u8>,
    },
    Attn {
        kc: Vec<u8>,
        vc: Vec<u8>,
        ik: Vec<u8>,
        ixr: Vec<u8>,
    },
}

/// Captured prefix-pure MTP attention/indexer state at `kv_len = L - 1`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Debug)]
pub(crate) struct MetalMtpSnapshot {
    pub kv_len: usize,
    pub kc: Vec<u8>,
    pub vc: Vec<u8>,
    pub ik: Vec<u8>,
    pub ixr: Vec<u8>,
}

/// Complete host-RAM Metal payload captured at clean prefix end `L = prefix_len`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Debug)]
pub(crate) struct MetalPrefixSnapshot {
    pub fingerprint: MetalSnapshotFingerprint,
    pub layers: Vec<MetalLayerSnapshot>,
    pub ring: Vec<u8>,
    pub h0: Vec<u8>,
    pub mtp: Option<MetalMtpSnapshot>,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
impl MetalPrefixSnapshot {
    /// Validate fingerprint and exact byte lengths before touching live Metal buffers.
    pub(crate) fn validate_for_restore(
        &self,
        prefix_len: usize,
        expected_fp: &MetalSnapshotFingerprint,
        tmax: usize,
    ) -> Result<()> {
        if &self.fingerprint != expected_fp {
            return Err(RuntimeError::Runtime(
                "Metal prefix snapshot fingerprint mismatch".into(),
            ));
        }
        if prefix_len == 0 || prefix_len > tmax {
            return Err(RuntimeError::Runtime(format!(
                "Metal prefix snapshot prefix_len={prefix_len} out of range 1..={tmax}"
            )));
        }
        if self.layers.len() != expected_fp.nl || expected_fp.layer_is_gdn.len() != expected_fp.nl {
            return Err(RuntimeError::Runtime(format!(
                "Metal prefix snapshot layer count {} != {}",
                self.layers.len(),
                expected_fp.nl
            )));
        }
        if self.ring.len() != expected_fp.ring_bytes() || self.h0.len() != expected_fp.h0_bytes() {
            return Err(RuntimeError::Runtime(
                "Metal prefix snapshot shared buffer size mismatch".into(),
            ));
        }
        self.validate_layers(prefix_len, expected_fp)?;
        self.validate_mtp(prefix_len, expected_fp)
    }

    fn validate_layers(&self, prefix_len: usize, fp: &MetalSnapshotFingerprint) -> Result<()> {
        let (want_sf, want_conv) = (fp.gdn_state_bytes(), fp.gdn_conv_bytes());
        let want_kv = fp.qsa_kvh * prefix_len * fp.kv_row_bytes;
        let (want_ik, want_ixr) = (fp.ik_bytes_for_len(prefix_len), fp.ixr_bytes());
        for (i, (layer, &is_gdn)) in self.layers.iter().zip(&fp.layer_is_gdn).enumerate() {
            match (layer, is_gdn) {
                (MetalLayerSnapshot::Gdn { sf, conv }, true) => {
                    if sf.len() != want_sf || conv.len() != want_conv {
                        return Err(RuntimeError::Runtime(format!(
                            "Metal prefix snapshot GDN layer {i} byte size mismatch"
                        )));
                    }
                }
                (MetalLayerSnapshot::Attn { kc, vc, ik, ixr }, false) => {
                    if kc.len() != want_kv
                        || vc.len() != want_kv
                        || ik.len() != want_ik
                        || ixr.len() != want_ixr
                    {
                        return Err(RuntimeError::Runtime(format!(
                            "Metal prefix snapshot Attn layer {i} byte size mismatch"
                        )));
                    }
                }
                _ => {
                    return Err(RuntimeError::Runtime(format!(
                        "Metal prefix snapshot layer {i} kind mismatch"
                    )));
                }
            }
        }
        Ok(())
    }

    fn validate_mtp(&self, prefix_len: usize, fp: &MetalSnapshotFingerprint) -> Result<()> {
        match (&self.mtp, fp.has_mtp) {
            (None, false) => Ok(()),
            (Some(m), true) => {
                let want_len = prefix_len - 1;
                let want_row = fp.mtp_kv_row_bytes().ok_or_else(|| {
                    RuntimeError::Runtime("Metal prefix snapshot MTP row bytes overflow".into())
                })?;
                let want_kv = fp
                    .qsa_kvh
                    .checked_mul(want_len)
                    .and_then(|n| n.checked_mul(want_row))
                    .ok_or_else(|| {
                        RuntimeError::Runtime("Metal prefix snapshot MTP KV size overflow".into())
                    })?;
                let (want_ik, want_ixr) = (fp.ik_bytes_for_len(want_len), fp.ixr_bytes());
                if m.kv_len != want_len
                    || m.kc.len() != want_kv
                    || m.vc.len() != want_kv
                    || m.ik.len() != want_ik
                    || m.ixr.len() != want_ixr
                {
                    return Err(RuntimeError::Runtime(
                        "Metal prefix snapshot MTP byte size mismatch".into(),
                    ));
                }
                Ok(())
            }
            _ => Err(RuntimeError::Runtime(
                "Metal prefix snapshot MTP presence mismatch".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_fp(has_mtp: bool) -> MetalSnapshotFingerprint {
        MetalSnapshotFingerprint {
            nl: 2,
            d: 64,
            h: 256,
            gdn_vh: 2,
            gdn_kd: 8,
            gdn_vd_head: 8,
            gdn_ch: 32,
            qsa_kvh: 2,
            qsa_hd: 16,
            kv_row_bytes: 32,
            kv_q: 0,
            kv16: true,
            kvb_mtp: false,
            qsa_on: true,
            idx_hd: 128,
            idx_cr: 4,
            gdn_mode: Some(("fp32".into(), 4, 4)),
            has_mtp,
            layer_is_gdn: vec![true, false],
            layer_has_ple: vec![false, false],
        }
    }

    fn synthetic_snap(fp: &MetalSnapshotFingerprint, len: usize) -> (MetalPrefixSnapshot, usize) {
        let gdn = MetalLayerSnapshot::Gdn {
            sf: vec![1u8; fp.gdn_state_bytes()],
            conv: vec![2u8; fp.gdn_conv_bytes()],
        };
        let attn = MetalLayerSnapshot::Attn {
            kc: vec![3u8; fp.qsa_kvh * len * fp.kv_row_bytes],
            vc: vec![4u8; fp.qsa_kvh * len * fp.kv_row_bytes],
            ik: vec![5u8; fp.ik_bytes_for_len(len)],
            ixr: vec![6u8; fp.ixr_bytes()],
        };
        let ring = vec![7u8; fp.ring_bytes()];
        let h0 = vec![8u8; fp.h0_bytes()];
        let mtp = fp.has_mtp.then(|| {
            let mlen = len - 1;
            let mrow = fp.mtp_kv_row_bytes().expect("synthetic mtp_kv_row_bytes");
            MetalMtpSnapshot {
                kv_len: mlen,
                kc: vec![9u8; fp.qsa_kvh * mlen * mrow],
                vc: vec![10u8; fp.qsa_kvh * mlen * mrow],
                ik: vec![11u8; fp.ik_bytes_for_len(mlen)],
                ixr: vec![12u8; fp.ixr_bytes()],
            }
        });
        let bytes = fp.gdn_state_bytes()
            + fp.gdn_conv_bytes()
            + 2 * fp.qsa_kvh * len * fp.kv_row_bytes
            + fp.ik_bytes_for_len(len)
            + fp.ixr_bytes()
            + ring.len()
            + h0.len()
            + mtp
                .as_ref()
                .map_or(0, |m| m.kc.len() + m.vc.len() + m.ik.len() + m.ixr.len());
        (
            MetalPrefixSnapshot {
                fingerprint: fp.clone(),
                layers: vec![gdn, attn],
                ring,
                h0,
                mtp,
            },
            bytes,
        )
    }

    #[test]
    fn metal_snapshot_validates_fingerprint_bounds_and_checked_estimates() {
        let fp = synthetic_fp(true);
        let (mut snap, bytes) = synthetic_snap(&fp, 17);
        assert_eq!(fp.estimate_snapshot_bytes(17).unwrap(), bytes);
        assert!(fp.estimate_snapshot_bytes(0).is_err());
        assert!(fp.estimate_snapshot_bytes(usize::MAX).is_err());
        assert!(snap.validate_for_restore(17, &fp, 512).is_ok());

        let mut fp_bad = fp.clone();
        fp_bad.kv_row_bytes += 16;
        assert!(snap.validate_for_restore(17, &fp_bad, 512).is_err());
        snap.h0.pop();
        assert!(snap.validate_for_restore(17, &fp, 512).is_err());

        let mut fp_ov = synthetic_fp(true);
        fp_ov.kvb_mtp = true;
        fp_ov.kv16 = true;
        fp_ov.qsa_hd = usize::MAX / 2 + 1;
        assert!(fp_ov.mtp_kv_row_bytes().is_none());
        assert!(fp_ov.estimate_snapshot_bytes(4).is_err());
    }
}
