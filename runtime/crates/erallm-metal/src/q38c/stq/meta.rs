use super::*;

// ---------------------------------------------------------------------------
// Pure-CPU STQ metadata & contiguous byte-pool layout plan (NO Metal types)
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn align256(n: u64) -> u64 {
    (n + 255) & !255
}

/// Pure-CPU metadata for a dense STQ matrix (trunk projection, `index_qk_proj`, or `lm_head`).
#[derive(Clone, Debug)]
pub struct StqTensorMeta {
    pub name: String,
    pub k: usize,
    pub n: usize,
    pub rate_n: usize,
    pub in_tiles: usize,
    pub out_tiles: usize,
    pub trellis_name: String,
    pub trellis_file: String,
    pub trellis_off: u64,
    pub trellis_bytes: u64,
    pub suh_name: String,
    pub suh_file: String,
    pub suh_off: u64,
    pub suh_bytes: u64,
    pub svh_name: String,
    pub svh_file: String,
    pub svh_off: u64,
    pub svh_bytes: u64,
}

impl StqTensorMeta {
    /// Read full `(trellis, suh, svh)` as `Vec<u16>` via `pread` without mapping the shard.
    pub fn read_full_u16(&self, dir: &Path) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        let tr = read_u16_at(
            &dir.join(&self.trellis_file),
            self.trellis_off,
            (self.trellis_bytes / 2) as usize,
        );
        let suh = read_u16_at(
            &dir.join(&self.suh_file),
            self.suh_off,
            (self.suh_bytes / 2) as usize,
        );
        let svh = read_u16_at(
            &dir.join(&self.svh_file),
            self.svh_off,
            (self.svh_bytes / 2) as usize,
        );
        (tr, suh, svh)
    }

    /// Read an output-tile column block `[ot_start .. ot_start + ot_count]` (must be 128-aligned: `ot_start % 8 == 0`,
    /// `ot_count % 8 == 0`, e.g., 128-row `lm_head` block with `ot_count = 8`) via strided `pread`.
    pub fn read_out_block_u16(
        &self,
        dir: &Path,
        ot_start: usize,
        ot_count: usize,
    ) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        assert!(ot_start % 8 == 0 && ot_count % 8 == 0 && ot_start + ot_count <= self.out_tiles);
        let f_tr = File::open(dir.join(&self.trellis_file)).unwrap();
        let row_u16s = self.out_tiles * self.rate_n;
        let blk_u16s = ot_count * self.rate_n;
        let mut tr = vec![0u16; self.in_tiles * blk_u16s];
        let mut raw = vec![0u8; blk_u16s * 2];
        for it in 0..self.in_tiles {
            let elem_off = it * row_u16s + ot_start * self.rate_n;
            f_tr.read_exact_at(&mut raw, self.trellis_off + (elem_off as u64) * 2)
                .unwrap();
            let dst = &mut tr[it * blk_u16s..(it + 1) * blk_u16s];
            for (d, c) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                *d = u16::from_le_bytes([c[0], c[1]]);
            }
        }
        let suh = read_u16_at(&dir.join(&self.suh_file), self.suh_off, self.k);
        let svh = read_u16_at(
            &dir.join(&self.svh_file),
            self.svh_off + ((ot_start * 16) as u64) * 2,
            ot_count * 16,
        );
        (tr, suh, svh)
    }
}

/// Per-expert metadata entry for PR-1 single-dispatch ragged MoE (`em_g[512]` and `em_d[512]`).
/// `trellis_u16_off`, `suh_off`, `svh_off` are `u16` element offsets within the layer's contiguous
/// gate/up (`em_g`) or down (`em_d`) pool regions.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StqExpertMeta {
    pub rate_n: u16,
    pub group_idx: u16,
    pub local_e: u16,
    pub _pad: u16,
    pub trellis_u16_off: u64,
    pub suh_off: u64,
    pub svh_off: u64,
}

/// Source safetensors group slice descriptor for `pread` of a single expert without loading the shard.
#[derive(Clone, Debug)]
pub struct StqExpertGroupSrc {
    pub group_idx: u16,
    pub count: usize,
    pub in_tiles: usize,
    pub out_tiles: usize,
    pub rate_n: usize,
    pub trellis_file: String,
    pub trellis_off: u64,
    pub suh_file: String,
    pub suh_off: u64,
    pub svh_file: String,
    pub svh_off: u64,
}

impl StqExpertGroupSrc {
    /// Read single expert `local_e` from this group via `pread`.
    pub fn read_expert_u16(&self, dir: &Path, local_e: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        assert!(
            local_e < self.count,
            "local_e {local_e} >= count {}",
            self.count
        );
        let tr_elems = self.in_tiles * self.out_tiles * self.rate_n;
        let su_elems = self.in_tiles * 16;
        let sv_elems = self.out_tiles * 16;
        let tr = read_u16_at(
            &dir.join(&self.trellis_file),
            self.trellis_off + (local_e * tr_elems * 2) as u64,
            tr_elems,
        );
        let suh = read_u16_at(
            &dir.join(&self.suh_file),
            self.suh_off + (local_e * su_elems * 2) as u64,
            su_elems,
        );
        let svh = read_u16_at(
            &dir.join(&self.svh_file),
            self.svh_off + (local_e * sv_elems * 2) as u64,
            sv_elems,
        );
        (tr, suh, svh)
    }
}

pub use crate::ple::{Q4Ples1Header, Q4PLES1_MAGIC};

/// Pure-CPU ragged STQ MoE layer plan with separate `em_g` (gate/up) and `em_d` (down) metadata
/// and contiguous byte-pool sizing (`pool_bytes_gu`, `pool_bytes_dn`) ready for PR-1.
#[derive(Clone, Debug)]
pub struct StqMoeLayerPlan {
    pub layer_idx: usize,
    pub is_mtp: bool,
    pub num_experts: usize,
    pub num_groups_g: usize,
    pub num_groups_d: usize,
    pub em_g: Vec<StqExpertMeta>,
    pub em_d: Vec<StqExpertMeta>,
    pub trellis_gu_bytes: u64,
    pub suh_gu_bytes: u64,
    pub svh_gu_bytes: u64,
    pub pool_bytes_gu: u64,
    pub trellis_dn_bytes: u64,
    pub suh_dn_bytes: u64,
    pub svh_dn_bytes: u64,
    pub pool_bytes_dn: u64,
    pub groups_g: Vec<StqExpertGroupSrc>,
    pub groups_u: Vec<StqExpertGroupSrc>,
    pub groups_d: Vec<StqExpertGroupSrc>,
}

impl StqMoeLayerPlan {
    /// Read single routed expert `e` for projection `"gate_proj" | "up_proj" | "down_proj"` via `pread`.
    pub fn read_expert_u16(
        &self,
        dir: &Path,
        proj: &str,
        e: usize,
    ) -> (Vec<u16>, Vec<u16>, Vec<u16>, usize, usize, usize) {
        assert!(
            e < self.num_experts,
            "expert {e} >= num_experts {}",
            self.num_experts
        );
        let (em, grp) = match proj {
            "gate_proj" => (
                self.em_g[e],
                &self.groups_g[self.em_g[e].group_idx as usize],
            ),
            "up_proj" => (
                self.em_g[e],
                &self.groups_u[self.em_g[e].group_idx as usize],
            ),
            "down_proj" => (
                self.em_d[e],
                &self.groups_d[self.em_d[e].group_idx as usize],
            ),
            _ => panic!("unknown MoE proj {proj}"),
        };
        let (tr, suh, svh) = grp.read_expert_u16(dir, em.local_e as usize);
        (tr, suh, svh, grp.in_tiles, grp.out_tiles, grp.rate_n)
    }

    pub fn has_asymmetric_rates(&self) -> bool {
        (0..self.num_experts).any(|e| self.em_g[e].rate_n != self.em_d[e].rate_n)
    }
}

/// Affine quantization descriptor validated against both the manifest and safetensors headers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineTensorMeta {
    pub name: String,
    pub n: usize,
    pub k: usize,
    pub bits: usize,
    pub gs: usize,
}

pub(super) fn read_u16_at(path: &Path, byte_off: u64, count: usize) -> Vec<u16> {
    let f = File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let mut raw = vec![0u8; count * 2];
    f.read_exact_at(&mut raw, byte_off)
        .unwrap_or_else(|e| panic!("pread {} @{byte_off}: {e}", path.display()));
    raw.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

// ---------------------------------------------------------------------------
