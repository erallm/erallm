//! Runtime: the 48-layer decode engine (multi-dispatch, pre-megakernel).
//!
//! Weights: every layer's tensors go through the layout passes straight into ONE Metal buffer per layer (arena),
//! read with pread + F_NOCACHE (no page-cache copy, no intermediate Vec of the whole model): resident RAM = packed size.
//! Token path per step i (all on the GPU): embed(toks[i]) -> 48 layers -> mixer -> exact lm_head argmax -> toks[i+1].
//! The only host work per token is the PLE n-gram gather (the 32 GB table cannot be GPU-resident): the GPU signals a
//! shared event when toks[i] exists, a host thread hashes + gathers 16 rows into staging slot i and signals back; the GPU
//! waits for that only right before layer 1's PLE, so the gather overlaps layer 0. Many tokens per command buffer,
//! no command-buffer wait per token.
use crate::metalkern::affine::{
    bodies_source, bodies_source_with, body_name, AOpts, Aff, XresPolicy,
};
use crate::st::Store;
use crate::{attn, fuse, gdn, hcmoe, ple};
use metal::*;
use std::collections::HashMap;
use std::os::unix::fs::FileExt;

pub const PFX: &str = "language_model.model.layers.";
pub const D: usize = 2560;
pub const H: usize = 10240;
pub const V: usize = 248320;
/// Default Metal KV capacity when `Q38_TMAX` is unset and no larger `--max-seq` is requested.
pub const DEFAULT_TMAX: usize = crate::backend::DEFAULT_METAL_TMAX;

static TMAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// Return the already-initialized Metal KV capacity, if `tmax()` has been latched.
pub fn cached_tmax() -> Option<usize> {
    TMAX.get().copied()
}

/// Initialize or validate Metal's process-wide KV capacity for an explicit `--max-seq` request.
pub fn configure_tmax(requested: usize) -> erallm_runtime::Result<usize> {
    crate::backend::configure_tmax_in(&TMAX, std::env::var("Q38_TMAX"), requested)
}

/// KV capacity. Beyond 2048 keys the model's QSA indexer would select 2048 of them; q38c attends densely there (not implemented)
pub fn tmax() -> usize {
    *TMAX.get_or_init(|| {
        let t = std::env::var("Q38_TMAX")
            .map(|v| v.parse().unwrap())
            .unwrap_or(DEFAULT_TMAX);
        assert!(
            t >= 4096 && t % 64 == 0,
            "Q38_TMAX={t}: >= 4096, multiple of 64"
        );
        t
    })
}
/// keys up to which q38c's dense attention equals the model's (QSA top-2048)
pub const QSA_KEYS: usize = 2048;
static QSA_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// control blocks / token history / PLE staging slots: one per position up to tmax() (k_embed reads ctl and toks at the raw position)
pub fn nslot() -> usize {
    tmax() + 64
}

#[derive(Clone, Copy, Debug)]
/// bits 3: route A (frt.rs): q = FRT bit planes, sb = d (f16, chunk-major), sg = input-rotation signs (f32 [k]), k = full K
/// fr: FRT layout (frt.rs; bits 3: route A E2, bits 4: FRT4a of the aff4g64 export: sb = s|b u32 [K/64][N], no rotation)
pub struct M {
    pub q: u64,
    pub sb: u64,
    pub n: usize,
    pub k: usize,
    pub bits: usize,
    pub gs: usize,
    pub sg: u64,
    pub fr: bool,
}
impl M {
    pub const fn empty() -> M {
        M {
            q: 0,
            sb: 0,
            n: 0,
            k: 0,
            bits: 0,
            gs: 0,
            sg: 0,
            fr: false,
        }
    }
    /// Raw BF16 row-major `[n][k]` matrix at `q` (`CODEC_RAW` BF16 `{base}.weight`; also the BF16 router `rtr16`).
    pub const fn is_bf16(&self) -> bool {
        self.bits == 16
    }
}
/// Dense trellis-w15 STQ projection in a layer/head Metal arena (`trellis` u16 [IT, OT, rate_n], `suh` f16 [K], `svh` f16 [N]).
#[derive(Clone, Copy, Debug)]
pub struct StqM {
    pub trellis: u64,
    pub suh: u64,
    pub svh: u64,
    pub k: usize,
    pub n: usize,
    pub rate_n: usize,
}
impl StqM {
    /// Recipe B raw BF16 trunk projection: `trellis` holds the BF16 `[n][k]` weight, `suh` / `svh` unused, `rate_n == 0`.
    pub const fn raw_bf16(w: u64, k: usize, n: usize) -> StqM {
        StqM {
            trellis: w,
            suh: 0,
            svh: 0,
            k,
            n,
            rate_n: 0,
        }
    }
    pub const fn is_raw(&self) -> bool {
        self.rate_n == 0
    }
}
/// Contiguous ragged STQ routed-MoE pool offsets in a layer Metal arena (`em_g[512]`, `em_d[512]` independent for arm3b).
#[derive(Clone, Copy, Debug)]
pub struct StqPe {
    pub tr_gu: u64,
    pub su_gu: u64,
    pub sv_gu: u64,
    pub em_g: u64,
    pub tr_dn: u64,
    pub su_dn: u64,
    pub sv_dn: u64,
    pub em_d: u64,
}
/// Dense STQ projections for a GDN linear_attention layer.
#[derive(Clone, Copy, Debug)]
pub struct StqMixGdn {
    pub qkv: StqM,
    pub z: StqM,
    pub out: StqM,
}
/// Dense STQ projections for a full-attention layer.
#[derive(Clone, Copy, Debug)]
pub struct StqMixAttn {
    pub q: StqM,
    pub k: StqM,
    pub v: StqM,
    pub out: StqM,
}
/// Dense STQ projections for a layer's shared expert.
#[derive(Clone, Copy, Debug)]
pub struct StqShx {
    pub gate: StqM,
    pub up: StqM,
    pub down: StqM,
}
/// cm: Track 10 HC 5->2 (Q38_HC2) 8-bit chunk-major layout of down / up (cm16)
pub struct HcW {
    pub(crate) down: M,
    pub(crate) up: M,
    pub(crate) norm: u64,
    pub(crate) inj: u64,
    pub(crate) cm: bool,
}
/// GDN state: S_ck / S_fin (after token 0 / after the last token of an M-token step) and the conv windows
/// cs[2p] (checkpoint) / cs[2p+1] (final) written by steps of parity p (see gdn.rs)
/// GDN: S checkpoints sc (after token 0 of a multi-token step), sc2 (after token 1, M = 3), sf (final); conv windows cs
/// [ck p0, fin p0, ck p1, fin p1, ck2 p0, ck2 p1] (parity p of the step that wrote them)
pub enum Mix {
    Gdn {
        inp: M,
        ab: Option<M>,
        out: M,
        cw: u64,
        al: u64,
        dt: u64,
        nw: u64,
        sc: Buffer,
        sc2: Buffer,
        sf: Buffer,
        cs: [Buffer; 6],
        fb: [Buffer; 2],
    },
    Attn {
        inp: M,
        out: M,
        qn: u64,
        kn: u64,
        kc: Buffer,
        vc: Buffer,
        ix: Option<IxW>,
        ik: Buffer,
        ixr: Buffer,
    },
}
/// QSA indexer weights (arena offsets): MLX aff8 g64 (w/s/b), MLX aff8 g128 (w/sb, gs=128), or STQ K6 (`stq: Some(...)`).
pub struct IxW {
    pub w: u64,
    pub s: u64,
    pub b: u64,
    pub sb: u64,
    pub gs: usize,
    pub stq: Option<StqM>,
    pub qn: u64,
    pub kn: u64,
}
/// QSA per-request indexer state bytes: pooled keys IK [TMAX / 4][128] f32, raw key ring [8][128] (slot = position % 8)
pub fn ik_bytes() -> usize {
    tmax() / 4 * 128 * 4
}
pub const IXR_BYTES: usize = 8 * 128 * 4;
pub struct PleW {
    pub(crate) kv: M,
    pub(crate) stq_kv: Option<(StqM, StqM)>,
    pub(crate) nk: u64,
    pub(crate) nq: u64,
    pub(crate) nc: u64,
    pub(crate) cw: u64,
}
pub struct Layer {
    pub idx: usize,
    pub sep: bool,
    pub a: Buffer,
    pub(crate) ha: HcW,
    pub(crate) hm: HcW,
    pub mix: Mix,
    pub(crate) rsh: M,
    pub(crate) rtr: Option<M>,
    pub(crate) sdn: M,
    pub(crate) egu: M,
    pub(crate) ed: M,
    pub(crate) sgw: u64,
    pub ple: Option<PleW>,
    /// R74 Q38_MOE_MIX: the (egu, ed) f3 formats of this layer's experts (kernels egu_f3_name_as / edn_f3_name_as); None = the process format
    pub(crate) f3f: Option<(crate::moe_frt::F3, crate::moe_frt::F3)>,
    /// R78 Q38_MOE_PE: per-expert mixed {E8P3, E8P4, E8P5} experts (moe_pe.rs packing contract; the EM tables at buffer 6)
    pub(crate) pe: Option<crate::moe_pe::PeL>,
    /// trellis-w15 STQ dense trunk & ragged MoE pool descriptors (None for legacy affine / FRT / PE checkpoints)
    pub(crate) stq_gdn: Option<StqMixGdn>,
    pub(crate) stq_attn: Option<StqMixAttn>,
    pub(crate) stq_shx: Option<StqShx>,
    pub(crate) stq_pe: Option<StqPe>,
}

/// bump allocator over one shared Metal buffer
pub(crate) struct Arena {
    buf: Buffer,
    ptr: *mut u8,
    off: usize,
    cap: usize,
}
impl Arena {
    pub(crate) fn into_buf(self) -> Buffer {
        self.buf
    }
    /// Bump allocator exclusively for immutable load-time weight arenas (layers, head, MTP, weight
    /// tools; mutable scratch / state buffers never use `Arena`). Opt-in `ERALLM_METAL_UNTRACKED=1`
    /// sets `HazardTrackingModeUntracked`; default (`0`) stays hazard-tracked `StorageModeShared`.
    pub(crate) fn new(dev: &Device, cap: usize) -> Arena {
        let untracked = crate::backend::rank2::untracked_weights_on();
        let opts = crate::backend::rank2::weight_arena_options(untracked);
        let buf = dev.new_buffer(cap.max(256) as u64, opts);
        let ptr = buf.contents() as *mut u8;
        Arena {
            buf,
            ptr,
            off: 0,
            cap,
        }
    }
    pub(crate) fn alloc(&mut self, n: usize) -> (u64, &mut [u8]) {
        let o = self.off.div_ceil(256) * 256;
        assert!(
            o + n <= self.cap,
            "arena overflow {} + {n} > {}",
            o,
            self.cap
        );
        self.off = o + n;
        (o as u64, unsafe {
            std::slice::from_raw_parts_mut(self.ptr.add(o), n)
        })
    }
}

fn nibble_perm(q: &mut [u8]) {
    for w in q.chunks_exact_mut(4) {
        let u = u32::from_le_bytes(w.try_into().unwrap());
        let (mut lo, mut hi) = (0u32, 0u32);
        for j in 0..4 {
            lo |= ((u >> (4 * j)) & 0xf) << (8 * j);
            hi |= ((u >> (4 * (j + 4))) & 0xf) << (8 * j);
        }
        w.copy_from_slice(&(lo | (hi << 4)).to_le_bytes());
    }
}

/// `ov`: Q38_DENSE4=<dir> overlay (the GPTQ 4-bit export as safetensors): a tensor present there replaces the checkpoint's
/// Q38_OV_LAYERS=a-b: the overlays (Q38_DENSE4 / Q38_DENSE3) apply to main layers a..=b only (head / MTP: never filtered)
/// Q38_E8P_CFG (E8P v3 overlay, e8p_manifest.json configs; Q38_OV_LAYERS wins when both are set):
///   57G = layers 1..=36 E8P, 0 and 37..=47 the checkpoint's 4-bit experts; 52G (or unset) = every layer the overlay holds
pub(crate) fn ov_layer_ok(name: &str) -> bool {
    let r = match (
        std::env::var("Q38_OV_LAYERS"),
        std::env::var("Q38_E8P_CFG").as_deref(),
    ) {
        (Ok(r), _) => r,
        (Err(_), Ok("57G")) => "1-36".into(),
        (Err(_), Ok("52G")) | (Err(_), Err(_)) => return true,
        (Err(_), Ok(c)) => panic!("Q38_E8P_CFG={c}: 57G | 52G"),
    };
    let Some(i) = name
        .split("model.layers.")
        .nth(1)
        .and_then(|t| t.split('.').next())
        .and_then(|t| t.parse::<usize>().ok())
    else {
        return true;
    };
    let (a, b) = r
        .split_once('-')
        .map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap()))
        .unwrap_or_else(|| {
            let v = r.parse().unwrap();
            (v, v)
        });
    i >= a && i <= b
}
/// `ov3`: Q38_DENSE3=<dir> route-A overlay (fexport.py -> ref/export_e2.py: <name>.p3 / .d3, __sign_<K>)
pub struct Loader<'a> {
    pub st: &'a Store,
    files: Vec<std::fs::File>,
    ov: Option<(Store, Vec<std::fs::File>)>,
    ov3: Option<(Store, Vec<std::fs::File>)>,
}
pub(crate) fn nocache_open(p: &std::path::Path) -> std::fs::File {
    let f = std::fs::File::open(p).unwrap();
    unsafe {
        fcntl(
            std::os::unix::io::AsRawFd::as_raw_fd(&f),
            48, /* F_NOCACHE */
            1i32,
        );
    }
    f
}
extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

pub struct Kern {
    ps: HashMap<String, ComputePipelineState>,
    pub fuse: bool,
    skip: Vec<String>,
    pub mega: Option<crate::mega::Mega>,
    pub m2grid: usize,
    pub g4: usize,
    pub egu_act: bool,
    pub rtr_topk: bool,
    pub hc2: bool,
    pub split_m: bool,
    pub gdn: Option<(String, usize, usize)>,
    pcnt: Option<Buffer>,
    bfold: Option<(Buffer, Buffer)>,
    /// PR-B RAM-resident O(1) `ours_unif_strict` PLE GPU descriptor (None unless PLU1 table loaded)
    pub q4ples1: Option<Q4Ples1Gpu>,
    /// R51 S2: indirect threadgroup-count classes (x, y) of the masked token dispatches (base rows of `ia`, see k_mact)
    pub ia: Buffer,
    iareg: std::sync::Mutex<Vec<(u32, u32)>>,
}

/// per-dispatch GPU timing (q38c kprof): every dispatch gets its own compute encoder with start/end timestamp samples
/// R74: `cap` samples over ceil(cap / 4096) counter sample buffers (Metal: <= 32 KB = 4096 samples per buffer); sb = the first
pub struct Prof<'a> {
    cb: &'a CommandBufferRef,
    pub sb: CounterSampleBuffer,
    pub sbx: Vec<CounterSampleBuffer>,
    n: std::cell::Cell<usize>,
    pub names: std::cell::RefCell<Vec<String>>,
    mps_gaps: std::cell::RefCell<Vec<(usize, String)>>,
    cap: usize,
}

pub(crate) struct PrefillGuard<'b, 'a>(&'b Enc<'a>, bool);
impl<'b, 'a> Drop for PrefillGuard<'b, 'a> {
    fn drop(&mut self) {
        self.0.prefill_mode.set(self.1);
    }
}

pub struct Enc<'a> {
    e: std::cell::Cell<Option<&'a ComputeCommandEncoderRef>>,
    cb: Option<&'a CommandBufferRef>,
    k: &'a Kern,
    pf: Option<&'a Prof<'a>>,
    tag: std::cell::Cell<&'static str>,
    lock: std::cell::Cell<bool>,
    par: std::cell::Cell<bool>,
    ian: std::cell::Cell<usize>,
    gmx: std::cell::Cell<usize>,
    prefill_mode: std::cell::Cell<bool>,
}

pub mod bf16d;
mod enc_dispatch;
mod enc_hc;
mod enc_ops;
mod enc_ple;
mod enc_prefill;
mod enc_prefill_moe;
mod enc_qsa_wave3;
mod enc_step;
mod enc_step_attn;
mod enc_step_attn_qsa;
mod enc_step_gdn;
mod enc_step_moe_fast;
mod enc_step_moe_legacy;
mod enc_wave2;
mod enc_wave4;
mod enc_wave6a;
mod enc_wave6c;
mod enc_wave6d;
mod enc_wave6e;
mod enc_wave6g_gdn;
mod enc_wave6h;
pub use enc_wave6h::W6hScr;
mod flags;
mod kern;
mod layer_load;
mod loader;
mod loader_bf16;
mod loader_stq;
mod msl;
#[cfg(test)]
mod recipe_b_tests;
mod scratch;
mod state_util;
mod sync_prof;
#[cfg(test)]
mod tests;

pub use enc_qsa_wave3::W3QsaScr;
pub use enc_wave2::W2Scr;
pub use enc_wave6a::W6Scr;
pub use enc_wave6d::W6dScr;
pub use enc_wave6e::W6eScr;
pub use enc_wave6g_gdn::W6gGdnScr;
pub use flags::*;
pub use kern::*;
pub use layer_load::*;
pub use msl::*;
pub use scratch::*;
pub use state_util::*;
pub use sync_prof::*;

pub(crate) use enc_wave6a::PreboundW6aGuard;
pub(crate) use enc_wave6d::PreboundW6dGuard;
pub(crate) use flags::{mma8_cfg, serve_args_have_mtp};
pub(crate) use loader_bf16::check_tensor_family_conflict;
pub(crate) use scratch::{checked_scr_elems, checked_scr_f32_bytes, ctl_identity};
pub(crate) use state_util::ctl_identity_from;
pub(crate) use sync_prof::{dbg_off, pf_dispatch_eligible};

use flags::{
    dense4_dir, dname, ev_release_raw, glue_ab_of, mma8_n, mma8_out6, mma8_sdn, mma8_site, rtn4,
    FRT4_SITES, FRT_SITES,
};
use layer_load::zbuf;
use scratch::eid_off;
use sync_prof::{g1, mma16_fits, mma8_cfgs, mma8_chunk_n, mma8_lo, mma8_repack, mname, DENSE};
