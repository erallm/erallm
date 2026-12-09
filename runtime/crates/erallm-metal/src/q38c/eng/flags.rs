use super::*;

/// Q38_DENSE4=rtn: dense 8-bit matrices (not the router / MTP) re-quantized to affine 4-bit g64 at load (speed probe);
/// Q38_DENSE4=<dir>: overlay store with the GPTQ 4-bit export (big/quant/stream.py --export -> ref/export_st.py)
fn dense4_mode() -> Option<String> {
    std::env::var("Q38_DENSE4").ok()
}
pub(super) fn dense4_dir() -> Option<String> {
    dense4_mode().filter(|v| v != "rtn")
}
pub(super) fn rtn4(p: &str) -> bool {
    dense4_mode().as_deref() == Some("rtn") && !p.contains(".mtp.") && !p.ends_with("mlp.gate")
}
/// kernel name of a dense GEMV for a matrix of `bits` and `m` tokens
pub(super) fn dname(k: &str, bits: usize, m: usize) -> String {
    format!(
        "{k}{}{}",
        if bits == 4 { "_a4" } else { "" },
        if m == 1 {
            String::new()
        } else {
            format!("_m{m}")
        }
    )
}
/// route-A FRT shapes (rows, K): gin qkv|z, ain q|k|v, hc down / up, out_proj / o_proj, shared gate|up / down
pub(super) const FRT_SITES: [(usize, usize); 7] = [
    (16384, 2560),
    (13312, 2560),
    (320, 10240),
    (10240, 320),
    (2560, 6144),
    (1280, 2560),
    (2560, 640),
];
/// FRT4a shapes: the aff4g64 export also has gdn a|b (gin 16480 rows) and the PLE key|value projection
pub(super) const FRT4_SITES: [(usize, usize); 8] = [
    (16512, 2560),
    (13312, 2560),
    (12800, 2560),
    (320, 10240),
    (10240, 320),
    (2560, 6144),
    (1280, 2560),
    (2560, 640),
];
/// Q38_A8_MMA (opt-in): A8 K = 2560 dense GEMVs through k_mma8 (mma8.rs G1 13:33: flat in M at ~460 GB/s, M = 1 == M = 3 bitwise)
/// Q38_HC2A8M (opt-in): a8 HC 5->2 at M > 1 through Radar R32's shared-weight M-token kernels (big/pipeline/kernels/q38_hc2_a8_sdn_m4.metal)
pub fn hc2a8m_on() -> bool {
    std::env::var("Q38_HC2A8M")
        .map(|v| v != "0")
        .unwrap_or(false)
}
/// Q38_HC2B8=1: the R34 B <= 8 HC2 pair at every M > 1 (A/B vs the m4 pair; default only for M > 4)
pub fn hc2b8_on() -> bool {
    std::env::var("Q38_HC2B8")
        .map(|v| v != "0")
        .unwrap_or(false)
}
/// Q38_BGDN (bgen, default on; =0: B M = 1 dispatches): one slot-pool GDN dispatch for the B requests (R34) instead of B M = 1 dispatches
pub fn bgdn_on() -> bool {
    std::env::var("Q38_BGDN").map(|v| v != "0").unwrap_or(true)
} // default since bgen4 15:51 (49/49, -4 ms at B=8)
/// Q38_BMOE=1 (bgen): Radar R35 expert-grouped SEP MoE for the B tokens (arithmetic of moe_bpu: compare with Q38_BPU=1 references)
/// Q38_BATTN (default on): bgen attention of all B tokens in one dispatch (k_attn_step_bb, bit-exact vs k_attn_step_b)
pub fn battn_on() -> bool {
    std::env::var("Q38_BATTN").map(|v| v != "0").unwrap_or(true)
}
pub fn bmoe_on() -> bool {
    std::env::var("Q38_BMOE").map(|v| v != "0").unwrap_or(false)
}
/// Q38_HC2LEAN=1 (bgen B > 4): Radar R38 lean single-pass HC2 pair instead of m4 chunks
pub fn hc2lean_on() -> bool {
    std::env::var("Q38_HC2LEAN")
        .map(|v| v != "0")
        .unwrap_or(false)
}
/// Q38_HC2MMA=1: Radar R41 MMA a8 HC2 (k_mma8 weight layout at load, every M; replaces the chunk-major k_hc2_*_a8 path).
/// Unset: follows a8_mma_on() (on in MTP processes). R65 audit: with A8 MMA alone the a8 HC2 pair still runs once per token
/// (M = 4: 768 dispatches, 6.73 ms, 31% of the M3 -> M4 marginal); the mma8 pair does <= 8 tokens per weight pass
/// (M clamped to 8 in-kernel, stores guarded by t < M, fixed 80-TG grids, gated passes via the k_mact-clamped ia rows)
pub fn hc2mma_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("Q38_HC2MMA") {
        Ok(v) => v != "0",
        Err(_) => a8_mma_on() || stq_on(),
    })
}
/// Q38_HC2MMA=2: Radar R44 v2 pair (3 barriers, 160 TGs; same weights / buffers as v1); read per dispatch (Q38_BALT A/B)
pub fn hc2mma_v2() -> bool {
    std::env::var("Q38_HC2MMA")
        .map(|v| v == "2")
        .unwrap_or(false)
}
/// Q38_HC2MMA_M1=1 (opt-in, default off): scalar M = 1 HC2 GEMV (`k_hc2_{nd,mo}_a8_m1`) on MMA8 weight layout.
/// Kept opt-in because scalar FMA vs hardware `simdgroup_float8x8` MMA differs by ~1.1e-6 rel L2, which can split
/// tight greedy ties between M = 1 (plain) and M = 2/3 (MTP verify); default keeps 0-ULP M = 1 == M = 2/3 HC2 parity.
pub fn hc2mma_m1_on() -> bool {
    std::env::var("Q38_HC2MMA_M1")
        .map(|v| v != "0")
        .unwrap_or(false)
}
/// Q38_BMOE=2: Radar R44 bw450 grouped MoE (FRT arithmetic: bit-exact vs the SEP egu_sp / edn_sp path, 128-thread TGs)
pub fn bmoe_bw() -> bool {
    std::env::var("Q38_BMOE").map(|v| v == "2").unwrap_or(false)
}
/// Q38_A8_MMA=1 | 0 forces A8 MMA on / off; unset: on in an MTP process (mtp_proc) with the fused path, off otherwise
/// (R63 P2 M4: M = 6 DYN MTP 13.6 / 10.3 / 21.8 -> 55.0 / 71.0 / 74.0 tok/s on val / math / code, plain M = 1 ~8% slower)
pub fn a8_mma_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("Q38_A8_MMA") {
        Ok(v) => v != "0",
        Err(_) => mtp_proc() && std::env::var("Q38_FUSE").map(|v| v != "0").unwrap_or(true),
    })
}
/// Q38_K6_GEMV=0: STQ dense K6 at M = 1..3 back to the simdgroup_matrix MMA kernels (default on: fused H128_pre GEMV/SK)
pub fn k6_gemv_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("Q38_K6_GEMV")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}
/// Q38_K6_SPLITK=0: force S = 1 single-pass K6 GEMV on all shapes (default on: Multi-TG Split-K on small/medium-N)
pub fn k6_splitk_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("Q38_K6_SPLITK")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}
/// Q38_EGU_SPLIT=0: legacy single-pass k_stq_egu_rag (default on: split gate/up parallel grid k_stq_egu_gu + k_stq_egu_act)
pub fn egu_split_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("Q38_EGU_SPLIT")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}
/// `erallm serve ... --speculative` (the value after a value-taking serve flag is never read as a flag)
pub fn serve_mtp() -> bool {
    let a: Vec<String> = std::env::args().collect();
    a.get(1).map(|s| s.as_str()) == Some("serve") && serve_args_have_mtp(&a[2..])
}
pub(crate) fn serve_args_have_mtp(a: &[String]) -> bool {
    let mut i = 0;
    while i < a.len() {
        match a[i].as_str() {
            "--speculative" => return true,
            "--checkpoint" | "--served-name" | "--host" | "--port" | "--backend"
            | "--backend-opt" | "--device-id" | "--max-seq" | "--prefill-m" => i += 2,
            _ => i += 1,
        }
    }
    false
}
/// MTP verify width when Q38_MTP_M is unset: 3 for `serve --mtp` (K6 GEMV m3 keeps the M = 3 verify step near the
/// M = 1 cost), 2 elsewhere (unchanged benchmark defaults)
pub fn mtp_m_default() -> usize {
    if serve_mtp() {
        3
    } else {
        2
    }
}
/// this process decodes with MTP: the mtp* / bmtp subcommands, serve --speculative, batchgen with Q38_MTP=1, kprof with Q38_KPROF_M >= 2
pub fn mtp_proc() -> bool {
    let cmd = std::env::args().nth(1).unwrap_or_default();
    let on = |k: &str| std::env::var(k).map(|v| v == "1").unwrap_or(false);
    match cmd.as_str() {
        "mtp" | "bmtp" | "mtpgen" | "mtpab" | "mtpctx" | "mtpsmoke" => true,
        "serve" => serve_mtp(),
        "batchgen" => on("Q38_MTP"),
        "kprof" => std::env::var("Q38_KPROF_M")
            .ok()
            .and_then(|x| x.parse::<usize>().ok())
            .map(|m| m >= 2)
            .unwrap_or(false),
        _ => false,
    }
}
const MMA8_K: [&str; 4] = ["k_gin", "k_ain", "k_plekv", "k_rsh"];
pub(super) fn mma8_n() -> [usize; 4] {
    [16480, 13312, 12800, rsh()]
}
pub(super) fn mma8_site(m: &M) -> bool {
    m.bits == 8 && m.gs == 64 && !m.fr && m.k == 2560 && mma8_n().contains(&m.n)
}
pub(super) fn mma8_out6(m: &M) -> bool {
    m.bits == 8 && m.gs == 64 && !m.fr && m.k == 1024 && m.n == 2560
} // k = the K-slice width (mat kslice 1024)
pub(super) fn mma8_sdn(m: &M) -> bool {
    m.bits == 8 && m.gs == 64 && !m.fr && m.k == 640 && m.n == 2560
}
/// the k_mma8 configuration of GEMV `k` on matrix m at M = mt (None: not an MMA8 site)
pub(crate) fn mma8_cfg(k: &str, m: &M, mt: usize) -> Option<crate::mma8::M8> {
    if !a8_mma_on() {
        return None;
    }
    if MMA8_K.contains(&k) && mma8_site(m) {
        return Some(crate::mma8::cfg(2560, m.n, mt));
    }
    // out_proj: 6 K-slices of 1024 (inputs [slice][t][1024], partials [slice][t][2560]: the k_out6 wrapper layout)
    if k == "k_out6" && mma8_out6(m) {
        return Some(crate::mma8::cfg_s(1024, 2560, mt, 6, 1024, 2560));
    }
    // shared expert down: x = sact [t][640], y = pd + 10 * 2560 with token stride 11 * 2560
    if k == "k_sdn" && mma8_sdn(m) {
        return Some(crate::mma8::cfg_s(640, 2560, mt, 1, 640, 11 * 2560));
    }
    None
}
/// before such an abort the host signals the loop's shared event to EV_RELEASE: every encoded GPU wait on it (2j + 2, which
/// only the host signals) completes, so the queued command buffers drain (grids stay clamped) and the process can exit instead
/// of holding the GPU in an endless event wait
pub const EV_RELEASE: u64 = u64::MAX / 2;
/// the shared events of the live GPU-driven loops, released by every abort path (cb_wait timeout / error, host event waits)
static LIVE_EV: std::sync::Mutex<Vec<SharedEvent>> = std::sync::Mutex::new(Vec::new());
/// lock-free mirror of LIVE_EV for the fatal-signal handler (raw SharedEvent pointers; a slot is cleared before its
/// guard drops the event)
const EV_SLOTS: usize = 16;
static EV_RAW: [std::sync::atomic::AtomicPtr<std::ffi::c_void>; EV_SLOTS] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; EV_SLOTS];
/// registers a loop's host-signaled shared event while the loop runs; on drop it unregisters it, and if the thread is
/// unwinding from a panic it first releases it (EV_RELEASE). Release builds use panic = "abort", so Drop never runs on a
/// panic there: the panic hook and the fatal-signal handlers of install_gpu_guards() cover that path.
pub struct EvGuard(SharedEvent, usize);
impl EvGuard {
    pub fn new(e: &SharedEventRef) -> EvGuard {
        LIVE_EV
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(e.to_owned());
        let raw = metal::foreign_types::ForeignTypeRef::as_ptr(e) as *mut std::ffi::c_void;
        let slot = (0..EV_SLOTS)
            .find(|&i| {
                EV_RAW[i]
                    .compare_exchange(
                        std::ptr::null_mut(),
                        raw,
                        std::sync::atomic::Ordering::SeqCst,
                        std::sync::atomic::Ordering::SeqCst,
                    )
                    .is_ok()
            })
            .unwrap_or(usize::MAX);
        EvGuard(e.to_owned(), slot)
    }
}
impl Drop for EvGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.set_signaled_value(EV_RELEASE);
        }
        if self.1 < EV_SLOTS {
            EV_RAW[self.1].store(std::ptr::null_mut(), std::sync::atomic::Ordering::SeqCst);
        }
        let mut v = LIVE_EV.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(i) = v
            .iter()
            .position(|x| std::ptr::eq::<SharedEventRef>(&**x, &*self.0))
        {
            v.swap_remove(i);
        }
    }
}
/// signal every live loop event to EV_RELEASE (try_lock: an abort never blocks on a held registry)
pub fn ev_release_all() {
    if let Ok(v) = LIVE_EV.try_lock() {
        for e in v.iter() {
            e.set_signaled_value(EV_RELEASE);
        }
    }
    ev_release_raw();
}
/// lock-free release through EV_RAW (also called from the fatal-signal handler)
pub(super) fn ev_release_raw() {
    for s in EV_RAW.iter() {
        let p = s.load(std::sync::atomic::Ordering::SeqCst);
        if !p.is_null() {
            unsafe {
                <SharedEventRef as metal::foreign_types::ForeignTypeRef>::from_ptr(p as *mut _)
            }
            .set_signaled_value(EV_RELEASE);
        }
    }
}

/// GPU-waits-on-host mode (encodeWaitForEvent on a host-signaled event inside committed command buffers).
/// Default OFF: the loops split the command buffer at each host dependency and commit the next one only after the host
/// has signaled (CbSeq), so no committed GPU work can ever block on the host. A process that dies by SIGKILL / abort /
/// validation failure then leaves only bounded, clamped GPU work behind and exits.
/// Q38_GPU_WAIT_HOST=1 restores the in-CB GPU waits (overlap mode); it is refused while a Metal validation / debug layer
/// is enabled, since a validation abort in that mode is exactly the 2026-11-27 ?E hang.
pub fn gpu_wait_host() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        let get = |k: &str| std::env::var(k).ok();
        let (on, why) = gpu_wait_host_policy(
            get("Q38_GPU_WAIT_HOST").as_deref(),
            metal_validation_env(&get),
        );
        if let Some(w) = why {
            eprintln!("q38c: {w}");
        }
        on
    })
}
/// any Metal validation / debug layer requested through the environment
pub fn metal_validation_env(get: &dyn Fn(&str) -> Option<String>) -> bool {
    [
        "MTL_SHADER_VALIDATION",
        "MTL_DEBUG_LAYER",
        "METAL_DEVICE_WRAPPER_TYPE",
        "MTL_GPU_VALIDATION",
    ]
    .iter()
    .any(|k| get(k).map(|v| !v.is_empty() && v != "0").unwrap_or(false))
}
/// (mode on, message): pure policy so it can be unit-tested without Metal
pub fn gpu_wait_host_policy(req: Option<&str>, validation: bool) -> (bool, Option<String>) {
    let want = matches!(req, Some(v) if v != "0" && !v.is_empty());
    if want && validation {
        return (false, Some("Q38_GPU_WAIT_HOST=1 refused under a Metal validation / debug layer: host-gated command buffers (no GPU waits on host)".into()));
    }
    (
        want,
        if want {
            Some("Q38_GPU_WAIT_HOST=1: GPU waits on host events inside command buffers (overlap mode)".into())
        } else {
            None
        },
    )
}

// ---------------------------------------------------------------- R81 router-glue wall-clock ablation (q38c glueab)
/// the 5 router glue kernel families (R80 kprof): router GEMV, top-k, MoE write-back, frsum + act, shared-sum write
pub const GLUE: [&str; 6] = [
    "k_rtr_bf16",
    "k_rtr_topk",
    "k_topk",
    "k_moe_write",
    "k_frsum_act",
    "k_sum_write",
];
/// runtime mode read at encode time: 0 = normal, 1 = skip every glue dispatch, 2 = dispatch each glue kernel twice
/// (timing ablations only: 1 and 2 give wrong tokens; the expert sets stay distinct top-10 sets, so MoE traffic stays real)
pub static GLUE_AB: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// Q38_GLUE_KEEP=k_rtr_bf16,...: glue families left out of the ablation (normal dispatch), e.g. the router GEMV whose
/// weight read a fused kernel cannot remove
fn glue_keep() -> &'static [String] {
    static K: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    K.get_or_init(|| {
        std::env::var("Q38_GLUE_KEEP")
            .map(|v| {
                v.split(',')
                    .filter(|x| !x.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default()
    })
}
pub(super) fn glue_ab_of(k: &str) -> u8 {
    let m = GLUE_AB.load(std::sync::atomic::Ordering::Relaxed);
    if m != 0
        && GLUE.iter().any(|g| k.starts_with(g))
        && !glue_keep().iter().any(|g| k.starts_with(g.as_str()))
    {
        m
    } else {
        0
    }
}

// ---------------------------------------------------------------- R81 EOS stop (gen / mtpgen)
/// the process EOS ids (empty = no EOS stop). Set once by the gen / mtpgen CLI (default on, `--ignore-eos` /
/// Q38_IGNORE_EOS=1 off); every other caller of gen_x / gen_mtp_x keeps fixed-length decode.
static EOS_STOP_IDS: std::sync::RwLock<Vec<u32>> = std::sync::RwLock::new(Vec::new());
pub fn set_eos(ids: Vec<u32>) {
    *EOS_STOP_IDS.write().unwrap_or_else(|e| e.into_inner()) = ids;
}
pub fn eos_ids() -> Vec<u32> {
    EOS_STOP_IDS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}
/// the model's EOS ids: native v1 `manifest.json` `eos_token_ids` (empty when `dir` is not a valid checkpoint)
pub fn read_eos(dir: &std::path::Path) -> Vec<u32> {
    erallm_runtime::checkpoint::open_manifest(dir)
        .map(|m| m.eos_token_ids.clone())
        .unwrap_or_default()
}
/// the first generated position (>= from) holding an EOS id: the plain and the MTP decode truncate after it (pure, so the
/// two paths stop at the same index by construction)
pub fn first_eos(toks: &[u32], from: usize, eos: &[u32]) -> Option<usize> {
    if eos.is_empty() {
        return None;
    }
    (from..toks.len()).find(|&i| eos.contains(&toks[i]))
}
/// stop protocol of a GPU-driven loop (host reader thread + encoder thread): the reader raises `stop` at the first EOS; the
/// encoder checks it before each step and publishes the steps it encoded (`encd`, then `done`); the reader keeps serving
/// (gather + release) every encoded step and ends once the next item would come from a step that was never encoded
#[derive(Default)]
pub struct EosStop {
    pub stop: std::sync::atomic::AtomicBool,
    pub encd: std::sync::atomic::AtomicUsize,
    pub done: std::sync::atomic::AtomicBool,
}
impl EosStop {
    pub fn stopped(&self) -> bool {
        self.stop.load(std::sync::atomic::Ordering::Acquire)
    }
    pub fn raise(&self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release)
    }
    pub fn encoded(&self, c: usize) {
        self.encd.store(c, std::sync::atomic::Ordering::Release)
    }
    pub fn finish(&self, c: usize) {
        self.encd.store(c, std::sync::atomic::Ordering::Release);
        self.done.store(true, std::sync::atomic::Ordering::Release)
    }
    /// item i (token i of gen / step i inputs of gen_mtp) is produced by step i - 1: never, once the encoder is done short of it
    pub fn never(&self, i: usize) -> bool {
        self.done.load(std::sync::atomic::Ordering::Acquire)
            && self.encd.load(std::sync::atomic::Ordering::Acquire) < i
    }
}
/// MTP reader: scan the newly verified tokens toks[*scanned ..= pos] (drafts past pos are never looked at, so a rejected
/// draft that equals EOS cannot stop the decode); `*scanned` starts at the prompt length
pub fn eos_scan_verified(
    toks: &[u32],
    scanned: &mut usize,
    pos: usize,
    eos: &[u32],
) -> Option<usize> {
    if pos + 1 <= *scanned {
        return None;
    }
    let r = first_eos(&toks[..pos + 1], *scanned, eos);
    *scanned = pos + 1;
    r
}
