use super::*;

/// command-buffer sequence of a GPU-driven loop. wait(v) marks a point where the following GPU work needs the host to
/// have signaled `ev` >= v. Overlap mode encodes a GPU wait; host-gated mode (default) ends the current command buffer
/// and commits the next one only once the host has signaled v (the encode of that next buffer still overlaps the GPU).
pub struct CbSeq<'a> {
    q: &'a CommandQueueRef,
    ev: &'a SharedEventRef,
    gpu_wait: bool,
    cur: Option<CommandBuffer>,
    gate: u64,
    gate_next: u64,
    pub cbs: Vec<CommandBuffer>,
}
impl<'a> CbSeq<'a> {
    pub fn new(q: &'a CommandQueueRef, ev: &'a SharedEventRef) -> Self {
        CbSeq {
            q,
            ev,
            gpu_wait: gpu_wait_host(),
            cur: None,
            gate: 0,
            gate_next: 0,
            cbs: Vec::new(),
        }
    }
    /// the command buffer being encoded (created on demand)
    pub fn cb(&mut self) -> CommandBuffer {
        if self.cur.is_none() {
            self.cur = Some(self.q.new_command_buffer().to_owned());
            self.gate = std::mem::take(&mut self.gate_next);
        }
        self.cur.as_ref().unwrap().clone()
    }
    pub fn wait(&mut self, v: u64) {
        if self.gpu_wait {
            self.cb().encode_wait_for_event(self.ev, v);
        } else {
            self.commit_cur();
            self.gate_next = v;
        }
    }
    /// end of a chunk: overlap mode commits (the original per-chunk batching); host-gated mode keeps encoding into the
    /// current buffer (its boundaries are the host dependencies)
    pub fn chunk_end(&mut self) {
        if self.gpu_wait {
            self.commit_cur();
        }
    }
    fn commit_cur(&mut self) {
        if let Some(cb) = self.cur.take() {
            if self.gate > 0 {
                host_wait(
                    self.ev,
                    self.gate,
                    "CbSeq: host did not release command buffer gate",
                );
            }
            cb.commit();
            self.cbs.push(cb);
            self.gate = 0;
        }
    }
    /// R72-3: commit the current command buffer now (host-gated: after its gate)
    pub fn flush(&mut self) {
        self.commit_cur();
    }
    /// commit what is left and return every committed command buffer (for cb_wait_all)
    pub fn finish(mut self) -> Vec<CommandBuffer> {
        self.commit_cur();
        std::mem::take(&mut self.cbs)
    }
}
/// host spin-wait until `ev` >= v, bounded by Q38_EV_TIMEOUT (abort after releasing every live event)
pub fn host_wait(ev: &SharedEventRef, v: u64, what: &str) {
    let tw = std::time::Instant::now();
    while ev.signaled_value() < v {
        std::hint::spin_loop();
        if tw.elapsed().as_secs_f64() > ev_timeout() {
            let sv = ev.signaled_value();
            ev_release_all();
            eprintln!(
                "{what}: event {sv} < {v} after {:.0} s, aborting",
                ev_timeout()
            );
            std::process::abort();
        }
    }
}

/// Fatal-crash / panic guards for standalone legacy GPU overlap loops (`gen_x`): never touches
/// termination signals (`SIGTERM`, `SIGINT`, `SIGHUP`) so callers such as `erallm serve` keep
/// graceful shutdown handlers intact, and skips any crash signal that already has a non-`SIG_DFL`
/// handler installed.
pub fn install_gpu_guards() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            ev_release_all();
            prev(info);
        }));
        extern "C" fn on_fatal(sig: libc::c_int) {
            ev_release_raw();
            unsafe {
                libc::signal(sig, libc::SIG_DFL);
                libc::raise(sig);
            }
        }
        for s in [
            libc::SIGABRT,
            libc::SIGSEGV,
            libc::SIGBUS,
            libc::SIGILL,
            libc::SIGFPE,
        ] {
            unsafe {
                let mut cur: libc::sigaction = std::mem::zeroed();
                if libc::sigaction(s, std::ptr::null(), &mut cur) != 0
                    || cur.sa_sigaction != libc::SIG_DFL
                {
                    continue;
                }
                let mut sa: libc::sigaction = std::mem::zeroed();
                sa.sa_sigaction = on_fatal as extern "C" fn(libc::c_int) as usize;
                sa.sa_flags = libc::SA_RESETHAND | libc::SA_ONSTACK;
                libc::sigemptyset(&mut sa.sa_mask);
                libc::sigaction(s, &sa, std::ptr::null_mut());
            }
        }
    });
}
/// host spin-wait limit on a GPU-driven loop's shared event (Q38_EV_TIMEOUT s, default 10; E8P5 experts: 300, R72: the
/// 82 GB first residency + token-by-token prompt takes 19-24 s before token 1): gen / bgen / gen_mtp / bmtp abort when the
/// GPU does not reach the next token / step in time (raise it under MTL_SHADER_VALIDATION=1)
pub fn ev_timeout() -> f64 {
    static T: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("Q38_EV_TIMEOUT")
            .map(|v| v.parse().unwrap())
            .unwrap_or(
                if crate::moe_frt::e8p5_on()
                    || crate::moe_frt::e8p4_on()
                    || crate::moe_frt::moe_mix().is_some()
                {
                    300.0
                } else {
                    10.0
                },
            )
    })
}
/// wait for a command buffer with a timeout (Q38_CB_TIMEOUT s, default 30): a runaway GPU grid aborts the process instead
/// of blocking forever; panics on a command buffer error
pub fn cb_wait(cb: &CommandBufferRef) {
    cb_wait_n(cb, 0, 1)
}
fn cb_wait_n(cb: &CommandBufferRef, k: usize, n: usize) {
    static T: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let lim = *T.get_or_init(|| {
        std::env::var("Q38_CB_TIMEOUT")
            .map(|v| v.parse().unwrap())
            .unwrap_or(
                if crate::moe_frt::e8p5_on()
                    || crate::moe_frt::e8p4_on()
                    || crate::moe_frt::moe_mix().is_some()
                {
                    300.0
                } else {
                    30.0
                },
            )
    });
    let t0 = std::time::Instant::now();
    loop {
        match cb.status() {
            MTLCommandBufferStatus::Completed => return,
            MTLCommandBufferStatus::Error => {
                ev_release_all();
                panic!("command buffer {k}/{n} error")
            }
            _ => {}
        }
        if t0.elapsed().as_secs_f64() > lim {
            ev_release_all();
            eprintln!("cb_wait: command buffer {k}/{n} not done after {lim} s (runaway GPU work?), aborting");
            std::process::abort();
        }
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
}
/// wait for a sequence of command buffers committed to one queue, in commit order: each gets its own Q38_CB_TIMEOUT
/// budget, started when the previous one completed (a serial queue runs cbs[k] after cbs[k-1]), so a long generation or
/// a long prompt never trips the runaway guard while a single stuck command buffer still does
pub fn cb_wait_all(cbs: &[CommandBuffer]) {
    for (k, cb) in cbs.iter().enumerate() {
        cb_wait_n(cb, k, cbs.len());
    }
}
/// Q38_DBG_OFF=ix,egu,attn: debug, gating sites back to direct dispatches
pub(crate) fn dbg_off(k: &str) -> bool {
    std::env::var("Q38_DBG_OFF")
        .map(|v| v.split(',').any(|x| x == k))
        .unwrap_or(false)
}
/// Q38_DYN_DUAL: the M = 3 variant of an M > 3 configuration (K-sliced layouts keep the step's M)
pub(super) fn mma8_lo(c: &crate::mma8::M8) -> crate::mma8::M8 {
    let mut c3 = crate::mma8::cfg_s(c.k, c.n, 3, c.ns, c.xst, c.yst);
    if c.ns > 1 {
        c3.ml = c.ml;
    }
    c3
}
/// Q38_MMA16: an 8 < M <= 16 configuration runs as one k_mma16 dispatch (only when compiled at `bmax()`).
pub(super) fn mma16_fits(c: &crate::mma8::M8) -> bool {
    c.mt > 8 && c.mt <= 16 && c.mt == bmax() && crate::mma8::mma16_on()
}
/// the <= `step`-column chunk at token c0 of an M > `step` configuration
pub(super) fn mma8_chunk_n(c: &crate::mma8::M8, c0: usize, step: usize) -> crate::mma8::M8 {
    let mt = (c.mt - c0).min(step);
    let mut cc = crate::mma8::cfg_s(c.k, c.n, mt, c.ns, c.xst, c.yst);
    if c.ns > 1 {
        cc.ml = c.ml;
    }
    cc
}
pub(super) fn mma8_cfgs() -> Vec<crate::mma8::M8> {
    let max_ck = mscr().min(8);
    let all: Vec<crate::mma8::M8> = (1..=mscr())
        .filter(|&mt| mt <= 8 || mt == bmax())
        .flat_map(|mt| {
            mma8_n()
                .into_iter()
                .map(move |n| crate::mma8::cfg(2560, n, mt))
                .chain([
                    crate::mma8::cfg_s(1024, 2560, mt, 6, 1024, 2560),
                    crate::mma8::cfg_s(640, 2560, mt, 1, 640, 11 * 2560),
                ])
        })
        .collect();
    // M > max_ck: the chunk kernels
    let mut v: Vec<crate::mma8::M8> = vec![];
    for c in all {
        if c.mt > max_ck && !mma16_fits(&c) {
            for c0 in (0..c.mt).step_by(max_ck) {
                v.push(mma8_chunk_n(&c, c0, max_ck));
            }
        } else {
            if c.mt > 3 && c.mt <= MMAX {
                v.push(mma8_lo(&c));
            }
            v.push(c);
        }
    }
    let mut seen = std::collections::HashSet::new();
    v.retain(|c| seen.insert(c.name()));
    v
}
/// in place: ns row-major [n][m.k] slices (back to back) -> the MMA tile order
pub(super) fn mma8_repack(a: &Arena, m: &M, ns: usize) {
    let kk = m.k;
    for sl in 0..ns {
        let p = unsafe { a.ptr.add(m.q as usize + sl * m.n * kk) };
        let src = unsafe { std::slice::from_raw_parts(p, m.n * kk) }.to_vec();
        let w = crate::mma8::repack(&src, m.n, kk);
        unsafe {
            std::ptr::copy_nonoverlapping(w.as_ptr(), p, w.len());
        }
    }
}
pub(super) const DENSE: [&str; 7] = [
    "k_hcdown", "k_hcup", "k_out6", "k_gin", "k_ain", "k_plekv", "k_rsh",
];
pub(super) fn g1(n: usize) -> MTLSize {
    MTLSize::new(n as u64, 1, 1)
}
/// kernel name of the M-token variant
pub(super) fn mname(k: &str, m: usize) -> String {
    if m == 1 {
        k.to_string()
    } else {
        format!("{k}_m{m}")
    }
}
const PROF_SB: usize = 4096;

impl<'a> Prof<'a> {
    pub fn new(dev: &Device, cb: &'a CommandBufferRef, cap: usize) -> Prof<'a> {
        let mk = || {
            let d = CounterSampleBufferDescriptor::new();
            d.set_storage_mode(MTLStorageMode::Shared);
            d.set_sample_count(cap.min(PROF_SB) as u64);
            let cs = dev.counter_sets();
            d.set_counter_set(
                cs.iter()
                    .find(|c| c.name() == "timestamp")
                    .expect("timestamp counter set"),
            );
            dev.new_counter_sample_buffer_with_descriptor(&d).unwrap()
        };
        Prof {
            cb,
            sb: mk(),
            sbx: (1..cap.div_ceil(PROF_SB)).map(|_| mk()).collect(),
            n: std::cell::Cell::new(0),
            names: Default::default(),
            mps_gaps: Default::default(),
            cap,
        }
    }
    pub fn count(&self) -> usize {
        self.n.get()
    }
    /// Record an MPS pass encoded directly on `cb` between compute dispatch `n - 1` and `n`.
    pub(crate) fn record_mps_gap(&self, name: String) {
        self.mps_gaps.borrow_mut().push((self.n.get(), name));
    }
    /// Whether any MPS pass was encoded directly onto `cb` (requires post-wait counter resolve).
    pub fn has_mps_gaps(&self) -> bool {
        !self.mps_gaps.borrow().is_empty()
    }
    /// Append recorded MPS inter-dispatch interval estimates `(prev_end, next_start)` to `pfprof`
    /// arrays, tagged `[gap_est]` (includes encoder/schedule boundary gaps, not pure GEMM busy time).
    pub fn append_mps_gaps(&self, names: &mut Vec<String>, ts: &mut Vec<u64>) {
        let n = self.n.get();
        if ts.len() < 2 * n {
            return;
        }
        for (next_i, name) in self.mps_gaps.borrow().iter() {
            if *next_i > 0 && *next_i < n {
                let t0 = ts[2 * (*next_i - 1) + 1];
                let t1 = ts[2 * (*next_i)];
                names.push(format!("{name}[gap_est]"));
                ts.push(t0);
                ts.push(t1);
            }
        }
    }
    /// resolve the first n dispatches' (start, end) samples into dst (16 B per dispatch)
    pub fn resolve(&self, cb: &CommandBufferRef, n: usize, dst: &Buffer) {
        let bl = cb.new_blit_command_encoder();
        for (j, sb) in std::iter::once(&self.sb).chain(self.sbx.iter()).enumerate() {
            let a = (j * PROF_SB).min(2 * n);
            let b = ((j + 1) * PROF_SB).min(2 * n);
            if b > a {
                bl.resolve_counters(
                    sb,
                    metal::NSRange::new(0, (b - a) as u64),
                    dst,
                    (8 * a) as u64,
                );
            }
        }
        bl.end_encoding();
    }
    pub(super) fn next(&self, name: String) -> &'a ComputeCommandEncoderRef {
        let i = self.n.get();
        assert!(2 * i + 1 < self.cap, "kprof: sample buffer full");
        self.n.set(i + 1);
        self.names.borrow_mut().push(name);
        let d = ComputePassDescriptor::new();
        let a = d.sample_buffer_attachments().object_at(0).unwrap();
        let (j, o) = (2 * i / PROF_SB, (2 * i % PROF_SB) as u64);
        a.set_sample_buffer(if j == 0 { &self.sb } else { &self.sbx[j - 1] });
        a.set_start_of_encoder_sample_index(o);
        a.set_end_of_encoder_sample_index(o + 1);
        self.cb.compute_command_encoder_with_descriptor(d)
    }
    #[cfg(test)]
    pub(crate) fn next_for_test(&self, name: String) -> &'a ComputeCommandEncoderRef {
        self.next(name)
    }
}

/// Q38_CONC=1: concurrent compute encoders (gen / gen_mtp) with a buffer-scope barrier before every dispatch except the
/// ones marked independent of their predecessor (Enc::par_next): same kernels and arithmetic, overlapping small dispatches
/// ADR-0003 Rank 2: stays default OFF (`0` = serial encoders). MetalStepDevice encoders follow it via `step_encoder`;
/// static barrier audit in docs/METAL_RANK2_WAVE1.md (GPU 0-ULP + MTL_SHADER_VALIDATION gate still pending)
pub static CONC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn conc() -> bool {
    CONC.load(std::sync::atomic::Ordering::Relaxed)
}
pub fn bar(e: &ComputeCommandEncoderRef) {
    use metal::objc::{msg_send, sel, sel_impl};
    if conc() {
        let _: () = unsafe { msg_send![e, memoryBarrierWithScope: 1u64] };
    }
}
/// a compute encoder of the step kind (concurrent under Q38_CONC)
pub fn step_encoder(cb: &CommandBufferRef) -> &ComputeCommandEncoderRef {
    if conc() {
        cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent)
    } else {
        cb.new_compute_command_encoder()
    }
}
/// Pure M2 shared-projection PF dispatch gate (`stq_dense`, `a8_g128`, `ple_kv`, `hc`, and MTP `fce`/`fch`):
/// requires explicit prompt-prefill caller context, `Q38_PREFILL_PF != 0`, and logical token count `> 6` so
/// ordinary decode, batched decode (`step_b`), batched MTP verify (`step_m`), and small MTP prefill tails (`4 * mc`)
/// stay off shared `*_pf` kernels. Prefill-only kernels inside `prefill_layer` have their own gates: GDN PF runs
/// whenever `pf_on` (`mt >= 1`), QSA/attention PF runs when `pf_on && mt > 1`, and MoE/router PF runs when `pf_on && mt > 6`.
#[inline]
pub(crate) fn pf_dispatch_eligible(in_prefill: bool, logical_mt: usize, pf_env_on: bool) -> bool {
    in_prefill && pf_env_on && logical_mt > 6
}
