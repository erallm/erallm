use super::*;

/// R72: EMB_Q(W, t, i) = the MLX code of element i of embedding row t (st::emb_bits: 4-bit [V][PD/8] | 8-bit [V][PD/4] u32,
/// LSB first; scales / biases [V][PD/64] bf16 either way); shared by k_embed and k_mtp_in
pub fn emb_q_msl() -> String {
    match crate::st::emb_bits() {
        4 => "#define EMB_Q(W, t, i) ((W[(t) * (PD / 8u) + (i) / 8u] >> (4u * ((i) % 8u))) & 15u)"
            .into(),
        8 => "#define EMB_Q(W, t, i) ((W[(t) * (PD / 4u) + (i) / 4u] >> (8u * ((i) % 4u))) & 255u)"
            .into(),
        b => panic!("{b}-bit embed_tokens"),
    }
}

#[allow(dead_code)]
pub fn ple_msl(d: usize, nst: usize, eps: f32, nslot: usize) -> String {
    ple_msl_cfg(d, nst, d / 16, VOCAB_SIZE, eps, nslot)
}

/// The engine's dense argmax kernel (`k_argmax`, emitted into the PLE library; also the dense `lm_head` greedy step).
pub const K_ARGMAX_MSL: &str = r#"// dense argmax over n values (ties -> lowest index; non-finite/empty -> sentinel 0xFFFFFFFFu): 1 TG x 1024
kernel void k_argmax(device const float* y [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& n [[buffer(2)]], constant uint& oi [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float bv[32]; threadgroup uint bi[32]; threadgroup uint bbad[32];
  float m = -INFINITY; uint mi = 0xFFFFFFFFu; bool bad = false;
  for (uint i = tid; i < n; i += 1024) {
    const float v = y[i];
    if (isnan(v) || isinf(v)) { if (isnan(v) || v > 0.0f) bad = true; }
    else if (mi == 0xFFFFFFFFu || v > m) { m = v; mi = i; }
  }
  const bool sg_bad = simd_any(bad);
  const bool sg_ok = !sg_bad && simd_any(mi != 0xFFFFFFFFu);
  const float sm = sg_ok ? simd_max(m) : -INFINITY;
  const uint si = sg_ok ? simd_min((mi != 0xFFFFFFFFu && m == sm) ? mi : 0xFFFFFFFFu) : 0xFFFFFFFFu;
  if (lane == 0) { bv[sg] = sm; bi[sg] = si; bbad[sg] = sg_bad ? 1u : 0u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const bool g_bad = simd_any(bbad[lane] != 0u);
    m = bv[lane]; mi = bi[lane];
    const bool g_ok = !g_bad && simd_any(mi != 0xFFFFFFFFu);
    const float fm = g_ok ? simd_max(m) : -INFINITY;
    const uint fi = g_ok ? simd_min((mi != 0xFFFFFFFFu && m == fm) ? mi : 0xFFFFFFFFu) : 0xFFFFFFFFu;
    if (lane == 0) out[oi] = (g_ok && fi < n) ? fi : 0xFFFFFFFFu;
  }
}"#;

pub fn ple_msl_cfg(
    d: usize,
    nst: usize,
    ple_hdim: usize,
    vocab: usize,
    eps: f32,
    nslot: usize,
) -> String {
    assert!(
        ple_hdim % 32 == 0 && d == 16 * ple_hdim,
        "ple_msl_cfg: d={d} ple_hdim={ple_hdim}"
    );
    let slotb = slot_4bit_for(ple_hdim);
    let w_u32 = ple_hdim / 8;
    let sb_h = ple_hdim / 32;
    let sc_off = 16 * (ple_hdim / 2);
    let bi_off = sc_off + 16 * sb_h * 2;
    let src = crate::model_cfg::norm_msl(format!(
        r#"
constant constexpr uint PD = {d}, PNST = {nst}, PNSLOT = {nslot}, PRING = 16, PV = {vocab}, PLE_HDIM = {ple_hdim};
constant constexpr float PEPS = {eps:e}f;
inline float bfp(ushort h) {{ return as_type<float>(uint(h) << 16); }}
{embq}
inline float rbf(float f) {{ uint u = as_type<uint>(f); u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u; return as_type<float>(u); }}
// grid: (PD/256, M) TGs x 256. W [V][PD/8] u32 (MLX 4-bit), S/B [V][PD/64] bf16. Token j of the step: toks[ctl.pos + j] -> h + j * PNST * PD
kernel void k_embed(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]], device const ushort* B [[buffer(2)]],
    device const uint* toks [[buffer(3)]], device float* h [[buffer(4)]], device const uint* ctl [[buffer(5)]], uint2 gid [[thread_position_in_grid]]) {{
  const uint i = gid.x; h += gid.y * PNST * PD;
  const uint t = toks[ctl[0] + gid.y];
  if (t >= PV) {{
    for (uint s = 0; s < PNST; s++) h[s * PD + i] = NAN;
    return;
  }}
  const uint q = EMB_Q(W, t, i);
  const uint g = t * (PD / 64) + i / 64;
  const float v = rbf(bfp(S[g]) * float(q) + bfp(B[g]));
  for (uint s = 0; s < PNST; s++) h[s * PD + i] = v;
}}
// grid: (PD/256, M) TGs x 256. 16 heads x PLE_HDIM dims from the staging slot of position ctl.pos + t
kernel void k_ple_emb(device const uchar* stage [[buffer(0)]], device float* emb [[buffer(1)]], device const uint* ctl [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {{
  const uint i = gid.x; emb += gid.y * PD;
  device const uchar* slot = stage + ((ctl[0] + gid.y) % PNSLOT) * {slotb}u;
  const uint j = i / PLE_HDIM, dd = i % PLE_HDIM;
  device const uint* w = (device const uint*)(slot) + j * {w_u32}u;
  device const ushort* sc = (device const ushort*)(slot + {sc_off}u) + j * {sb_h}u;
  device const ushort* bi = (device const ushort*)(slot + {bi_off}u) + j * {sb_h}u;
  const uint q = (w[dd / 8] >> (4 * (dd % 8))) & 15u;
  emb[i] = rbf(bfp(sc[dd / 32]) * float(q) + bfp(bi[dd / 32]));
}}
inline float tg_sum(float v, threadgroup float* red, uint lane, uint sg) {{
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) red[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f; for (uint k = 0; k < 32; k++) t += red[k];
  return t;
}}
// grid: (PNST, M) TGs x 1024 (one stream of one token each). kv = [key (PNST*PD) | val (PD)] per token;
kernel void k_ple(device float* h [[buffer(0)]], device const float* kv [[buffer(1)]], device const ushort* nk [[buffer(2)]],
    device const ushort* nq [[buffer(3)]], device const ushort* nc [[buffer(4)]], device const ushort* cw [[buffer(5)]],
    device float* ring [[buffer(6)]], device const uint* ctl [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float red[32];
  const uint s = tgp.x, pos = ctl[0] + tgp.y; h += tgp.y * PNST * PD; kv += tgp.y * (PNST + 1) * PD;
  constexpr uint NI = (PD + 1023) / 1024;
  float kk[NI], hh[NI];
  float ssk = 0.0f, ssq = 0.0f;
  #pragma unroll
  for (uint u = 0; u < NI; u++) {{ uint i = tid + 1024 * u; kk[u] = 0.0f; hh[u] = 0.0f;
    if (i < PD) {{ kk[u] = kv[s * PD + i]; hh[u] = h[s * PD + i]; ssk += kk[u] * kk[u]; ssq += hh[u] * hh[u]; }} }}
  ssk = tg_sum(ssk, red, lane, sg); ssq = tg_sum(ssq, red, lane, sg);
  const float rk = rsqrt(ssk / float(PD) + PEPS), rq = rsqrt(ssq / float(PD) + PEPS);
  float dt = 0.0f;
  #pragma unroll
  for (uint u = 0; u < NI; u++) {{ uint i = tid + 1024 * u; if (i < PD) dt += (kk[u] * rk * (bfp(nk[s * PD + i]) + NORM_OFF)) * (hh[u] * rq * (bfp(nq[s * PD + i]) + NORM_OFF)); }}
  dt = tg_sum(dt, red, lane, sg) / sqrt(float(PD));
  const float gt = sign(dt) * sqrt(max(abs(dt), 1e-6f));
  const float sgm = 1.0f / (1.0f + exp(-gt));
  float gd[NI]; float ssg = 0.0f;
  #pragma unroll
  for (uint u = 0; u < NI; u++) {{ uint i = tid + 1024 * u; gd[u] = 0.0f; if (i < PD) {{ gd[u] = sgm * kv[PNST * PD + i]; ssg += gd[u] * gd[u]; }} }}
  ssg = tg_sum(ssg, red, lane, sg);
  const float rg = rsqrt(ssg / float(PD) + PEPS);
  const uint r0 = (pos + 7u) % PRING, r6 = (pos + 10u) % PRING, r3 = (pos + 13u) % PRING, rw = pos % PRING;
  #pragma unroll
  for (uint u = 0; u < NI; u++) {{ uint i = tid + 1024 * u; if (i < PD) {{
    const uint c = s * PD + i;
    const float n = gd[u] * rg * (bfp(nc[c]) + NORM_OFF);
    const float cv = bfp(cw[4 * c]) * ring[r0 * PNST * PD + c] + bfp(cw[4 * c + 1]) * ring[r6 * PNST * PD + c]
                   + bfp(cw[4 * c + 2]) * ring[r3 * PNST * PD + c] + bfp(cw[4 * c + 3]) * n;
    ring[rw * PNST * PD + c] = n;
    h[c] = hh[u] + (gd[u] + cv / (1.0f + exp(-cv)));
  }} }}
}}
{argmax}
"#,
        embq = emb_q_msl(),
        argmax = K_ARGMAX_MSL
    ));
    let (k0, k1) = (
        src.find("kernel void k_ple(").unwrap(),
        src.find("// dense argmax").unwrap(),
    );
    let w2 = src[k0..k1].replacen("kernel void k_ple(", "kernel void k_ple_w2(", 1);
    assert!(w2.contains("pos = ctl[0] + tgp.y;"));
    src.clone() + &w2.replacen("pos = ctl[0] + tgp.y;", "pos = ctl[0] + 3u + tgp.y;", 1)
}

/// The host side of the n-gram embedding: hashed row ids (q4ref.ngram_indices for one position, EOS-aware history)
/// and the row gather from the native v1 RAM-resident O(1) `Q4PLES1` trellis-w15 table (writes only 64 B of
/// `u32` row IDs per position, zero SSD `pread`).
pub struct Ngram {
    /// Manifest-declared `Q4PLES1` table (`aux_containers.ple`).
    pub trellis: Q4Ples1Table,
    /// Per-head PLE dimension (equals the table header `head_dim`).
    pub ple_hdim: usize,
    /// N-gram hash multipliers.
    pub mult: [i64; 3],
    /// Per-head hash table sizes.
    pub sizes: [i64; 16],
    /// Per-head row offsets.
    pub offs: [i64; 16],
    /// History sentinel token.
    pub eos: u32,
    /// Vocabulary bound for row-id validation.
    pub vocab_size: usize,
}

impl Ngram {
    pub fn open(
        model: &std::path::Path,
        mult: [i64; 3],
        sizes: [i64; 16],
        offs: [i64; 16],
        eos: u32,
    ) -> Ngram {
        let cfg = crate::model_cfg::global_cfg();
        Self::open_with_vocab(model, mult, sizes, offs, eos, cfg.ple_head_dim, cfg.vocab)
    }

    pub fn open_with_vocab(
        model: &std::path::Path,
        mult: [i64; 3],
        sizes: [i64; 16],
        offs: [i64; 16],
        eos: u32,
        ple_hdim: usize,
        vocab_size: usize,
    ) -> Ngram {
        let sp = manifest_ple_path(model)
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| {
                panic!(
                    "PLE {}: manifest.json declares no aux_containers.ple Q4PLES1 table",
                    model.display()
                )
            });
        Self::open_table(&sp, mult, sizes, offs, eos, ple_hdim, vocab_size)
    }

    /// Open an explicit `Q4PLES1` table file (used by `open_with_vocab` and synthetic fixtures).
    pub fn open_table(
        path: &std::path::Path,
        mult: [i64; 3],
        sizes: [i64; 16],
        offs: [i64; 16],
        eos: u32,
        ple_hdim: usize,
        vocab_size: usize,
    ) -> Ngram {
        let table = Q4Ples1Table::open(path).unwrap_or_else(|e| panic!("Q4PLES1 PLE table: {e}"));
        let hd = table.header.head_dim;
        validate_ple_head_dim(hd, ple_hdim, "Q4PLES1", path).unwrap_or_else(|e| panic!("{e}"));
        Ngram {
            trellis: table,
            ple_hdim: hd,
            mult,
            sizes,
            offs,
            eos,
            vocab_size,
        }
    }
    pub fn slot_bytes(&self) -> usize {
        SLOT_TRELLIS_IDS
    }
    pub fn weight_scale(&self) -> f32 {
        self.trellis.header.weight_scale
    }
    /// Checked n-gram row ids for `t0` given previous tokens `p1`, `p2` (rejects `tok >= vocab_size` / `u32::MAX`).
    pub fn try_rows(&self, t0: u32, p1: Option<u32>, p2: Option<u32>) -> Result<[i64; 16], String> {
        validate_token(t0, self.vocab_size, "ple::Ngram::rows(t0)")?;
        if let Some(t) = p1 {
            validate_token(t, self.vocab_size, "ple::Ngram::rows(p1)")?;
        }
        if let Some(t) = p2 {
            validate_token(t, self.vocab_size, "ple::Ngram::rows(p2)")?;
        }
        let e = self.eos;
        let s1 = p1.unwrap_or(e);
        let s2 = if s1 == e { e } else { p2.unwrap_or(e) };
        let sh = [t0 as i64, s1 as i64, s2 as i64];
        let mut r = [0i64; 16];
        for ng in 2..=3usize {
            let st = (ng - 2) * 8;
            let mut m = sh[0].wrapping_mul(self.mult[0]);
            for q in 1..ng {
                m ^= sh[q].wrapping_mul(self.mult[q]);
            }
            for j in 0..8 {
                if self.sizes[st + j] <= 0 {
                    return Err(format!(
                        "ple::Ngram::rows: non-positive head size at head {}",
                        st + j
                    ));
                }
                r[st + j] = m.rem_euclid(self.sizes[st + j]) + self.offs[st + j];
            }
        }
        Ok(r)
    }
    /// row ids for the token at position t given the two previous tokens (None = before the sequence start = EOS)
    pub fn rows(&self, t0: u32, p1: Option<u32>, p2: Option<u32>) -> [i64; 16] {
        self.try_rows(t0, p1, p2).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn gather(&self, rows: &[i64; 16], dst: &mut [u8]) {
        let sb = self.slot_bytes();
        assert!(
            dst.len() >= sb,
            "ple::Ngram::gather: dst len {} < slot_bytes {sb}",
            dst.len()
        );
        // RAM-resident O(1) GPU lookup: stage only the 16 u32 row IDs (64 B, zero SSD pread).
        let max_rows = self.trellis.header.total_rows as i64;
        for (h, &r) in rows.iter().enumerate() {
            assert!(
                r >= 0 && r < max_rows,
                "ple::Ngram::gather(trellis): row {r} >= {max_rows}"
            );
            dst[4 * h..4 * (h + 1)].copy_from_slice(&(r as u32).to_le_bytes());
        }
    }
    pub fn gather_n<'a>(&self, rows: &[[i64; 16]], dst: &mut dyn FnMut(usize) -> &'a mut [u8]) {
        let sb = self.slot_bytes();
        for (p, r) in rows.iter().enumerate() {
            let d = dst(p);
            assert!(
                d.len() >= sb,
                "ple::Ngram::gather_n(trellis): dst({p}) len {} < slot_bytes {sb}",
                d.len()
            );
            self.gather(r, d);
        }
    }
}
