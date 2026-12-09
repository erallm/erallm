//! The native MTP head (one speculative token), semantics = mlx_vlm speculative/drafters/qwen4_exp_mtp:
//!   e  = fc_embedding(rms(embed(t_{i+1})) * w_e)                       (2560)
//!   hs = rms_global(h_i) * w_h  (one RMS over all 4 x 2560 target pre-mixer hidden values), as 4 streams
//!   x_s = e + fc_hidden(hs_s)                                           (4 x 2560, the MTP layer input)
//!   y  = Qwen4ExpDecoderLayer(x) (full attention with its own KV cache + HC + MoE; = a main attention layer)
//!   draft = argmax lm_head(hyper_connection_mixer_mtp(y))               (shared lm_head: lmh38)
//! The MTP position is the target position i (its KV cache row i holds (h_i, t_{i+1})).
use crate::eng::{self, Arena, Enc, HcW, Layer, Loader, Scr, St, M, MMAX};
use metal::*;

pub const P: &str = "language_model.mtp.";

pub fn mtp_msl(eps: f32) -> String {
    format!(
        r#"
constant constexpr float MEPS = {eps:e}f;
// grid (2, M) x 1024, token j of the step: tg 0: embedding row of src[j] (bf16-rounded like k_embed) -> rms * w_e -> en + j * PD;
// tg 1: global rms of h + j * PNST * PD (4 x 2560) * w_h -> hs + j * PNST * PD
kernel void k_mtp_in(device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]], device const ushort* B [[buffer(2)]],
    device const uint* src [[buffer(3)]], device const ushort* we [[buffer(4)]], device const float* h [[buffer(5)]],
    device const ushort* wh [[buffer(6)]], device float* en [[buffer(7)]], device float* hs [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup float red[32];
  const uint tg = tgp.x, j = tgp.y; h += j * PNST * PD; en += j * PD; hs += j * PNST * PD;
  if (tg == 0) {{
    constexpr uint NI_D = (PD + 1023u) / 1024u;
    const uint t = src[j];
    if (t >= PV) {{
      for (uint u = 0u; u < NI_D; u++) {{ const uint i = tid + 1024u * u; if (i < PD) en[i] = NAN; }}
      return;
    }}
    float v[NI_D]; float ss = 0.0f;
    #pragma unroll
    for (uint u = 0u; u < NI_D; u++) {{ const uint i = tid + 1024u * u; v[u] = 0.0f;
      if (i < PD) {{ const uint q = EMB_Q(W, t, i); const uint g = t * (PD / 64) + i / 64;
        v[u] = rbf(bfp(S[g]) * float(q) + bfp(B[g])); ss += v[u] * v[u]; }} }}
    ss = tg_sum(ss, red, lane, sg);
    const float r = rsqrt(ss / float(PD) + MEPS);
    #pragma unroll
    for (uint u = 0u; u < NI_D; u++) {{ const uint i = tid + 1024u * u; if (i < PD) en[i] = v[u] * r * bfp(we[i]); }}
  }} else {{
    constexpr uint NI_H = (PNST * PD + 1023u) / 1024u;
    float v[NI_H]; float ss = 0.0f;
    #pragma unroll
    for (uint u = 0u; u < NI_H; u++) {{
      const uint i = tid + 1024u * u;
      v[u] = (i < PNST * PD) ? h[i] : 0.0f;
      ss += v[u] * v[u];
    }}
    ss = tg_sum(ss, red, lane, sg);
    const float r = rsqrt(ss / float(PNST * PD) + MEPS);
    #pragma unroll
    for (uint u = 0u; u < NI_H; u++) {{ const uint i = tid + 1024u * u; if (i < PNST * PD) hs[i] = v[u] * r * bfp(wh[i]); }}
  }}
}}
// MTP layer input: h[s][i] = pe[i] + ph[s][i]   (grid.y = token)
kernel void k_mtp_fuse(device const float* pe [[buffer(0)]], device const float* ph [[buffer(1)]], device float* h [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {{
  const uint c = gid.x, j = gid.y; pe += j * PD; ph += j * PNST * PD; h += j * PNST * PD;
  if (c < PNST * PD) h[c] = pe[c % PD] + ph[c];
}}
// MTP verify step, sp = [g0, g1, draft] (main greedy at pos, pos + 1; the MTP draft of the surviving row).
// toks[pos + 1] holds this step's draft. k_mtp_sel (grid 40 x 256, after the M=2 MTP layer, read-only on toks): if the
// draft is accepted (== g0) the next draft comes from MTP row 1 (h_{{pos+1}}, g1): copy it to row 0 for the M=1 MTP mixer.
kernel void k_mtp_sel(device const uint* ctl [[buffer(0)]], device const uint* toks [[buffer(1)]], device const uint* sp [[buffer(2)]], device float* h [[buffer(3)]],
    uint c [[thread_position_in_grid]]) {{
  if (toks[ctl[0] + 1] == sp[0] && c < PNST * PD) h[c] = h[PNST * PD + c];
}}
// (1 thread) accepted -> pos' = pos + 2, toks[pos + 2] = g1; rejected -> pos' = pos + 1, toks[pos + 1] = g0 (resume from the
// token-0 checkpoint: acc = 0); toks[pos' + 1] = draft. lg[0] = tokens emitted by the step (1 or 2).
kernel void k_accept(device uint* ctl [[buffer(0)]], device uint* toks [[buffer(1)]], device const uint* sp [[buffer(2)]], device uint* lg [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {{
  if (tid != 0) return;
  const uint pos = ctl[0];
  if (toks[pos + 1] == sp[0]) {{ toks[pos + 2] = sp[1]; toks[pos + 3] = sp[2]; ctl[{ctlw}] = pos + 2; ctl[{ctlw} + 1] = 1u; lg[0] = 2u; }}
  else {{ toks[pos + 1] = sp[0]; toks[pos + 2] = sp[2]; ctl[{ctlw}] = pos + 1; ctl[{ctlw} + 1] = 0u; lg[0] = 1u; }}
}}
// M = 3 chained verify, sp = [g0, g1, g2, d1', d2'] (main greedy at pos .. pos + 2; the next step's two drafts).
// toks[pos + 1], toks[pos + 2] hold this step's drafts; A = tokens kept = 1 + [d1 == g0] + [d1 == g0 && d2 == g1].
// k_mtp_sel3 (grid 40 x 256, after the M=3 MTP layer, read-only on toks): MTP row A - 1 (h_{{pos+A-1}}, g_{{A-1}}) -> row 0
kernel void k_mtp_sel3(device const uint* ctl [[buffer(0)]], device const uint* toks [[buffer(1)]], device const uint* sp [[buffer(2)]], device float* h [[buffer(3)]],
    uint c [[thread_position_in_grid]]) {{
  const uint pos = ctl[0]; const bool a1 = toks[pos + 1] == sp[0]; const uint A = 1u + (a1 ? 1u : 0u) + ((a1 && toks[pos + 2] == sp[1]) ? 1u : 0u);
  if (A > 1u && c < PNST * PD) h[c] = h[(A - 1u) * PNST * PD + c];
}}
// (1 thread) pos' = pos + A, toks[pos'] = g_{{A-1}}, toks[pos' + 1] = d1'; next control block (pos', state: A = 3 -> 1 (final),
// A = 2 -> 2 (checkpoint after token 1), A = 1 -> 0 (checkpoint after token 0)); lg[0] = A
kernel void k_accept3(device uint* ctl [[buffer(0)]], device uint* toks [[buffer(1)]], device const uint* sp [[buffer(2)]], device uint* lg [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {{
  if (tid != 0) return;
  const uint pos = ctl[0]; const bool a1 = toks[pos + 1] == sp[0]; const uint A = 1u + (a1 ? 1u : 0u) + ((a1 && toks[pos + 2] == sp[1]) ? 1u : 0u);
  toks[pos + A] = sp[A - 1u]; toks[pos + A + 1u] = sp[3];
  ctl[{ctlw}] = pos + A; ctl[{ctlw} + 1] = {code}; lg[0] = A;
}}
// Q38_ADAPT: an M = 1 step inside the MTP loop accepts the target's greedy token (next block: pos + 1, code 1 = in place)
kernel void k_accept1(device uint* ctl [[buffer(0)]], device uint* toks [[buffer(1)]], device const uint* sp [[buffer(2)]], device uint* lg [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {{
  if (tid != 0) return;
  const uint pos = ctl[0]; toks[pos + 1u] = sp[0]; ctl[{ctlw}] = pos + 1u; ctl[{ctlw} + 1] = 1u; lg[0] = 1u;
}}
// (1 thread, ctl = the next (M = 3) step's block) its drafts after an M = 1 step: toks[pos' + 1] = d1, toks[pos' + 2] = d2
kernel void k_draft_m1(device const uint* ctl [[buffer(0)]], device uint* toks [[buffer(1)]], device const uint* sp [[buffer(2)]], uint tid [[thread_position_in_grid]]) {{
  if (tid == 0) {{ toks[ctl[0] + 1u] = sp[1]; toks[ctl[0] + 2u] = sp[2]; }}
}}
// (1 thread, ctl = the next step's block) toks[pos' + 2] = d2'
kernel void k_draft2(device const uint* ctl [[buffer(0)]], device uint* toks [[buffer(1)]], device const uint* sp [[buffer(2)]], uint tid [[thread_position_in_grid]]) {{
  if (tid == 0) toks[ctl[0] + 2u] = sp[4];
}}
// Extend-Only MTP + PLD (RADAR R51): an M = ctl[3] step (0 -> MMAX), toks[pos + 1 .. pos + M - 1] = d1, d2 (MTP) and the PLD
// continuation; sp = [g0 .. g_{{MMAX-1}}, d1', d2'] (d1' at sp[MMAX]); A = 1 + the longest accepted draft prefix
inline uint acc_x(device const uint* ctl, device const uint* toks, device const uint* sp) {{
  const uint pos = ctl[0], m = ctl[3] == 0u ? {mmax}u : min(ctl[3], {mmax}u);
  uint A = 1u;
  for (uint k = 0; k + 1u < m; k++) {{ if (toks[pos + 1u + k] != sp[k]) break; A++; }}
  return A;
}}
kernel void k_mtp_selx(device const uint* ctl [[buffer(0)]], device const uint* toks [[buffer(1)]], device const uint* sp [[buffer(2)]], device float* h [[buffer(3)]],
    uint c [[thread_position_in_grid]]) {{
  const uint A = acc_x(ctl, toks, sp);
  if (A > 1u && c < PNST * PD) h[c] = h[(A - 1u) * PNST * PD + c];
}}
// (1 thread) pos' = pos + A, toks[pos'] = g_{{A-1}}, toks[pos' + 1] = d1', next block (pos', 3 + A); ctl'[3] = this step's M
// (the PLD drafter may overwrite it); lg[0] = A
kernel void k_acceptx(device uint* ctl [[buffer(0)]], device uint* toks [[buffer(1)]], device const uint* sp [[buffer(2)]], device uint* lg [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {{
  if (tid != 0) return;
  const uint A = acc_x(ctl, toks, sp), pos = ctl[0];
  toks[pos + A] = sp[A - 1u]; toks[pos + A + 1u] = sp[{mmax}];
  ctl[{ctlw}] = pos + A; ctl[{ctlw} + 1] = 3u + A; ctl[{ctlw} + 3] = ctl[3]; lg[0] = A;
}}
kernel void k_draft2x(device const uint* ctl [[buffer(0)]], device uint* toks [[buffer(1)]], device const uint* sp [[buffer(2)]], uint tid [[thread_position_in_grid]]) {{
  if (tid == 0) toks[ctl[0] + 2u] = sp[{mmax} + 1u];
}}
// Extend-Only PLD drafter (RADAR R51 k_pld_draft_extend_m6; 1 TG x 256, after k_draft2x). The next step's [anchor, d1', d2']
// = toks[pos' .. pos' + 2] stay; the longest suffix match (n_min .. 8 tokens ending at d2', ties -> newest) over the last 4096
// committed positions (scan) and the whole context (3-gram hash ring, 4 newest positions per bucket) appends m_cap - 3
// continuation tokens toks[pos' + 3 ..]; cfg.z = 1: ctl'[3] = m_cap on a match, else 3 (dynamic M), 0: ctl'[3] unchanged.
// Hash ring: 3-grams ending at the committed positions [ctl[0], pos') inserted by thread 0 in order (deterministic).
inline uint pld_hash3(uint a, uint b, uint c) {{
  uint h = a * 2654435761u; h ^= b * 2246822519u; h = (h ^ (h >> 13)) * 3266489917u; h ^= c * 668265263u;
  return (h ^ (h >> 16)) & 65535u;
}}
inline uint pld_len(device const uint* toks, threadgroup const uint* tail, uint pe) {{
  uint ml = 3u; const uint mx = min(8u, pe + 1u);
  while (ml < mx && toks[pe - ml] == tail[7u - ml]) ml++;
  return ml;
}}
kernel void k_pldx(device uint* toks [[buffer(0)]], device const uint* ctl [[buffer(1)]], device uint* ctln [[buffer(2)]],
    device uint* ht [[buffer(3)]], device uint* hcur [[buffer(4)]], constant uint4& cfg [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {{
  threadgroup uint tail[8], best[8];
  const uint p0 = ctl[0], pos = ctln[0], n_min = max(cfg.x, 3u), m_cap = clamp(cfg.y, 3u, {mmax}u);
  if (tid == 0) {{
    for (uint p = p0; p < pos; p++) if (p >= 2u) {{
      const uint b = pld_hash3(toks[p - 2u], toks[p - 1u], toks[p]);
      ht[b * 4u + (hcur[b] & 3u)] = p + 1u; hcur[b] += 1u;   // stored p + 1 (0 = empty)
    }}
  }}
  if (tid < 8u) tail[tid] = pos + 2u >= 7u - tid ? toks[pos + 2u - (7u - tid)] : 0xFFFFFFFEu;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  uint sc = 0u;
  if (m_cap > 3u && pos >= n_min) {{
    const uint t7 = tail[7], t6 = tail[6], t5 = tail[5];
    const uint lo = pos > 4096u ? pos - 4096u : 2u;
    for (uint pe = lo + tid; pe < pos; pe += 256u) {{
      if (toks[pe] == t7 && toks[pe - 1u] == t6 && toks[pe - 2u] == t5) {{ const uint ml = pld_len(toks, tail, pe); if (ml >= n_min) sc = max(sc, (ml << 24) | (pe + 1u)); }}
    }}
    if (tid < 4u) {{
      const uint e = ht[pld_hash3(t5, t6, t7) * 4u + tid];
      if (e >= 3u && e <= pos) {{ const uint pe = e - 1u;
        if (toks[pe] == t7 && toks[pe - 1u] == t6 && toks[pe - 2u] == t5) {{ const uint ml = pld_len(toks, tail, pe); if (ml >= n_min) sc = max(sc, (ml << 24) | (pe + 1u)); }} }}
    }}
  }}
  sc = simd_max(sc);
  if (lane == 0) best[sg] = sc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {{
    uint g = 0u; for (uint k = 0; k < 8u; k++) g = max(g, best[k]);
    const uint cs = g & 0xFFFFFFu;
    uint am = 3u;
    // copy chain (cfg.w bit 1): position q's draft source is q - bd; alive while the newest verified token toks[pos] equals
    // its aligned source token (bd = 0: none)
    const uint bd = hcur[65537u];
    const bool ch = (cfg.w & 2u) != 0u && g == 0u && m_cap > 3u && bd != 0u && bd <= pos && toks[pos] == toks[pos - bd];
    if (g != 0u) {{ for (uint k = 0; k + 3u < m_cap; k++) toks[pos + 3u + k] = toks[cs + k]; am = m_cap; hcur[65537u] = pos + 3u - cs; }}
    else if (ch) {{ for (uint k = 0; k + 3u < m_cap; k++) toks[pos + 3u + k] = toks[pos + 3u + k - bd]; am = m_cap; }}
    else hcur[65537u] = 0u;
    if (cfg.z != 0u) ctln[3] = am;
    if ((cfg.w & 1u) != 0u) {{ hcur[65536u] += g != 0u ? 1u : 0u; hcur[65538u] += ch ? 1u : 0u;   // counters (diagnostics)
      const uint n = hcur[65539u]; if (n < 4096u) hcur[65540u + n] = (g != 0u ? 1u : 0u) | (ch ? 2u : 0u) | (am << 4) | (pos << 8); hcur[65539u] = n + 1u; }}   // per-call log
  }}
}}
// R51 S2 (Q38_PLD_DYN): the step's indirect threadgroup counts: class j's base (x, y) at ia[j], token t's copy at
// ia[{ian} (1 + t) + j] with y = 0 when t >= the step's active M (ctl[3], 0 = MMAX)
kernel void k_mact(device uint* ia [[buffer(0)]], device const uint* ctl [[buffer(1)]], uint g [[thread_position_in_grid]]) {{
  if (g >= {ian}u * ({mmax}u + 1u)) return;
  const uint t = g / {ian}u, j = g % {ian}u, m = ctl[3] == 0u ? {mmax}u : min(ctl[3], {mmax}u);
  device uint* o = ia + 3u * ({ian}u * (1u + t) + j);
  // t = MMAX: the Q38_DYN_DUAL row, active iff m <= 3 (the M = 3 variants)
  const bool on = t < {mmax}u ? t < m : m <= 3u;
  // hard caps (a corrupt base row must never become an unbounded grid): x <= 65535, y <= 64, z = 1
  o[0] = min(ia[3u * j], 65535u); o[1] = on ? min(ia[3u * j + 1u], 64u) : 0u; o[2] = 1u;
}}
"#,
        ctlw = eng::CTLW,
        ian = eng::IA_N,
        mmax = MMAX,
        code = if crate::gdnw::dc_on() {
            "3u + A"
        } else {
            "(A == 3u) ? 1u : ((A == 2u) ? 2u : 0u)"
        }
    ) + MTPDYN
}
/// Q38_MTP_DYN (R56 HybridSpec, pure Dinkelbach): after k_pldx (am = ctln[3]: m_cap on a PLD match, else 3) the next step's
/// M = argmax_{w in [3, am]} (1 + sum_{k < w} prod_{j <= k} p_j) / C(w), p_1 / p_2 = the MTP drafts' max-softmax (k_phat, ^ a),
/// p_k>2 = q (the PLD continuation tokens); df = [p1, p2, q, a, C1..C6, fix]; hist (uint, at df + 16) counts the chosen w.
/// R70 (df[11] != 0: Q38_DYN_CUMQ / VECQ, thresholds q_k at df[24 ..]): the MTP drafts (the only tokens with a model
/// confidence) are kept while the cumulative max-softmax holds, p1 >= q_0 and p1 p2 >= q_1; depth 0 failing gives w = 1
/// (df[12] = allow_m1) or 2, depth 1 failing w = 2, else the PLD continuation by the Dinkelbach rule over [3, am] as above.
/// df[11] = 2 (Q38_DYN_LOW): the Dinkelbach rule over [1, am] (needs C(1), C(2) of the masked M = 6 step)
const MTPDYN: &str = r#"
kernel void k_mtpdyn(device uint* ctln [[buffer(0)]], device float* df [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
  if (tid != 0) return;
  const uint am = ctln[3] == 0u ? 6u : ctln[3];
  const float a = df[3], q = df[2];
  const float p1 = pow(clamp(df[0], 0.0f, 1.0f), a), p2 = pow(clamp(df[1], 0.0f, 1.0f), a);
  uint w = 3u;
  const uint fix = as_type<uint>(df[10]);
  if (fix != 0u) w = fix;
  else if (as_type<uint>(df[11]) == 1u && p1 < df[24]) w = as_type<uint>(df[12]) != 0u ? 1u : 2u;
  else if (as_type<uint>(df[11]) == 1u && p1 * p2 < df[25]) w = 2u;
  else if (as_type<uint>(df[11]) == 2u) {
    // R70 Q38_DYN_LOW: the same Dinkelbach ratio over w in [1, am] (E[tokens | w] = 1 + p1 + p1 p2 + p1 p2 q + ..)
    float e = 1.0f, pr = 1.0f, best = e / df[4]; w = 1u;
    for (uint k = 2u; k <= am; k++) { pr *= k == 2u ? p1 : (k == 3u ? p2 : q); e += pr; const float r = e / df[3u + k]; if (r > best) { best = r; w = k; } }
  }
  else {
    float e = 1.0f + p1 + p1 * p2, pr = p1 * p2, best = e / df[3u + 3u];
    for (uint k = 4u; k <= am; k++) { pr *= q; e += pr; const float r = e / df[3u + k]; if (r > best) { best = r; w = k; } }
  }
  ctln[3] = w;
  device uint* h = (device uint*)(df + 16); h[w] += 1u;
}
"#;

pub struct Mtp {
    pub layer: Layer,
    a: Buffer,
    ne: u64,
    nh: u64,
    fce: M,
    fch: M,
    pub mx: HcW,
    en: Buffer,
    hs: Buffer,
    pe: Buffer,
    ph: Buffer,
}

impl Mtp {
    /// MTP layer sized for the default prefill rows (no Wave 2 tail merge; diagnostic / check paths).
    pub fn new(dev: &Device, ld: &Loader) -> Mtp {
        Self::with_rows(dev, ld, crate::prefill::prefill_alloc_rows(0))
    }

    /// `prefill_rows`: the session's allocated prefill chunk rows (`Scr::prefill_rows`).
    pub fn with_rows(dev: &Device, ld: &Loader, prefill_rows: usize) -> Mtp {
        Self::with_rows_and_mscr(dev, ld, prefill_rows, None)
    }

    pub fn with_rows_and_mscr(
        dev: &Device,
        ld: &Loader,
        prefill_rows: usize,
        bmax_rows: Option<usize>,
    ) -> Mtp {
        let cfg = crate::model_cfg::global_cfg();
        let (d, h) = (cfg.d, cfg.h());
        let layer = eng::load_layer_at(dev, ld, &format!("{P}layers.0."), cfg.nl, false);
        let names: Vec<&String> = ld
            .st
            .t
            .keys()
            .filter(|k| k.starts_with(P) && !k.contains(".layers."))
            .collect();
        let cap: usize = names.iter().map(|k| ld.bytes_of(k) + 256).sum::<usize>() + 4096;
        let mut a = Arena::new(dev, cap);
        let ne = ld.raw(&mut a, &format!("{P}pre_fc_norm_embedding.weight"));
        let nh = ld.raw(&mut a, &format!("{P}pre_fc_norm_hidden.weight"));
        let fce = ld.mat(&mut a, &[format!("{P}fc_embedding")], false, None);
        let fch = ld.mat(&mut a, &[format!("{P}fc_hidden")], false, None);
        let x = format!("{P}hyper_connection_mixer.");
        let mx = HcW {
            down: ld.mat(
                &mut a,
                &[format!("{x}input_mix_weight_down")],
                false,
                Some(1024),
            ),
            up: ld.mat(&mut a, &[format!("{x}input_mix_weight_up")], false, None),
            norm: ld.raw(&mut a, &format!("{x}hc_norm.weight")),
            inj: 0,
            cm: false,
        };
        assert_eq!((fce.n, fce.k, fch.n, fch.k), (d, d, d, d));
        let z = |label: &str, a: usize, b: usize| {
            let elems = eng::checked_scr_elems(label, &[a, b]).unwrap_or_else(|e| panic!("{e}"));
            let bytes = eng::checked_scr_f32_bytes(label, elems).unwrap_or_else(|e| panic!("{e}"));
            let buf = dev.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared);
            unsafe { std::ptr::write_bytes(buf.contents() as *mut u8, 0, bytes) };
            buf
        };
        let mr = bmax_rows
            .map_or_else(eng::mscr, |b| eng::MMAX.max(b))
            .max(prefill_rows); // rows: bmtp runs B x M; prefill <= alloc rows
        Mtp {
            layer,
            a: a.into_buf(),
            ne,
            nh,
            fce,
            fch,
            mx,
            en: z("mtp_en", mr, d),
            hs: z("mtp_hs", mr, h),
            pe: z("mtp_pe", mr, d),
            ph: z("mtp_ph", mr, h),
        }
    }

    /// draft for target position `pos`: consumes the target pre-mixer hidden in s.h and token s.toks[ti] (= t_{pos+1});
    /// leaves the MTP mixer output in s.mixed (the caller runs the lm_head) and the MTP pre-mixer hidden in s.h
    pub fn encode(&self, en: &Enc, s: &Scr, hd: &eng::Head, ti: usize, pos: usize) {
        self.encode_st(
            en,
            s,
            hd,
            (&s.toks, 4 * ti as u64),
            St { m: 1, c: pos },
            pos,
        );
        self.mixer(en, s, 1);
    }
    /// the MTP layer for st.m tokens: token j consumes the target pre-mixer hidden s.h + j * H and token src[j] (= the
    /// target's token after it) at MTP position ctl[st.c].pos + j (fills MTP KV rows); MTP pre-mixer hidden -> s.h + j * H
    pub fn encode_st(
        &self,
        en: &Enc,
        s: &Scr,
        hd: &eng::Head,
        src: (&BufferRef, u64),
        st: St,
        pos: usize,
    ) {
        let cfg = crate::model_cfg::global_cfg();
        let (d, h, d_tgs, h_tgs) = (cfg.d, cfg.h(), cfg.d_tgs32(), cfg.h_tgs256());
        let a: &BufferRef = &self.a;
        let mt = st.m;
        let masked = en.mact_state() != 0;
        if masked {
            for j in 0..mt as u64 {
                en.run2_t(
                    j as usize,
                    "k_mtp_in",
                    &[
                        (&hd.a, hd.emb_w),
                        (&hd.a, hd.emb_s),
                        (&hd.a, hd.emb_b),
                        (src.0, src.1 + 4 * j),
                        (a, self.ne),
                        (&s.h, 4 * h as u64 * j),
                        (a, self.nh),
                        (&self.en, 4 * d as u64 * j),
                        (&self.hs, 4 * h as u64 * j),
                    ],
                    2,
                    1,
                    1024,
                );
            }
        } else {
            en.run2(
                "k_mtp_in",
                &[
                    (&hd.a, hd.emb_w),
                    (&hd.a, hd.emb_s),
                    (&hd.a, hd.emb_b),
                    src,
                    (a, self.ne),
                    (&s.h, 0),
                    (a, self.nh),
                    (&self.en, 0),
                    (&self.hs, 0),
                ],
                2,
                mt,
                1024,
            );
        }
        if mt <= 2 && !masked {
            en.gemv(
                if mt == 1 { "k_fce" } else { "k_fce_m2" },
                a,
                &self.fce,
                &self.en,
                &self.pe,
            );
        } else {
            for j in 0..mt as u64 {
                en.run2_t(
                    j as usize,
                    "k_fce",
                    &[
                        (a, self.fce.q),
                        (a, self.fce.sb),
                        (&self.en, 4 * d as u64 * j),
                        (&self.pe, 4 * d as u64 * j),
                    ],
                    d_tgs,
                    1,
                    256,
                );
            }
        }
        // fc_hidden on the 4 x mt stream vectors, two per dispatch (M=2 body; the M=4 body was 8x slower)
        for j in 0..(4 * mt as u64) / 2 {
            en.run2_t(
                j as usize / 2,
                "k_fch",
                &[
                    (a, self.fch.q),
                    (a, self.fch.sb),
                    (&self.hs, 8 * d as u64 * j),
                    (&self.ph, 8 * d as u64 * j),
                ],
                d_tgs,
                1,
                256,
            );
        }
        if masked {
            for j in 0..mt as u64 {
                en.run2_t(
                    j as usize,
                    "k_mtp_fuse",
                    &[
                        (&self.pe, 4 * d as u64 * j),
                        (&self.ph, 4 * h as u64 * j),
                        (&s.h, 4 * h as u64 * j),
                    ],
                    h_tgs,
                    1,
                    256,
                );
            }
        } else {
            en.run2(
                "k_mtp_fuse",
                &[(&self.pe, 0), (&self.ph, 0), (&s.h, 0)],
                h_tgs,
                mt,
                256,
            );
        }
        en.step(s, &self.layer, st, pos);
    }
    /// PR-C batched `M <= 32` prefill for the MTP layer (populates MTP KV/QSA caches for `[pos .. pos + mc)`).
    pub fn encode_prefill(
        &self,
        en: &Enc,
        s: &Scr,
        hd: &eng::Head,
        src: (&BufferRef, u64),
        pos: usize,
        mc: usize,
    ) {
        let cfg = crate::model_cfg::global_cfg();
        let (d, h, d_tgs, h_tgs) = (cfg.d, cfg.h(), cfg.d_tgs32(), cfg.h_tgs256());
        let a: &BufferRef = &self.a;
        let ctl = (&*s.ctl, (4 * eng::CTLW * pos) as u64);
        en.run2(
            "k_mtp_in",
            &[
                (&hd.a, hd.emb_w),
                (&hd.a, hd.emb_s),
                (&hd.a, hd.emb_b),
                src,
                (a, self.ne),
                (&s.h, 0),
                (a, self.nh),
                (&self.en, 0),
                (&self.hs, 0),
            ],
            2,
            mc,
            1024,
        );
        let pf_a8 = eng::pf_dispatch_eligible(true, mc, crate::prefill::prefill_pf_on())
            && en.has_kernel("k_a8_mma_pf");
        // Keep `en.prefill_mode == false` across fallback calls so `fch`'s `4 * mc` expansion (e.g. mc=2 -> 8)
        // never bypasses the logical `mc > 6` gate inside `en.a8_g128`.
        let _no_pf = en.enter_prefill(false);
        if pf_a8 && !self.fce.fr && self.fce.bits == 8 && (self.fce.gs == 64 || self.fce.gs == 128)
        {
            en.a8_mma_pf(a, &self.fce, (&self.en, 0), d, (&self.pe, 0), d, 0, mc);
        } else if self.fce.gs == 128 {
            en.a8_g128(a, &self.fce, (&self.en, 0), d, (&self.pe, 0), d, 0, ctl, mc);
        } else {
            for j in 0..mc as u64 {
                en.run(
                    "k_fce",
                    &[
                        (a, self.fce.q),
                        (a, self.fce.sb),
                        (&self.en, 4 * d as u64 * j),
                        (&self.pe, 4 * d as u64 * j),
                    ],
                    d_tgs,
                    256,
                );
            }
        }
        if pf_a8 && !self.fch.fr && self.fch.bits == 8 && (self.fch.gs == 64 || self.fch.gs == 128)
        {
            en.a8_mma_pf(a, &self.fch, (&self.hs, 0), d, (&self.ph, 0), d, 0, 4 * mc);
        } else if self.fch.gs == 128 {
            en.a8_g128(
                a,
                &self.fch,
                (&self.hs, 0),
                d,
                (&self.ph, 0),
                d,
                0,
                ctl,
                4 * mc,
            );
        } else {
            for j in 0..(4 * mc as u64) / 2 {
                en.run(
                    "k_fch",
                    &[
                        (a, self.fch.q),
                        (a, self.fch.sb),
                        (&self.hs, 8 * d as u64 * j),
                        (&self.ph, 8 * d as u64 * j),
                    ],
                    d_tgs,
                    256,
                );
            }
        }
        drop(_no_pf);
        if self.layer.stq_attn.is_some()
            && self.layer.stq_pe.is_some()
            && self.layer.rtr.as_ref().is_some_and(|r| r.bits == 16)
        {
            en.run2(
                "k_mtp_fuse",
                &[(&self.pe, 0), (&self.ph, 0), (&s.h, 0)],
                h_tgs,
                mc,
                256,
            );
            en.prefill_layer(s, &self.layer, pos, mc, 1, 3);
        } else {
            // Affine MTP attention/o_proj (`stq_attn.is_none()`): populate MTP KV per-token via `M = 1` step on row 0.
            for j in 0..mc {
                en.run2(
                    "k_mtp_fuse",
                    &[
                        (&self.pe, (4 * d * j) as u64),
                        (&self.ph, (4 * h * j) as u64),
                        (&s.h, 0),
                    ],
                    h_tgs,
                    1,
                    256,
                );
                en.step(s, &self.layer, St { m: 1, c: pos + j }, pos + j);
            }
        }
    }
    /// MTP hyper_connection_mixer of the first `mt` rows of s.h -> s.mixed
    /// bmtp: the MTP layer for the B x M rows (request r: input tokens sp_r[0 .. M], hidden rows r M ..), per-request MTP KV
    pub fn encode_bm(
        &self,
        en: &Enc,
        s: &Scr,
        hd: &eng::Head,
        bm: &eng::BatM,
        c: usize,
        pos: usize,
    ) {
        let cfg = crate::model_cfg::global_cfg();
        let (d, h, d_tgs, h_tgs) = (cfg.d, cfg.h(), cfg.d_tgs32(), cfg.h_tgs256());
        let a: &BufferRef = &self.a;
        let n = bm.b * bm.m;
        for r in 0..bm.b {
            let o = (r * bm.m) as u64;
            en.run2(
                "k_mtp_in",
                &[
                    (&hd.a, hd.emb_w),
                    (&hd.a, hd.emb_s),
                    (&hd.a, hd.emb_b),
                    (&bm.sp, bm.sp_off(r)),
                    (a, self.ne),
                    (&s.h, 4 * h as u64 * o),
                    (a, self.nh),
                    (&self.en, 4 * d as u64 * o),
                    (&self.hs, 4 * h as u64 * o),
                ],
                2,
                bm.m,
                1024,
            );
        }
        for j in 0..n as u64 {
            en.run(
                "k_fce",
                &[
                    (a, self.fce.q),
                    (a, self.fce.sb),
                    (&self.en, 4 * d as u64 * j),
                    (&self.pe, 4 * d as u64 * j),
                ],
                d_tgs,
                256,
            );
        }
        for j in 0..(4 * n as u64) / 2 {
            en.run(
                "k_fch",
                &[
                    (a, self.fch.q),
                    (a, self.fch.sb),
                    (&self.hs, 8 * d as u64 * j),
                    (&self.ph, 8 * d as u64 * j),
                ],
                d_tgs,
                256,
            );
        }
        en.run2(
            "k_mtp_fuse",
            &[(&self.pe, 0), (&self.ph, 0), (&s.h, 0)],
            h_tgs,
            n,
            256,
        );
        en.step_m(s, &self.layer, bm, c, pos);
    }
    pub fn mixer(&self, en: &Enc, s: &Scr, mt: usize) {
        en.mixer_wm(s, &self.a, &self.mx, mt);
    }
}

/// Host-side token bounds check before feeding token buffers to MTP embedding/drafting.
pub fn validate_token_ids(toks: &[u32], ctx: &str) {
    crate::ple::validate_tokens(toks, crate::model_cfg::global_cfg().vocab, ctx)
        .unwrap_or_else(|e| panic!("{e}"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_msl_guards_oob_token_and_host_validator_rejects_u32_max() {
        let src = mtp_msl(1e-6);
        assert!(
            src.contains("if (t >= PV)"),
            "k_mtp_in missing vocab bounds guard"
        );
        validate_token_ids(&[0, 1, (crate::eng::V - 1) as u32], "mtp_test");
    }

    #[test]
    #[should_panic(expected = "invalid token id")]
    fn mtp_host_validator_panics_on_u32_max() {
        validate_token_ids(&[12, u32::MAX], "mtp_test");
    }

    #[test]
    fn mtp_msl_qwen4_35b_trap2_bounds_and_ni_h() {
        let src = mtp_msl(1e-6);
        assert!(
            src.contains("NI_D = (PD + 1023u) / 1024u"),
            "k_mtp_in missing parameterized NI_D"
        );
        assert!(
            src.contains("NI_H = (PNST * PD + 1023u) / 1024u"),
            "k_mtp_in missing parameterized NI_H"
        );
        assert!(
            src.contains("if (i < PNST * PD)"),
            "k_mtp_in missing PNST*PD OOB guard (Trap #2)"
        );
        assert!(
            !src.contains("float v[10]"),
            "k_mtp_in still hardcodes float v[10] (Trap #2)"
        );
        assert!(
            !src.contains("u < 10"),
            "k_mtp_in still hardcodes u < 10 (Trap #2)"
        );
    }

    #[test]
    fn mtp_prefill_logical_width_gate_blocks_4x_expansion_bypass() {
        // Logical mc in 1..=6 with gs=128 expands fch to 4*mc in 4..=24 rows;
        // both direct pf_a8 gate and fallback a8_g128 gate (under enter_prefill(false)) must stay off PF.
        for mc in 1..=6usize {
            assert!(
                !eng::pf_dispatch_eligible(true, mc, true),
                "logical mc={mc} must not select PF"
            );
            assert!(
                !eng::pf_dispatch_eligible(false, 4 * mc, true),
                "4*mc={} fallback must not bypass into PF",
                4 * mc
            );
        }
        assert!(
            eng::pf_dispatch_eligible(true, 7, true),
            "logical mc=7 must select PF"
        );
        assert!(
            !eng::pf_dispatch_eligible(true, 7, false),
            "logical mc=7 with Q38_PREFILL_PF=0"
        );
    }
}
