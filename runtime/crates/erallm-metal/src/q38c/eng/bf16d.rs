//! Raw BF16 dense projections (`CODEC_RAW` BF16 `{base}.weight` [N][K] row-major, no scales / trellis).
//!
//! `y[s][t][y_col_off + n] = sum_{k in split s} W[n][k] * x[t][k]` with FP32 accumulation of exact BF16 -> FP32 weights and
//! FP32 activations. Used for the Recipe B dense trunk (`StqM::is_raw()`) and the raw BF16 `rest_nonexp` matrices
//! (`M::is_bf16()`: hyper-connection `input_mix_weight_{down,up}`, `linear_attn.in_proj_{a,b}`, `ple.{key,value}_proj`).
//!
//! - `k_bf16_mv{1,2,4,8}` (M <= [`BF16_MV_MAX_M`]): one row per simdgroup, 8 rows per 256-thread TG, `MB` token accumulators per
//!   weight pass. Every token's arithmetic (lane partition, FMA order, `simd_sum`) is independent of `MB` and of the chunking, so
//!   decode (M = 1) and speculative verify (M = 2..16) are bit-identical per token.
//! - `k_bf16_mm` (M > [`BF16_MV_MAX_M`], prompt prefill): 32x32 output tile per 128-thread TG, FP32 `simdgroup_float8x8` MMA.
//!
//! Input `x` is either token-major (`x[t * x_stride + k]`) or the engine's K-sliced layout `[K / 1024][M][1024]`; `splits > 1`
//! writes per-K-split partials at `y + s * M * y_stride` (the `k_hcdown` / `k_out6` partial layouts consumed by `k_hc_mid` /
//! `k_sum_write`).
use metal::{BufferRef, ComputeCommandEncoderRef, ComputePipelineState, MTLSize};

/// Largest token count served by the GEMV path (two `k_bf16_mv8` passes); larger M uses `k_bf16_mm`.
pub const BF16_MV_MAX_M: usize = 16;
pub const K_BF16_MM: &str = "k_bf16_mm";
/// 8-shard split-plane `Q4PLES1\0` PLE decoder (used when `num_shards > 4`, e.g. 6-bit 96B = 5 shards).
pub const K_PLE_SPEC1_UNIF_8S: &str = "k_ple_spec1_unif_8s";
const MV_NAMES: [(usize, &str); 4] = [
    (1, "k_bf16_mv1"),
    (2, "k_bf16_mv2"),
    (4, "k_bf16_mv4"),
    (8, "k_bf16_mv8"),
];

pub fn bf16d_kernel_names() -> Vec<&'static str> {
    MV_NAMES
        .iter()
        .map(|(_, n)| *n)
        .chain([K_BF16_MM, K_PLE_SPEC1_UNIF_8S])
        .collect()
}

pub fn bf16d_msl() -> String {
    const RAW: &str = r#"#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
// K, N, M, XS (x token stride), XKS (1: x K-sliced [K/1024][XM][1024]), XM, YS (y token stride), YC (y col off),
// YSL (y split stride, floats), KS (K per split), pad
struct Bf16Cfg { uint K, N, M, XS, XKS, XM, YS, YC, YSL, KS, p0, p1; };
inline float bfd_lo(uint u) { return as_type<float>(u << 16); }
inline float bfd_hi(uint u) { return as_type<float>(u & 0xFFFF0000u); }
inline uint bfd_xi(constant Bf16Cfg& c, uint t, uint k) {
  return c.XKS != 0u ? ((k >> 10u) * c.XM * 1024u + t * 1024u + (k & 1023u)) : (t * c.XS + k);
}
// grid (ceil(N / 8), S, ceil(M / MB)) x 256 threads
template <uint MB>
kernel void k_bf16_mv(device const uint4* w [[buffer(0)]], device const float* x [[buffer(1)]], device float* y [[buffer(2)]],
    constant Bf16Cfg& c [[buffer(3)]], uint3 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  const uint n = tgp.x * 8u + uint(sg);
  if (n >= c.N) return;
  const uint s = tgp.y, k0 = s * c.KS, t0 = tgp.z * MB;
  if (t0 >= c.M) return;
  const uint ml = min(MB, c.M - t0);
  float acc[MB];
  for (uint j = 0u; j < MB; j++) acc[j] = 0.0f;
  device const uint4* wr = w + (ulong(n) * ulong(c.K) + ulong(k0)) / 8ul;
  for (uint kk = uint(lane) * 8u; kk < c.KS; kk += 256u) {
    const uint4 q = wr[kk >> 3u];
    const float w0 = bfd_lo(q.x), w1 = bfd_hi(q.x), w2 = bfd_lo(q.y), w3 = bfd_hi(q.y);
    const float w4 = bfd_lo(q.z), w5 = bfd_hi(q.z), w6 = bfd_lo(q.w), w7 = bfd_hi(q.w);
    for (uint j = 0u; j < MB; j++) {
      if (j < ml) {
        device const float* xp = x + bfd_xi(c, t0 + j, k0 + kk);
        float a = acc[j];
        a = fma(w0, xp[0], a); a = fma(w1, xp[1], a); a = fma(w2, xp[2], a); a = fma(w3, xp[3], a);
        a = fma(w4, xp[4], a); a = fma(w5, xp[5], a); a = fma(w6, xp[6], a); a = fma(w7, xp[7], a);
        acc[j] = a;
      }
    }
  }
  for (uint j = 0u; j < MB; j++) {
    const float v = simd_sum(acc[j]);
    if (lane == 0 && j < ml) y[ulong(s) * c.YSL + ulong(t0 + j) * c.YS + c.YC + n] = v;
  }
}
template [[host_name("k_bf16_mv1")]] kernel void k_bf16_mv<1>(device const uint4*, device const float*, device float*, constant Bf16Cfg&, uint3, ushort, ushort);
template [[host_name("k_bf16_mv2")]] kernel void k_bf16_mv<2>(device const uint4*, device const float*, device float*, constant Bf16Cfg&, uint3, ushort, ushort);
template [[host_name("k_bf16_mv4")]] kernel void k_bf16_mv<4>(device const uint4*, device const float*, device float*, constant Bf16Cfg&, uint3, ushort, ushort);
template [[host_name("k_bf16_mv8")]] kernel void k_bf16_mv<8>(device const uint4*, device const float*, device float*, constant Bf16Cfg&, uint3, ushort, ushort);
// grid (ceil(N / 32), ceil(M / 32), S) x 128 threads (4 simdgroups, 16x16 sub-tile each); requires KS % 32 == 0, N % 8 == 0
constant constexpr uint BFM_LD = 36u;
kernel void k_bf16_mm(device const uint4* w [[buffer(0)]], device const float* x [[buffer(1)]], device float* y [[buffer(2)]],
    constant Bf16Cfg& c [[buffer(3)]], uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float xs[32u * BFM_LD];
  threadgroup float ws[32u * BFM_LD];
  const uint n0 = tgp.x * 32u, m0 = tgp.y * 32u, s = tgp.z, k0 = s * c.KS;
  const uint lr = tid >> 2u, lc = (tid & 3u) * 8u;
  const uint sm = (uint(sg) >> 1u) * 16u, sn = (uint(sg) & 1u) * 16u;
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0u; i < 2u; i++) for (uint j = 0u; j < 2u; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const bool x_ok = (m0 + lr) < c.M, w_ok = (n0 + lr) < c.N;
  device const uint4* wr = w + (ulong(n0 + lr) * ulong(c.K) + ulong(k0)) / 8ul;
  for (uint kb = 0u; kb < c.KS; kb += 32u) {
    threadgroup float* xd = xs + lr * BFM_LD + lc;
    if (x_ok) {
      device const float* xp = x + bfd_xi(c, m0 + lr, k0 + kb + lc);
      for (uint u = 0u; u < 8u; u++) xd[u] = xp[u];
    } else {
      for (uint u = 0u; u < 8u; u++) xd[u] = 0.0f;
    }
    threadgroup float* wd = ws + lr * BFM_LD + lc;
    if (w_ok) {
      const uint4 q = wr[(kb + lc) >> 3u];
      wd[0] = bfd_lo(q.x); wd[1] = bfd_hi(q.x); wd[2] = bfd_lo(q.y); wd[3] = bfd_hi(q.y);
      wd[4] = bfd_lo(q.z); wd[5] = bfd_hi(q.z); wd[6] = bfd_lo(q.w); wd[7] = bfd_hi(q.w);
    } else {
      for (uint u = 0u; u < 8u; u++) wd[u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_float8x8 a[2], b[2];
      for (uint i = 0u; i < 2u; i++) simdgroup_load(a[i], xs + (sm + 8u * i) * BFM_LD + kk, BFM_LD);
      for (uint j = 0u; j < 2u; j++) simdgroup_load(b[j], ws + (sn + 8u * j) * BFM_LD + kk, BFM_LD, ulong2(0, 0), true);
      for (uint i = 0u; i < 2u; i++) for (uint j = 0u; j < 2u; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0u; i < 2u; i++) for (uint j = 0u; j < 2u; j++)
    simdgroup_store(acc[i][j], xs + (sm + 8u * i) * BFM_LD + sn + 8u * j, BFM_LD);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < 1024u; e += 128u) {
    const uint r = e >> 5u, cc = e & 31u, t = m0 + r, n = n0 + cc;
    if (t < c.M && n < c.N) y[ulong(s) * c.YSL + ulong(t) * c.YS + c.YC + n] = xs[r * BFM_LD + cc];
  }
}
__attribute__((always_inline)) static inline float bfd_fp8_e4m3fn_to_f32(uchar b) {
  const uint u = uint(b);
  const uint sgn = (u & 0x80u) << 24u;
  const uint exp = (u >> 3u) & 0xFu;
  const uint man = u & 7u;
  if (exp == 0u) {
    const float v = float(man) * (1.0f / 512.0f);
    return ((u & 0x80u) != 0u) ? -v : v;
  }
  if (exp == 15u && man == 7u) return 0.0f;
  return as_type<float>(sgn | ((exp + 120u) << 23u) | (man << 20u));
}
__attribute__((always_inline)) static inline float bfd_rbf(float f) {
  uint u = as_type<uint>(f);
  u = (u + 0x7FFFu + ((u >> 16u) & 1u)) & 0xFFFF0000u;
  return as_type<float>(u);
}
__attribute__((always_inline)) static inline float bfd_ple_spec1_elem(
    device const uchar* codes, uint code_bytes, uint code_bits, uint hdim, uint d, uint mult, uint mask) {
  const uint end_bit = ((d + 1u) * code_bits) / hdim;
  uint sbit = end_bit + code_bits - 15u;
  if (sbit >= code_bits) sbit -= code_bits;
  const uint bpos = sbit >> 3u;
  const uint sh = sbit & 7u;
  const uint bpos1 = (bpos + 1u < code_bytes) ? (bpos + 1u) : (bpos + 1u - code_bytes);
  const uint bpos2 = (bpos + 2u < code_bytes) ? (bpos + 2u) : (bpos + 2u - code_bytes);
  const uint w24 = (uint(codes[bpos]) << 16u) | (uint(codes[bpos1]) << 8u) | uint(codes[bpos2]);
  const uint cw = (w24 >> (9u - sh)) & 0x7FFFu;
  const uint p = (cw * mult) & mask;
  const half lo = as_type<half>(ushort(p & 0xFFFFu));
  const half hi = as_type<half>(ushort(p >> 16u));
  return float((lo + hi) * half(4096.0h));
}
// 8-shard Q4PLES1\0 SPEC1-w15 PLE decoder (cfg1.w = ple_head_dim, multiple of 32 in 32..=256).
kernel void k_ple_spec1_unif_8s(
    device const uchar* shard0 [[buffer(0)]],
    device const uchar* shard1 [[buffer(1)]],
    device const uchar* shard2 [[buffer(2)]],
    device const uchar* shard3 [[buffer(3)]],
    device const uchar* scales [[buffer(4)]],
    device const uint* row_ids [[buffer(5)]],
    device const uint2* mult_mask [[buffer(6)]],
    device const float2* scale_lo_step [[buffer(7)]],
    device const uchar* mu_fp8 [[buffer(8)]],
    device const float* mu_scale [[buffer(9)]],
    device float* emb [[buffer(10)]],
    device const uint* ctl [[buffer(11)]],
    constant uint4& cfg0 [[buffer(12)]],
    constant uint4& cfg1 [[buffer(13)]],
    device const uchar* shard4 [[buffer(14)]],
    device const uchar* shard5 [[buffer(15)]],
    device const uchar* shard6 [[buffer(16)]],
    device const uchar* shard7 [[buffer(17)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tgp.x, t = tgp.y;
  if (h >= 16u) return;
  const uint code_bytes = cfg0.x, shard_rows = cfg0.y, nslot = cfg0.z, scales_delta = cfg0.w;
  const uint flags = cfg1.x, total_rows = cfg1.y, hdim = cfg1.w;
  const float wscale = as_type<float>(cfg1.z);
  const uint epl = hdim >> 5u;
  if (code_bytes < 3u || shard_rows == 0u || nslot == 0u || total_rows == 0u || epl == 0u || epl > 8u || (hdim & 31u) != 0u) return;
  const uint slot_idx = (ctl[0] + t) % nslot;
  const uint row = min(row_ids[slot_idx * 16u + h], total_rows - 1u);
  const uint shard = min(row / shard_rows, 7u);
  const uint local = row - shard * shard_rows;
  const uint byte_off = local * code_bytes;
  device const uchar* base = (shard < 4u)
      ? ((shard == 0u) ? shard0 : ((shard == 1u) ? shard1 : ((shard == 2u) ? shard2 : shard3)))
      : ((shard == 4u) ? shard4 : ((shard == 5u) ? shard5 : ((shard == 6u) ? shard6 : shard7)));
  device const uchar* codes = base + byte_off;
  const uint q_scale = uint(scales[scales_delta + row]);
  const uint code_bits = code_bytes << 3u;
  const uint2 mm = mult_mask[h];
  const float2 ls = scale_lo_step[h];
  const bool use_mean = (flags & 1u) != 0u;
  const bool use_unit = (flags & 2u) != 0u;
  const float ms = use_mean ? mu_scale[h] : 0.0f;
  device const uchar* mh = mu_fp8 + h * hdim;
  float qv[8];
  float ss = 0.0f;
  for (uint u = 0u; u < epl; u++) {
    const float q = bfd_ple_spec1_elem(codes, code_bytes, code_bits, hdim, lane + u * 32u, mm.x, mm.y);
    qv[u] = q;
    ss += q * q;
  }
  const float norm2 = simd_sum(ss);
  const float inv_norm = use_unit ? (1.0f / sqrt(max(norm2, 1e-24f))) : 1.0f;
  const float alpha_q = exp(ls.x + ls.y * float(q_scale));
  device float* out_h = emb + t * (16u * hdim) + h * hdim;
  for (uint u = 0u; u < epl; u++) {
    const uint d = lane + u * 32u;
    const float mu = use_mean ? (bfd_fp8_e4m3fn_to_f32(mh[d]) * ms) : 0.0f;
    out_h[d] = bfd_rbf(mu + alpha_q * (qv[u] * inv_norm)) * wscale;
  }
}
"#;
    let width_guard = format!(
        "code_bytes < {}u || code_bytes > {}u ||",
        erallm_assets::ple::Q4PLES1_RUNTIME_MIN_CODE_BYTES,
        erallm_assets::ple::Q4PLES1_RUNTIME_MAX_CODE_BYTES,
    );
    debug_assert!(RAW.contains("code_bytes < 3u ||"));
    RAW.replacen("code_bytes < 3u ||", &width_guard, 1)
}

/// One raw BF16 projection dispatch (see the module docs for the layouts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16Mm {
    pub n: usize,
    pub k: usize,
    pub mt: usize,
    pub x_stride: usize,
    pub x_ksliced: bool,
    pub y_stride: usize,
    pub y_col_off: usize,
    /// K splits (1 = full sum; `k / 1024` = the `k_hcdown` / `k_out6` K-slice partials)
    pub splits: usize,
}

impl Bf16Mm {
    pub fn validate(&self) -> Result<(), String> {
        let bad = |why: &str| Err(format!("raw BF16 projection {self:?}: {why}"));
        if self.n == 0 || self.k == 0 || self.mt == 0 || self.splits == 0 {
            return bad("zero dimension");
        }
        if self.k % self.splits != 0 {
            return bad("K not divisible by splits");
        }
        let ks = self.k / self.splits;
        if ks % 32 != 0 {
            return bad("K per split must be a multiple of 32");
        }
        if self.x_ksliced && self.k % 1024 != 0 {
            return bad("K-sliced input requires K % 1024 == 0");
        }
        if !self.x_ksliced && self.x_stride < self.k {
            return bad("x_stride < K");
        }
        if self.y_col_off + self.n > self.y_stride {
            return bad("output columns exceed y_stride");
        }
        let lim = u32::MAX as usize;
        if self.splits * self.mt * self.y_stride > lim
            || self.mt * self.x_stride.max(self.k) > lim
            || self.n * self.k > lim * 4
        {
            return bad("index range exceeds u32");
        }
        Ok(())
    }
    /// Bytes each binding must hold past its offset: `(weight, x, y)` = `(N * K * 2, 4 * (last x index + 1),
    /// 4 * (last y index + 1))` (K-sliced x spans `K * M` floats; split s writes at `s * M * y_stride`).
    pub fn extents(&self) -> Result<(u64, u64, u64), String> {
        self.validate()?;
        let x_el = if self.x_ksliced {
            self.k * self.mt
        } else {
            (self.mt - 1) * self.x_stride + self.k
        };
        let y_el =
            ((self.splits - 1) * self.mt + (self.mt - 1)) * self.y_stride + self.y_col_off + self.n;
        Ok((
            (self.n * self.k * 2) as u64,
            (x_el * 4) as u64,
            (y_el * 4) as u64,
        ))
    }
    /// [`Self::extents`] against the bound buffers' `(length, offset)`: every byte the kernel touches is in bounds.
    pub fn check_bounds(&self, w: (u64, u64), x: (u64, u64), y: (u64, u64)) -> Result<(), String> {
        let (wb, xb, yb) = self.extents()?;
        for (what, (len, off), need) in [("weight", w, wb), ("x", x, xb), ("y", y, yb)] {
            if off.checked_add(need).is_none_or(|end| end > len) {
                return Err(format!(
                    "raw BF16 projection {self:?}: {what} needs {need} B at offset {off}, buffer holds {len} B"
                ));
            }
        }
        Ok(())
    }
    fn cfg(&self) -> [u32; 12] {
        [
            self.k as u32,
            self.n as u32,
            self.mt as u32,
            self.x_stride as u32,
            self.x_ksliced as u32,
            self.mt as u32,
            self.y_stride as u32,
            self.y_col_off as u32,
            (self.mt * self.y_stride) as u32,
            (self.k / self.splits) as u32,
            0,
            0,
        ]
    }
    /// Kernel name used for this shape (`k_bf16_mv{1,2,4,8}` or `k_bf16_mm`).
    pub fn kernel(&self) -> &'static str {
        if self.mt > BF16_MV_MAX_M {
            return K_BF16_MM;
        }
        MV_NAMES
            .iter()
            .find(|(mb, _)| *mb >= self.mt)
            .map_or(MV_NAMES[3].1, |(_, n)| *n)
    }
}

/// Encode one raw BF16 projection on `e` (`pso` resolves the kernel name to its pipeline).
pub fn encode_bf16_mm<'p>(
    e: &ComputeCommandEncoderRef,
    pso: impl Fn(&str) -> &'p ComputePipelineState,
    w: (&BufferRef, u64),
    x: (&BufferRef, u64),
    y: (&BufferRef, u64),
    p: &Bf16Mm,
) {
    p.check_bounds(
        (w.0.length(), w.1),
        (x.0.length(), x.1),
        (y.0.length(), y.1),
    )
    .unwrap_or_else(|err| panic!("{err}"));
    assert!(
        w.1 % 16 == 0,
        "raw BF16 weight offset {} not 16-byte aligned",
        w.1
    );
    let kn = p.kernel();
    e.set_compute_pipeline_state(pso(kn));
    e.set_buffer(0, Some(w.0), w.1);
    e.set_buffer(1, Some(x.0), x.1);
    e.set_buffer(2, Some(y.0), y.1);
    let cfg = p.cfg();
    e.set_bytes(3, 48, cfg.as_ptr() as *const _);
    if kn == K_BF16_MM {
        e.dispatch_thread_groups(
            MTLSize::new(
                p.n.div_ceil(32) as u64,
                p.mt.div_ceil(32) as u64,
                p.splits as u64,
            ),
            MTLSize::new(128, 1, 1),
        );
    } else {
        let mb = MV_NAMES.iter().find(|(_, n)| *n == kn).unwrap().0;
        e.dispatch_thread_groups(
            MTLSize::new(
                p.n.div_ceil(8) as u64,
                p.splits as u64,
                p.mt.div_ceil(mb) as u64,
            ),
            MTLSize::new(256, 1, 1),
        );
    }
}

impl<'a> super::Enc<'a> {
    /// Raw BF16 projection through the engine encoder (profiling tags / lazy encoders via `self.b`).
    pub(crate) fn bf16_mm(
        &self,
        a: &BufferRef,
        w_off: u64,
        x: (&BufferRef, u64),
        y: (&BufferRef, u64),
        p: &Bf16Mm,
    ) {
        let e = self.b(p.kernel());
        encode_bf16_mm(e, |n| &self.k.ps[n], (a, w_off), x, y, p);
    }
    /// Raw BF16 `M` (`bits == 16`) for the dense GEMV wrappers: `k` selects the activation / output layout
    /// (`k_hcdown` / `k_out6`: K-sliced input -> K-slice partials; `k_gin`: GDN `proj` stride; otherwise token-major).
    pub(crate) fn bf16_dense_m(
        &self,
        k: &str,
        mt: usize,
        a: &BufferRef,
        m: &super::M,
        x: (&BufferRef, u64),
        y: (&BufferRef, u64),
    ) {
        assert!(m.is_bf16(), "{k}: bf16_dense_m on a non-BF16 matrix");
        let ksl = k == "k_hcdown" || k == "k_out6";
        let y_stride = if k == "k_gin" {
            crate::model_cfg::global_cfg().gdn_proj()
        } else {
            m.n
        };
        let p = Bf16Mm {
            n: m.n,
            k: m.k,
            mt,
            x_stride: m.k,
            x_ksliced: ksl,
            y_stride,
            y_col_off: 0,
            splits: if ksl { m.k / 1024 } else { 1 },
        };
        self.bf16_mm(a, m.q, x, y, &p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal::{CompileOptions, Device, MTLResourceOptions};

    fn bf16(f: f32) -> u16 {
        let u = f.to_bits();
        ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
    }
    fn f(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    /// CPU FP64 reference of the module contract.
    fn reference(w: &[u16], x: &[f32], p: &Bf16Mm) -> Vec<f32> {
        let mut y = vec![f32::NAN; p.splits * p.mt * p.y_stride];
        let ks = p.k / p.splits;
        for s in 0..p.splits {
            for t in 0..p.mt {
                for n in 0..p.n {
                    let mut acc = 0f64;
                    for kk in s * ks..(s + 1) * ks {
                        let xi = if p.x_ksliced {
                            (kk / 1024) * p.mt * 1024 + t * 1024 + kk % 1024
                        } else {
                            t * p.x_stride + kk
                        };
                        acc += f(w[n * p.k + kk]) as f64 * x[xi] as f64;
                    }
                    y[s * p.mt * p.y_stride + t * p.y_stride + p.y_col_off + n] = acc as f32;
                }
            }
        }
        y
    }

    fn run_gpu(dev: &Device, w: &[u16], x: &[f32], p: &Bf16Mm) -> Vec<f32> {
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let lib = dev.new_library_with_source(&bf16d_msl(), &opts).unwrap();
        let ps: std::collections::HashMap<&str, ComputePipelineState> = bf16d_kernel_names()
            .into_iter()
            .map(|n| {
                let f = lib.get_function(n, None).unwrap();
                (n, dev.new_compute_pipeline_state_with_function(&f).unwrap())
            })
            .collect();
        let sh = MTLResourceOptions::StorageModeShared;
        let wb = dev.new_buffer_with_data(w.as_ptr() as *const _, (w.len() * 2) as u64, sh);
        let xb = dev.new_buffer_with_data(x.as_ptr() as *const _, (x.len() * 4) as u64, sh);
        let ylen = p.splits * p.mt * p.y_stride;
        let init = vec![f32::NAN; ylen];
        let yb = dev.new_buffer_with_data(init.as_ptr() as *const _, (ylen * 4) as u64, sh);
        let q = dev.new_command_queue();
        let cb = q.new_command_buffer();
        let e = cb.new_compute_command_encoder();
        encode_bf16_mm(e, |n| &ps[n], (&wb, 0), (&xb, 0), (&yb, 0), p);
        e.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        unsafe { std::slice::from_raw_parts(yb.contents() as *const f32, ylen).to_vec() }
    }

    fn case(p: Bf16Mm, seed: u64) -> (Vec<u16>, Vec<f32>) {
        let mut r = Lcg(seed);
        let w: Vec<u16> = (0..p.n * p.k).map(|_| bf16(r.next() * 0.05)).collect();
        let xlen = if p.x_ksliced {
            p.mt * p.k
        } else {
            p.mt * p.x_stride
        };
        let x: Vec<f32> = (0..xlen).map(|_| r.next()).collect();
        (w, x)
    }

    fn check(p: Bf16Mm, seed: u64) -> Vec<f32> {
        let Some(dev) = Device::system_default() else {
            eprintln!("no Metal device; skipping");
            return Vec::new();
        };
        let (w, x) = case(p, seed);
        let got = run_gpu(&dev, &w, &x, &p);
        let want = reference(&w, &x, &p);
        let ks = p.k / p.splits;
        for (i, (g, r)) in got.iter().zip(&want).enumerate() {
            if r.is_nan() {
                assert!(g.is_nan(), "{p:?}: wrote outside the output columns at {i}");
                continue;
            }
            // FP32 accumulation of `ks` terms of magnitude <= 0.05: tight absolute bound
            let tol = 1e-6 * ks as f32 + 1e-5 * r.abs();
            assert!(
                (g - r).abs() <= tol,
                "{p:?} [{i}]: gpu {g} vs fp64 ref {r} (tol {tol})"
            );
        }
        got
    }

    fn mm(n: usize, k: usize, mt: usize) -> Bf16Mm {
        Bf16Mm {
            n,
            k,
            mt,
            x_stride: k,
            x_ksliced: false,
            y_stride: n,
            y_col_off: 0,
            splits: 1,
        }
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal GPU"]
    fn bf16_dense_gemv_matches_fp64_reference_for_recipe_b_shapes() {
        // in_proj_{a,b} (2 x 32 rows) into the GDN proj row at a column offset, HC up (K = 256), PLE key|value
        let mut ab = mm(64, 2048, 1);
        ab.y_stride = 64 + 100;
        ab.y_col_off = 100;
        check(ab, 1);
        check(mm(8192, 256, 3), 2);
        check(mm(2048 + 512, 2048, 6), 3);
        check(mm(640, 2048, 16), 4);
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal GPU"]
    fn bf16_dense_hc_down_ksliced_partials_match_reference() {
        // hyper-connection down: K-sliced input [8][M][1024] -> 8 K-slice partials [8][M][256]
        for mt in [1usize, 2, 5] {
            check(
                Bf16Mm {
                    n: 256,
                    k: 8192,
                    mt,
                    x_stride: 8192,
                    x_ksliced: true,
                    y_stride: 256,
                    y_col_off: 0,
                    splits: 8,
                },
                10 + mt as u64,
            );
        }
        // attention o_proj with K-sliced input, full sum (StqM raw route)
        let mut o = mm(2048, 4096, 3);
        o.x_ksliced = true;
        check(o, 20);
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal GPU"]
    fn bf16_dense_gemm_prefill_matches_reference_with_ragged_m() {
        check(mm(512, 2048, 33), 30);
        let mut p = mm(96, 1024, 70);
        p.y_stride = 200;
        p.y_col_off = 64;
        check(p, 31);
        let mut ks = mm(256, 8192, 40);
        ks.x_ksliced = true;
        ks.splits = 8;
        check(ks, 32);
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal GPU"]
    fn bf16_dense_gemv_is_bit_identical_across_token_batching() {
        let Some(_) = Device::system_default() else {
            return;
        };
        let p6 = mm(1024, 2048, 6);
        let all = check(p6, 40);
        let (w, x) = case(p6, 40);
        let dev = Device::system_default().unwrap();
        for t in 0..6 {
            let one = run_gpu(&dev, &w, &x[t * 2048..(t + 1) * 2048], &mm(1024, 2048, 1));
            assert_eq!(
                one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                all[t * 1024..(t + 1) * 1024]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "token {t}: M = 1 vs M = 6 differ"
            );
        }
    }

    #[test]
    fn bf16_dense_rejects_bad_shapes() {
        assert!(mm(64, 100, 1).validate().is_err());
        let mut p = mm(64, 2048, 1);
        p.y_col_off = 1;
        assert!(p.validate().is_err());
        let mut p = mm(256, 2048, 1);
        p.x_ksliced = true;
        p.splits = 3;
        assert!(p.validate().is_err());
        assert_eq!(mm(8, 64, 1).kernel(), "k_bf16_mv1");
        assert_eq!(mm(8, 64, 3).kernel(), "k_bf16_mv4");
        assert_eq!(mm(8, 64, 16).kernel(), "k_bf16_mv8");
        assert_eq!(mm(8, 64, 17).kernel(), K_BF16_MM);
    }

    #[test]
    fn bf16_dense_checks_buffer_extents() {
        // [32, 2048] GEMV, M = 3, token-major: W 131072 B, x (2 * 2048 + 2048) * 4 B, y (2 * 32 + 32) * 4 B
        let p = mm(32, 2048, 3);
        assert_eq!(p.extents(), Ok((131_072, 24_576, 384)));
        assert!(p.check_bounds((131_072, 0), (24_576, 0), (384, 0)).is_ok());
        // one byte short on each binding, or an offset pushing the window past the end
        assert!(p.check_bounds((131_071, 0), (24_576, 0), (384, 0)).is_err());
        assert!(p.check_bounds((131_072, 0), (24_575, 0), (384, 0)).is_err());
        assert!(p.check_bounds((131_072, 0), (24_576, 0), (383, 0)).is_err());
        let e = p
            .check_bounds((131_072 + 256, 512), (24_576, 0), (384, 0))
            .unwrap_err();
        assert!(e.contains("weight needs 131072 B at offset 512"), "{e}");
        assert!(p
            .check_bounds((131_072, 0), (24_576, u64::MAX), (384, 0))
            .is_err());
        // K-sliced HC down partials: x spans K * M floats, y spans splits * M * y_stride floats
        let mut h = mm(256, 8192, 2);
        h.x_ksliced = true;
        h.splits = 8;
        assert_eq!(
            h.extents(),
            Ok((256 * 8192 * 2, 8192 * 2 * 4, 8 * 2 * 256 * 4))
        );
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal GPU"]
    fn bf16d_ple_8s_msl_enforces_shared_runtime_code_bytes_bounds() {
        let src = bf16d_msl();
        let expected = format!(
            "code_bytes < {}u || code_bytes > {}u ||",
            erallm_assets::ple::Q4PLES1_RUNTIME_MIN_CODE_BYTES,
            erallm_assets::ple::Q4PLES1_RUNTIME_MAX_CODE_BYTES,
        );
        assert!(src.contains(&expected), "missing guard `{expected}`");
        assert!(!src.contains("code_bytes < 3u || shard_rows"));

        let Some(dev) = Device::system_default() else {
            return;
        };
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        let lib = dev.new_library_with_source(&src, &opts).unwrap();
        let ple_8s_kernel = bf16d_kernel_names()
            .into_iter()
            .find(|n| n.ends_with("_unif_8s"))
            .expect("8-shard PLE kernel name");
        let ps = dev
            .new_compute_pipeline_state_with_function(
                &lib.get_function(ple_8s_kernel, None).unwrap(),
            )
            .unwrap();
        let sh = MTLResourceOptions::StorageModeShared;
        let mk = |n: usize| {
            let z = vec![0u8; n.max(16)];
            dev.new_buffer_with_data(z.as_ptr() as _, z.len() as u64, sh)
        };
        let (scales, rows, mm, ls, mu, musc, ctl) = (
            mk(16),
            mk(64),
            mk(128),
            mk(128),
            mk(16 * 128),
            mk(64),
            mk(16),
        );
        let q = dev.new_command_queue();
        for (cb, expect_written) in [(2u32, false), (3, true), (4096, true), (4097, false)] {
            let shard = mk(cb as usize);
            let init = vec![f32::NAN; 16 * 128];
            let emb = dev.new_buffer_with_data(init.as_ptr() as _, (init.len() * 4) as u64, sh);
            let cfg0 = [cb, 1u32, 1u32, 0u32];
            let cfg1 = [0u32, 1u32, 1.0f32.to_bits(), 128u32];
            let cbuf = q.new_command_buffer();
            let enc = cbuf.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&ps);
            for i in [0u64, 1, 2, 3, 14, 15, 16, 17] {
                enc.set_buffer(i, Some(&shard), 0);
            }
            for (i, b) in [
                (4u64, &scales),
                (5, &rows),
                (6, &mm),
                (7, &ls),
                (8, &mu),
                (9, &musc),
                (10, &emb),
                (11, &ctl),
            ] {
                enc.set_buffer(i, Some(b), 0);
            }
            enc.set_bytes(12, 16, cfg0.as_ptr() as _);
            enc.set_bytes(13, 16, cfg1.as_ptr() as _);
            enc.dispatch_thread_groups(MTLSize::new(16, 1, 1), MTLSize::new(32, 1, 1));
            enc.end_encoding();
            cbuf.commit();
            cbuf.wait_until_completed();
            let out = unsafe { std::slice::from_raw_parts(emb.contents() as *const f32, 16 * 128) };
            assert_eq!(
                out.iter().all(|v| v.is_finite()),
                expect_written,
                "{ple_8s_kernel} cb={cb}"
            );
            if !expect_written {
                assert!(
                    out.iter().all(|v| v.is_nan()),
                    "expected early return for cb={cb}"
                );
            }
        }
    }
}
