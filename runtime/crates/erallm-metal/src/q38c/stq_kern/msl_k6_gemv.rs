use super::*;

/// Production single-pass K6 GEMV configs `(m_cap, nsg, tps)` for `k_stq_k6_gemv_m{m_cap}` (S == 1, fused H128_pre):
/// `nsg` simdgroups per TG = `(8 / tps)` tile blocks x `nsg * tps / 8` K-splits, `tps` output tiles per SG step.
/// All three share ONE K-split (`nks = 4`) so every token's K chain and fixed-order reduction are identical at
/// M = 1, 2, 3 (bitwise MTP == plain exactness). `nsg = 16, tps = 2` (512 threads/TG, 2-6 KiB TG smem) allows 2 TGs/core
/// concurrent on M4 Max, cutting wave-tail loss on medium-N (`gdn.z` ntg=48: 32.2 us vs 39.5 us at 1024 threads/TG).
/// `tps = 8` is avoided: the AGX backend compiler segfaults under `MTL_SHADER_VALIDATION=1` (macOS 26.6.2).
pub const K6_GEMV_CFGS: [(usize, usize, usize); 3] = [(1, 16, 2), (2, 16, 2), (3, 16, 2)];

/// Production Multi-TG Split-K Stage-1 configs `(m_cap, nsg, tps)` for `k_stq_k6_sk_m{m_cap}` (S > 1, fused H128_pre):
/// `nsg = 8, tps = 2` (256 threads/TG, `nks_tg = 2`, 2-6 KiB TG smem). Empirically beats `s4_t2` on every small/medium-N
/// shape on both 125B (`sh.gate|up` 9.3 vs 11.7 us, `gdn.out` 29.2 vs 36.7 us = 404 GB/s, `gdn.z` 31.2 vs 55.0 us) and
/// 35B (`gdn.out` 19.3 vs 31.1 us, `sh.gate|up` 8.35 vs 11.1 us). All three share `nks_tg = 2` and identical `[b_start, b_end)`
/// block slices across M = 1..3 so Stage 2 (`k_stq_k6_red_h128`) sums `s = 0..S-1` in fixed order (bitwise MTP == plain).
pub const K6_SK_CFGS: [(usize, usize, usize); 3] = [(1, 8, 2), (2, 8, 2), (3, 8, 2)];

/// ADR-0003 Wave 4 (`ERALLM_METAL_K6_M6=1`) single-pass K6 GEMV configs for `M = 4..=6`, emitted only into the separate
/// `wave4_k6_m6.metal` library. Same `nsg = 16, tps = 2` (`nks = 4`) as `K6_GEMV_CFGS`, so every token's K chain and
/// fixed-order reduction equal the M = 1 kernel bit for bit. TG smem `m_cap * 2048` B (8 / 10 / 12 KiB <= 16 KiB).
pub const WAVE4_K6_GEMV_CFGS: [(usize, usize, usize); 3] = [(4, 16, 2), (5, 16, 2), (6, 16, 2)];

/// ADR-0003 Wave 4 Split-K Stage-1 configs for `M = 4..=6` (`nsg = 8, tps = 2`, `nks_tg = 2` as `K6_SK_CFGS`).
pub const WAVE4_K6_SK_CFGS: [(usize, usize, usize); 3] = [(4, 8, 2), (5, 8, 2), (6, 8, 2)];

fn k6_cfg(
    m_live: usize,
    base: &[(usize, usize, usize); 3],
    w4: &[(usize, usize, usize); 3],
) -> usize {
    let (_, nsg, _) = base
        .iter()
        .chain(w4)
        .copied()
        .find(|c| c.0 == m_live)
        .unwrap_or_else(|| panic!("k6 supports M = 1..6, got {m_live}"));
    nsg
}

/// Kernel name of the single-pass K6 GEMV for `m_live` tokens (`1..=3` baseline, `4..=6` Wave 4).
pub fn k6_gemv_name(m_live: usize) -> String {
    assert!(
        (1..=6).contains(&m_live),
        "k6 gemv supports M = 1..6, got {m_live}"
    );
    format!("k_stq_k6_gemv_m{m_live}")
}

/// Threads per TG of the single-pass K6 GEMV for `m_live` tokens.
pub fn k6_gemv_threads(m_live: usize) -> u64 {
    (k6_cfg(m_live, &K6_GEMV_CFGS, &WAVE4_K6_GEMV_CFGS) * 32) as u64
}

/// Kernel name of the Multi-TG Split-K Stage-1 kernel for `m_live` tokens (`1..=3` baseline, `4..=6` Wave 4).
pub fn k6_sk_name(m_live: usize) -> String {
    assert!(
        (1..=6).contains(&m_live),
        "k6 sk supports M = 1..6, got {m_live}"
    );
    format!("k_stq_k6_sk_m{m_live}")
}

/// Threads per TG of the Multi-TG Split-K Stage-1 kernel for `m_live` tokens.
pub fn k6_sk_threads(m_live: usize) -> u64 {
    (k6_cfg(m_live, &K6_SK_CFGS, &WAVE4_K6_SK_CFGS) * 32) as u64
}

/// Deterministic Multi-TG Split-K factor `S` for dense K6 shape `(K, N)` (`K % 128 == 0`, `N % 128 == 0`).
/// Independent of `M` so M = 1, 2, 3 always execute the exact same K-block partition and reduction order.
/// Returns `1` to use single-pass `k_stq_k6_gemv_m*`, or `S > 1` (`S <= K / 128`) for `k_stq_k6_sk_m*` + `k_stq_k6_red_h128`.
pub fn k6_split_k(k: usize, n: usize) -> usize {
    assert!(k % 128 == 0 && n % 128 == 0 && k > 0 && n > 0);
    let nb = k / 128;
    let ntg = n / 128;
    if ntg <= 8 && nb >= 8 {
        // Small-N (125B sh.gate|up/attn.k|v/attn.ix nb=20 -> S=10; 35B nb=16 -> S=16)
        if nb % 10 == 0 {
            10
        } else if nb % 16 == 0 {
            16
        } else if nb % 8 == 0 {
            8
        } else if nb % 4 == 0 {
            4
        } else {
            nb.min(8)
        }
    } else if ntg <= 24 && nb >= 16 {
        // Medium-N long-K (125B gdn.out/attn.o nb=48 -> S=6; 35B gdn.out/attn.o nb=32 -> S=8; 125B ple.v nb=20 -> S=5)
        if nb % 6 == 0 {
            6
        } else if nb % 8 == 0 {
            8
        } else if nb % 5 == 0 {
            5
        } else if nb % 4 == 0 {
            4
        } else {
            2
        }
    } else if ntg <= 48 && nb >= 16 {
        // Wave-tail N (125B gdn.z ntg=48, nb=20 -> S=5; 35B gdn.z ntg=32, nb=16 -> S=4)
        if nb % 5 == 0 {
            5
        } else if nb % 4 == 0 {
            4
        } else {
            2
        }
    } else {
        1
    }
}

/// Shared MSL snippet emitting the fused chunked `H128(x * suh)` build into `xp[t * 1024 + bi * 128 + ...]`
/// using the exact strided-32 lane butterfly (`lane + {0, 32, 64, 96}`) of `k_stq_h128_pre` (0-ULP match).
fn emit_k6_fused_xp_build(s: &mut String, m_cap: usize, nsg: usize) {
    writeln!(s, "    for (uint bi = sg; bi < bn; bi += {nsg}u) {{").unwrap();
    writeln!(s, "      const uint base = (b0 + bi) * 128u;").unwrap();
    writeln!(s, "      const float4 sv = float4(float(suh[base + lane]), float(suh[base + lane + 32u]), float(suh[base + lane + 64u]), float(suh[base + lane + 96u]));").unwrap();
    writeln!(s, "      const uint sl = base >> 10u, off = base & 1023u;").unwrap();
    if m_cap == 1 {
        writeln!(
            s,
            "      const uint xr = (x_ksliced == 0u) ? base : (sl * 1024u + off);"
        )
        .unwrap();
        writeln!(s, "      const float4 xv = float4(x[xr + lane], x[xr + lane + 32u], x[xr + lane + 64u], x[xr + lane + 96u]);").unwrap();
        writeln!(
            s,
            "      const float4 r = stq_h128_simd(xv * sv, ushort(lane));"
        )
        .unwrap();
        writeln!(s, "      const uint ob = bi * 128u;").unwrap();
        writeln!(
            s,
            "      xp[ob + lane] = half(r.x); xp[ob + lane + 32u] = half(r.y);"
        )
        .unwrap();
        writeln!(
            s,
            "      xp[ob + lane + 64u] = half(r.z); xp[ob + lane + 96u] = half(r.w);"
        )
        .unwrap();
    } else {
        writeln!(s, "      #pragma clang loop unroll(disable)").unwrap();
        writeln!(s, "      for (uint t = 0u; t < {m_cap}u; t++) {{").unwrap();
        writeln!(s, "        const uint tc = min(t, m_live - 1u);").unwrap();
        writeln!(s, "        const uint xr = (x_ksliced == 0u) ? (tc * x_stride + base) : ((sl * m_live + tc) * 1024u + off);").unwrap();
        writeln!(s, "        const float4 xv = float4(x[xr + lane], x[xr + lane + 32u], x[xr + lane + 64u], x[xr + lane + 96u]);").unwrap();
        writeln!(
            s,
            "        const float4 r = stq_h128_simd(xv * sv, ushort(lane));"
        )
        .unwrap();
        writeln!(s, "        const uint ob = t * 1024u + bi * 128u;").unwrap();
        writeln!(
            s,
            "        xp[ob + lane] = half(r.x); xp[ob + lane + 32u] = half(r.y);"
        )
        .unwrap();
        writeln!(
            s,
            "        xp[ob + lane + 64u] = half(r.z); xp[ob + lane + 96u] = half(r.w);"
        )
        .unwrap();
        writeln!(s, "      }}").unwrap();
    }
    writeln!(s, "    }}").unwrap();
}

/// Shared MSL snippet emitting the inner K-chunk trellis decode & FMA loop for `k6_gemv_msl` and `k6_sk_msl`.
/// Keeps window indices (`last/prev/wc/sa/sb`), pointer `wp`, and single decoded pair `p` strictly scoped to the
/// inner block so none of them stay live across `stq_h128_simd` (keeps `m3` well under `peak_live_all_32b <= 64`).
fn emit_k6_inner_tk_loop(s: &mut String, m_cap: usize, nks: usize, tps: usize, blk_expr: &str) {
    let tw = tps * 48;
    writeln!(s, "    {{").unwrap();
    writeln!(s, "      const uint last = (48u * (lane + 1u) - 1u) >> 5u;").unwrap();
    writeln!(
        s,
        "      const uint prev = (last == 0u) ? 47u : (last - 1u);"
    )
    .unwrap();
    writeln!(s, "      const bool odd = (lane & 1u) != 0u;").unwrap();
    writeln!(
        s,
        "      const uint wc = odd ? prev : ((prev == 0u) ? 47u : (prev - 1u));"
    )
    .unwrap();
    writeln!(s, "      const uint sa = odd ? 0u : 16u;").unwrap();
    writeln!(s, "      const uint sb = 16u - sa;").unwrap();
    writeln!(s, "      const uint fn = (lane & 3u) * 2u;").unwrap();
    writeln!(s, "      const uint tks = OT * 48u;").unwrap();
    writeln!(s, "      const uint tk_end = bn * 8u;").unwrap();
    writeln!(s, "      const device uint* wp = trellis + {blk_expr} * 384u + tb * {tw}u + (b0 * 8u + ks) * tks;").unwrap();
    writeln!(s, "      for (uint tk = ks; tk < tk_end; tk += {nks}u) {{").unwrap();
    writeln!(s, "        const uint kb = tk * 16u + fn;").unwrap();
    for j in 0..tps {
        writeln!(s, "        {{").unwrap();
        writeln!(s, "          const device uint* w = wp + {}u;", j * 48).unwrap();
        writeln!(
            s,
            "          const uint a = w[last], b = w[prev], c = w[wc];"
        )
        .unwrap();
        writeln!(s, "          const uint2 bits = uint2((a >> sa) | ((b << 16u) << sb), (b >> sa) | ((c << 16u) << sb));").unwrap();
        // Decode one half2 weight pair at a time to minimize live register footprint at M = 3.
        for (p, (is_hi, xoff)) in [
            (0usize, (false, 0u32)),
            (1, (false, 8)),
            (2, (true, 0)),
            (3, (true, 8)),
        ] {
            let acc = if is_hi { "hi" } else { "lo" };
            writeln!(
                s,
                "          {{ const half2 pv = stq_unscaled_n<96u>(uint2(stq_word_at<stq_lane_sh(96u, {}u)>(bits), stq_word_at<stq_lane_sh(96u, {}u)>(bits)));",
                2 * p,
                2 * p + 1
            )
            .unwrap();
            for t in 0..m_cap {
                writeln!(
                    s,
                    "            {{ const half2 xv = *(const threadgroup half2*)(xp + {}u + kb + {xoff}u); {acc}{t}_{j} = fma(float(pv.y), float(xv.y), fma(float(pv.x), float(xv.x), {acc}{t}_{j})); }}",
                    t * 1024
                )
                .unwrap();
            }
            writeln!(s, "          }}").unwrap();
        }
        writeln!(s, "        }}").unwrap();
    }
    writeln!(s, "        wp += {nks}u * tks;").unwrap();
    writeln!(s, "      }}").unwrap();
    writeln!(s, "    }}").unwrap();
}

/// K6 (N=96) M <= `m_cap` single-pass K-split GEMV with fused chunked `H128(x * suh)` input rotation (0-GPU codegen).
/// One TG owns 128 output columns (8 tiles, one H128 block); its `nsg` simdgroups are `8 / tps` tile blocks x `nks` K-splits.
/// Processes K in 1024-element chunks (8 H128 blocks = 64 K-tiles, aligned to both K-slice width 1024 and `nks`), computing
/// `x_prep` directly into aliased TG smem (`max(m_cap * 2048, nks * 512)` B -> 2-6 KiB) and eliminating `k_stq_h128_pre`.
pub fn k6_gemv_msl(name: &str, m_cap: usize, nsg: usize, tps: usize) -> String {
    assert!((1..=6).contains(&m_cap), "m_cap {m_cap}");
    assert!(tps == 2 || tps == 4 || tps == 8, "tps {tps}");
    let ntb = 8 / tps;
    assert!(
        nsg % ntb == 0 && nsg >= ntb && nsg * 32 <= 1024,
        "nsg {nsg} tps {tps}"
    );
    let nks = nsg / ntb;
    assert!(
        64 % nks == 0,
        "K-chunk (64 tiles) must be divisible by nks={nks}"
    );
    let smem_f32 = (m_cap * 512).max(nks * 128);
    let mut s = String::with_capacity(8 * 1024);
    writeln!(
        s,
        r#"// K6 (N=96) Fused-H128_pre K-split GEMV M_CAP={m_cap}: {nsg} SGs = {ntb} tile blocks x {nks} K-splits, {tps} tiles/SG.
// dims = (IT, OT, m_live, y_stride); opts = (y_col_off, flags: bit0 = fused H128+svh, x_stride, x_ksliced).
// Grid: (OT / 8, 1, 1) x {} threads. Threadgroup memory: {} B.
kernel void {name}(
    device const uint* trellis [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const half* suh [[buffer(2)]],
    device const half* svh [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    constant uint4& opts [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  const uint IT = dims.x, OT = dims.y;
  const uint m_live = min(dims.z, {m_cap}u);
  const uint y_stride = dims.w;
  const uint y_col_off = opts.x;
  const uint flags = opts.y;
  const uint x_ksliced = opts.w;
  const uint col0 = tg * 128u;
  // Threadgroup-uniform early return before any threadgroup_barrier.
  if (m_live == 0u || IT == 0u || col0 >= OT * 16u) return;
  const uint NB = IT >> 3u;
  const uint tb = sg % {ntb}u;
  const uint ks = sg / {ntb}u;
  // Aliased TG smem: xp[m_cap][1024] halves during K chunks, reused as red[nks][128] floats after K loop.
  threadgroup float smem[{smem_f32}];
  threadgroup half* xp = (threadgroup half*)smem;"#,
        nsg * 32,
        smem_f32 * 4,
    )
    .unwrap();
    if m_cap > 1 {
        writeln!(s, "  const uint x_stride = opts.z;").unwrap();
    }
    for t in 0..m_cap {
        for j in 0..tps {
            writeln!(s, "  float lo{t}_{j} = 0.0f, hi{t}_{j} = 0.0f;").unwrap();
        }
    }
    writeln!(s, "  for (uint b0 = 0u; b0 < NB; b0 += 8u) {{").unwrap();
    writeln!(s, "    const uint bn = min(8u, NB - b0);").unwrap();
    emit_k6_fused_xp_build(&mut s, m_cap, nsg);
    writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
    emit_k6_inner_tk_loop(&mut s, m_cap, nks, tps, "tg");
    writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
    writeln!(s, "  }}").unwrap();
    emit_k6_gemv_epilogue(&mut s, m_cap, nks, tps);
    s.push_str("}\n\n");
    s
}

/// K6 (N=96) M <= `m_cap` Multi-TG Split-K Stage-1 kernel with fused chunked `H128(x * suh)` (0-GPU codegen).
/// Grid: `(OT / 8, S, 1)` x `(nsg * 32)` threads. Each TG `(blk, s_id)` owns 128 output cols and H128 K-blocks
/// `[b_start, b_end) = [(NB * s_id) / S, (NB * (s_id + 1)) / S)`, writing unscaled partials to
/// `part[(s_id * m_live + t) * N + col]`. Followed by `k_stq_k6_red_h128` for deterministic fixed-order sum + H128 + svh.
pub fn k6_sk_msl(name: &str, m_cap: usize, nsg: usize, tps: usize) -> String {
    assert!((1..=6).contains(&m_cap), "m_cap {m_cap}");
    assert!(tps == 2 || tps == 4, "tps {tps}");
    let ntb = 8 / tps;
    assert!(
        nsg % ntb == 0 && nsg >= ntb && nsg * 32 <= 1024,
        "nsg {nsg} tps {tps}"
    );
    let nks = nsg / ntb;
    assert!(
        64 % nks == 0,
        "K-chunk (64 tiles) must be divisible by nks={nks}"
    );
    let smem_f32 = if nks == 1 {
        m_cap * 512
    } else {
        (m_cap * 512).max(nks * 128)
    };
    let mut s = String::with_capacity(6 * 1024);
    writeln!(
        s,
        r#"// K6 (N=96) Multi-TG Split-K Stage 1 M_CAP={m_cap}: {nsg} SGs = {ntb} tile blocks x {nks} K-splits, {tps} tiles/SG.
// dims = (IT, OT, m_live, S); opts = (0, 0, x_stride, x_ksliced).
// Grid: (OT / 8, S, 1) x {} threads. Threadgroup memory: {} B.
kernel void {name}(
    device const uint* trellis [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const half* suh [[buffer(2)]],
    device float* part [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    constant uint4& opts [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
  const uint IT = dims.x, OT = dims.y;
  const uint m_live = min(dims.z, {m_cap}u);
  const uint S = dims.w;
  const uint x_ksliced = opts.w;
  const uint blk = tgp.x, s_id = tgp.y;
  // Threadgroup-uniform early return before any threadgroup_barrier.
  if (m_live == 0u || IT == 0u || S == 0u || blk >= (OT >> 3u) || s_id >= S) return;
  const uint NB = IT >> 3u;
  const uint b_start = (NB * s_id) / S;
  const uint b_end = (NB * (s_id + 1u)) / S;
  const uint tb = sg % {ntb}u;
  const uint ks = sg / {ntb}u;
  threadgroup float smem[{smem_f32}];
  threadgroup half* xp = (threadgroup half*)smem;"#,
        nsg * 32,
        smem_f32 * 4,
    )
    .unwrap();
    if m_cap > 1 {
        writeln!(s, "  const uint x_stride = opts.z;").unwrap();
    }
    for t in 0..m_cap {
        for j in 0..tps {
            writeln!(s, "  float lo{t}_{j} = 0.0f, hi{t}_{j} = 0.0f;").unwrap();
        }
    }
    writeln!(s, "  for (uint b0 = b_start; b0 < b_end; b0 += 8u) {{").unwrap();
    writeln!(s, "    const uint bn = min(8u, b_end - b0);").unwrap();
    emit_k6_fused_xp_build(&mut s, m_cap, nsg);
    writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
    emit_k6_inner_tk_loop(&mut s, m_cap, nks, tps, "blk");
    if nks == 1 {
        writeln!(
            s,
            "    if (b0 + 8u < b_end) threadgroup_barrier(mem_flags::mem_threadgroup);"
        )
        .unwrap();
    } else {
        writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
    }
    writeln!(s, "  }}").unwrap();
    emit_k6_sk_epilogue(&mut s, m_cap, nks, tps);
    s.push_str("}\n\n");
    s
}

/// `k6_gemv_msl` epilogue: quad shuffle reduction, fixed-order `red[nks][128]` smem sum, `* 4096`, fused H128 + svh store.
fn emit_k6_gemv_epilogue(s: &mut String, m_cap: usize, nks: usize, tps: usize) {
    // Quad reduction: lanes 4q..4q+3 hold partials of the same 2 output columns (fm, fm + 8) of every tile.
    for t in 0..m_cap {
        for j in 0..tps {
            for v in ["lo", "hi"] {
                writeln!(s, "  {v}{t}_{j} += simd_shuffle_xor({v}{t}_{j}, 1u); {v}{t}_{j} += simd_shuffle_xor({v}{t}_{j}, 2u);").unwrap();
            }
        }
    }
    writeln!(s, "  threadgroup float* red = smem;").unwrap();
    writeln!(
        s,
        "  const uint rb = ks * 128u + tb * {}u + (lane >> 2u);",
        tps * 16
    )
    .unwrap();
    for t in 0..m_cap {
        writeln!(s, "  if ({t}u < m_live) {{").unwrap();
        for j in 0..tps {
            writeln!(
                s,
                "    if ((lane & 3u) == {}u) {{ red[rb + {}u] = lo{t}_{j}; red[rb + {}u] = hi{t}_{j}; }}",
                j & 3,
                j * 16,
                j * 16 + 8
            )
            .unwrap();
        }
        writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        writeln!(s, "    if (sg == 0u) {{").unwrap();
        writeln!(s, "      float4 v = float4(red[lane], red[lane + 32u], red[lane + 64u], red[lane + 96u]);").unwrap();
        if nks > 1 {
            writeln!(s, "      for (uint k = 1u; k < {nks}u; k++) {{").unwrap();
            writeln!(s, "        const uint r = k * 128u + lane;").unwrap();
            writeln!(
                s,
                "        v += float4(red[r], red[r + 32u], red[r + 64u], red[r + 96u]);"
            )
            .unwrap();
            writeln!(s, "      }}").unwrap();
        }
        writeln!(s, "      v *= 4096.0f;").unwrap();
        writeln!(
            s,
            "      const uint ob = {t}u * y_stride + y_col_off + col0 + lane;"
        )
        .unwrap();
        writeln!(s, "      if ((flags & 1u) != 0u) {{").unwrap();
        writeln!(
            s,
            "        const float4 h = stq_h128_simd(v, ushort(lane));"
        )
        .unwrap();
        writeln!(s, "        y[ob] = h.x * float(svh[col0 + lane]);").unwrap();
        writeln!(
            s,
            "        y[ob + 32u] = h.y * float(svh[col0 + lane + 32u]);"
        )
        .unwrap();
        writeln!(
            s,
            "        y[ob + 64u] = h.z * float(svh[col0 + lane + 64u]);"
        )
        .unwrap();
        writeln!(
            s,
            "        y[ob + 96u] = h.w * float(svh[col0 + lane + 96u]);"
        )
        .unwrap();
        writeln!(s, "      }} else {{").unwrap();
        writeln!(
            s,
            "        y[ob] = v.x; y[ob + 32u] = v.y; y[ob + 64u] = v.z; y[ob + 96u] = v.w;"
        )
        .unwrap();
        writeln!(s, "      }}").unwrap();
        writeln!(s, "    }}").unwrap();
        if t + 1 < m_cap {
            writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        }
        writeln!(s, "  }}").unwrap();
    }
}

/// `k6_sk_msl` epilogue: quad shuffle reduction, then unscaled partials `part[(s_id * m_live + t) * N + col]`
/// (direct for `nks == 1`, else after the fixed-order `red[nks][128]` smem sum).
fn emit_k6_sk_epilogue(s: &mut String, m_cap: usize, nks: usize, tps: usize) {
    for t in 0..m_cap {
        for j in 0..tps {
            for v in ["lo", "hi"] {
                writeln!(s, "  {v}{t}_{j} += simd_shuffle_xor({v}{t}_{j}, 1u); {v}{t}_{j} += simd_shuffle_xor({v}{t}_{j}, 2u);").unwrap();
            }
        }
    }
    writeln!(s, "  const uint N = OT * 16u;").unwrap();
    if nks == 1 {
        writeln!(s, "  if ((lane & 3u) == 0u) {{").unwrap();
        writeln!(
            s,
            "    const uint col_base = blk * 128u + tb * {}u + (lane >> 2u);",
            tps * 16
        )
        .unwrap();
        for t in 0..m_cap {
            writeln!(s, "    if ({t}u < m_live) {{").unwrap();
            writeln!(
                s,
                "      const uint pb = (s_id * m_live + {t}u) * N + col_base;"
            )
            .unwrap();
            for j in 0..tps {
                writeln!(
                    s,
                    "      part[pb + {}u] = lo{t}_{j}; part[pb + {}u] = hi{t}_{j};",
                    j * 16,
                    j * 16 + 8
                )
                .unwrap();
            }
            writeln!(s, "    }}").unwrap();
        }
        writeln!(s, "  }}").unwrap();
    } else {
        writeln!(s, "  threadgroup float* red = smem;").unwrap();
        writeln!(
            s,
            "  const uint rb = ks * 128u + tb * {}u + (lane >> 2u);",
            tps * 16
        )
        .unwrap();
        for t in 0..m_cap {
            writeln!(s, "  if ({t}u < m_live) {{").unwrap();
            for j in 0..tps {
                writeln!(
                    s,
                    "    if ((lane & 3u) == {}u) {{ red[rb + {}u] = lo{t}_{j}; red[rb + {}u] = hi{t}_{j}; }}",
                    j & 3,
                    j * 16,
                    j * 16 + 8
                )
                .unwrap();
            }
            writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
            writeln!(s, "    if (sg == 0u) {{").unwrap();
            writeln!(s, "      float4 v = float4(red[lane], red[lane + 32u], red[lane + 64u], red[lane + 96u]);").unwrap();
            writeln!(s, "      for (uint k = 1u; k < {nks}u; k++) {{").unwrap();
            writeln!(s, "        const uint r = k * 128u + lane;").unwrap();
            writeln!(
                s,
                "        v += float4(red[r], red[r + 32u], red[r + 64u], red[r + 96u]);"
            )
            .unwrap();
            writeln!(s, "      }}").unwrap();
            writeln!(
                s,
                "      const uint pb = (s_id * m_live + {t}u) * N + blk * 128u + lane;"
            )
            .unwrap();
            writeln!(s, "      part[pb] = v.x; part[pb + 32u] = v.y; part[pb + 64u] = v.z; part[pb + 96u] = v.w;").unwrap();
            writeln!(s, "    }}").unwrap();
            if t + 1 < m_cap {
                writeln!(s, "    threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
            }
            writeln!(s, "  }}").unwrap();
        }
    }
}

/// Repack K6 trellis words from the on-disk `[IT, OT, 48]` layout to TG-major `[OT / 8, IT, 8, 48]`.
/// Retained for offline verification (empirical M4 Max k6bench showed 0 ms gain over on-disk `[IT, OT, 48]`).
pub fn k6_repack_tg_major(words: &[u32], it: usize, ot: usize) -> Vec<u32> {
    assert_eq!(words.len(), it * ot * 48);
    assert_eq!(ot % 8, 0);
    let mut out = vec![0u32; words.len()];
    for ob in 0..ot / 8 {
        for tk in 0..it {
            let src = (tk * ot + ob * 8) * 48;
            let dst = (ob * it + tk) * 384;
            out[dst..dst + 384].copy_from_slice(&words[src..src + 384]);
        }
    }
    out
}

pub(super) fn emit_k6_gemv_kernels(s: &mut String) {
    for &(m, nsg, tps) in &K6_GEMV_CFGS {
        s.push_str(&k6_gemv_msl(&k6_gemv_name(m), m, nsg, tps));
    }
    for &(m, nsg, tps) in &K6_SK_CFGS {
        s.push_str(&k6_sk_msl(&k6_sk_name(m), m, nsg, tps));
    }
    // Stage 2 deterministic Split-K reduction + fused output H128 + svh epilogue.
    // dims = (N, m_live, S, y_stride); opts = (y_col_off, flags: bit0 = fused H128+svh, 0, 0).
    // Grid: (N / 128, m_live, 1) x 32 threads. Zero TG memory, zero barriers.
    s.push_str(
        r#"kernel void k_stq_k6_red_h128(
    device const float* part [[buffer(0)]],
    device const half* svh [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    constant uint4& opts [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint N = dims.x, m_live = dims.y, S = dims.z, y_stride = dims.w;
  const uint y_col_off = opts.x, flags = opts.y;
  const uint blk = tgp.x, t = tgp.y;
  const uint col0 = blk * 128u;
  if (t >= m_live || col0 >= N || S == 0u) return;
  float4 v = float4(0.0f);
  for (uint s = 0u; s < S; s++) {
    const uint pb = (s * m_live + t) * N + col0 + uint(lane);
    v += float4(part[pb], part[pb + 32u], part[pb + 64u], part[pb + 96u]);
  }
  v *= 4096.0f;
  const uint ob = t * y_stride + y_col_off + col0 + uint(lane);
  if ((flags & 1u) != 0u) {
    const float4 h = stq_h128_simd(v, lane);
    y[ob] = h.x * float(svh[col0 + uint(lane)]);
    y[ob + 32u] = h.y * float(svh[col0 + uint(lane) + 32u]);
    y[ob + 64u] = h.z * float(svh[col0 + uint(lane) + 64u]);
    y[ob + 96u] = h.w * float(svh[col0 + uint(lane) + 96u]);
  } else {
    y[ob] = v.x; y[ob + 32u] = v.y; y[ob + 64u] = v.z; y[ob + 96u] = v.w;
  }
}

"#,
    );
}

/// Kernel names of the ADR-0003 Wave 4 `wave4_k6_m6.metal` library.
pub fn wave4_k6_kernel_names() -> Vec<String> {
    let gemv = WAVE4_K6_GEMV_CFGS.iter().map(|&(m, _, _)| k6_gemv_name(m));
    gemv.chain(WAVE4_K6_SK_CFGS.iter().map(|&(m, _, _)| k6_sk_name(m)))
        .collect()
}

/// Standalone ADR-0003 Wave 4 library (`ERALLM_METAL_K6_M6=1`): the complete baseline `stq_msl_for(cfg)` source (so every
/// shared header helper stays referenced and `-Wall -Wextra -Werror` clean) followed by `k_stq_k6_gemv_m{4,5,6}` and
/// `k_stq_k6_sk_m{4,5,6}`; only those six entry points are bound. Stage 2 reuses the baseline `k_stq_k6_red_h128`
/// (grid `(N / 128, m_live)`, any `m_live`). The baseline `stq.metal` text is untouched.
pub fn wave4_k6_library_src(cfg: &ModelCfg) -> String {
    let mut s = stq_msl_for(cfg);
    s.push_str("// ADR-0003 Metal Wave 4: K6 fused-H128 GEMV / Split-K for M = 4..6 (EVORUN_METAL_K6_M6=1).\n");
    for &(m, nsg, tps) in &WAVE4_K6_GEMV_CFGS {
        s.push_str(&k6_gemv_msl(&k6_gemv_name(m), m, nsg, tps));
    }
    for &(m, nsg, tps) in &WAVE4_K6_SK_CFGS {
        s.push_str(&k6_sk_msl(&k6_sk_name(m), m, nsg, tps));
    }
    s
}
