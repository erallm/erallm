//! R73-1 `q38c itans`: Metal retest of #169 with the 32-lane coalesced x 8-state interleaved L = 512 tANS layout
//! (runs/p2_wave12/ec_e8p5_interleaved8_testvec.npz via runs/20261129_r73_tans_qsa_ste/mk_itans.py; `Q38_ITANS_TV=<dir>`).
//! Contract (p2_task12b encode_32lane_8state_coalesced_u32): a tile = 16384 row-major codes viewed [64 step][32 lane][8 state];
//! lane state s starts at slot ini[tile][lane][s]; per step, for s = 0..7: e = lut[slot], u = e >> 24, nb = (e >> 16) & 255,
//! bits = next nb bits of the lane's LSB-first u32 stream (all 8 states share one reservoir), slot = (e & 0xFFFF) + bits;
//! the lane's words are column `lane` of the [rows][32] u32 SoA starting at row tro[tile] (one 128 B line per SIMD load).
//! The 8 codes of a lane-step are one E8 block: q = u + (sum odd ? -15.25 : -15.75), w' = sc[k / 128][r] q, y = W' x',
//! x' = H128 blocks of (x * signs) (Sylvester / sqrt(128), rotated in threadgroup memory as the production egu / edn do).
//! Decoder: 64-bit window (lo, hi) + bit position bp < 32 (a conditional word shift before every state; max nbits 9 <= 32),
//! v = (lo >> bp) | (hi << (31 - bp) << 1). The next word is prefetched one shift ahead.
//! Kernels k_it_{mode}{K}_s{S}t{T}: S simdgroups per TG, T tiles per simdgroup (x rotation amortized over S T tiles).
//!   dec: codes out (bit-exact check); sum: decode only + terminal-slot check (decode ceiling); rd: stream + init words read
//!   only (memory ceiling of the layout); gemv: rotation + decode + dequant + GEMV, row partials simd_sum + float atomics.
//! Bench (Q38_ITANS_BENCH=N dispatches, default 200): egu = gate + up of 10 experts (20 expert-projections, shared x),
//! edn = down of 10 experts (per-slot x), and single-expert variants (2 / 1); replicas rotate over Q38_ITANS_COPIES (256).
use metal::*;
use std::fmt::Write;

const TW: usize = 16384;
const NT: usize = 100;
const NSTEP: usize = 64;

fn cfgs() -> Vec<(usize, usize)> {
    std::env::var("Q38_ITANS_CFG")
        .unwrap_or("4x1,4x5,5x4,10x1,10x2,20x1,2x10,1x20".into())
        .split(',')
        .map(|c| {
            let (a, b) = c.split_once('x').unwrap();
            (a.parse().unwrap(), b.parse().unwrap())
        })
        .inspect(|&(s, t): &(usize, usize)| {
            assert!(NT % (s * t) == 0 && s * 32 <= 1024, "bad itans cfg {s}x{t}")
        })
        .collect()
}

/// Q38_ITANS_DV: decoder variant a (default) | b | c | d (see the codegen)
fn dvar() -> String {
    std::env::var("Q38_ITANS_DV").unwrap_or("a".into())
}

fn msl(k: usize, r: usize, mode: &str, s: usize, t: usize) -> String {
    let nth = s * 32;
    let tgp = NT / (s * t);
    let gemv = mode == "gemv";
    let straddle = !(k % 256 == 0 && (TW % k) % 256 == 0); // a 256-code step can span two rows (down: K = 640)
    let out = match mode {
        "dec" => "device uchar* uo",
        "gemv" => "device atomic_float* y",
        _ => "device uint* cs",
    };
    let mut o = String::new();
    writeln!(o, "kernel void k_it_{mode}{k}_s{s}t{t}(device const uint* bs [[buffer(0)]], device const uint* tro [[buffer(1)]], device const ushort* ini [[buffer(2)]],
  device const uint* lutg [[buffer(3)]], device const half* scg [[buffer(4)]], device const float* xg [[buffer(5)]], device const float* sg [[buffer(6)]],
  {out} [[buffer(7)]], constant uint4& prm [[buffer(8)]], constant uint4& str [[buffer(9)]],
  uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
  const uint e = tg / {tgp}u, tq = tg - e * {tgp}u, c = (prm.x + e) % prm.y;
  device const uint* wb = bs + c * str.x; device const uint* tr = tro + c * str.y; device const ushort* ib = ini + c * str.z;").unwrap();
    if mode != "rd" && mode != "alu" {
        writeln!(o, "  threadgroup uint lut[512];\n  for (uint i = tid; i < 512u; i += {nth}u) lut[i] = lutg[i];").unwrap();
    }
    if gemv {
        writeln!(o, "  threadgroup float4 xs4[{}]; threadgroup float xs8[{}]; threadgroup float* xs = (threadgroup float*)xs4;
  device const half* sc = scg + c * str.w; device const float* xe = xg + (e % prm.z) * {k}u;
  for (uint i = tid; i < {k}u; i += {nth}u) xs[i] = xe[i] * sg[i] * 0.08838834764831845f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint h = 1u; h < 128u; h <<= 1u) {{
    for (uint b = tid; b < {}u; b += {nth}u) {{ const uint j = b & 63u, i = (b >> 6u) * 128u + ((j & ~(h - 1u)) << 1u) + (j & (h - 1u));
      const float a0 = xs[i], a1 = xs[i + h]; xs[i] = a0 + a1; xs[i + h] = a0 - a1; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}
  for (uint i = tid; i < {}u; i += {nth}u) {{ const float4 p = xs4[2u * i], q = xs4[2u * i + 1u]; xs8[i] = (p.x + p.y) + (p.z + p.w) + ((q.x + q.y) + (q.z + q.w)); }}",
            k / 4, k / 8, k / 2, k / 8).unwrap();
    }
    if mode != "rd" {
        o.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    }
    if mode != "dec" && mode != "gemv" {
        o.push_str("  uint ck = 0u, bad = 0u;\n");
    }
    writeln!(
        o,
        "  for (uint t = 0u; t < {t}u; t++) {{
    const uint ti = (tq * {s}u + sgi) * {t}u + t;
    device const uint* w = wb + tr[ti] * 32u + lane;
    const uint4 iv = *(device const uint4*)(ib + (ti * 32u + lane) * 8u);"
    )
    .unwrap();
    if mode == "rd" {
        o.push_str("    ck ^= iv.x ^ iv.y ^ iv.z ^ iv.w; const uint nw = tr[ti + 1u] - tr[ti];\n    for (uint j = 0u; j < nw; j++) ck += w[j * 32u];\n  }\n");
        writeln!(o, "  cs[tg * {nth}u + tid] = ck;\n}}").unwrap();
        return o;
    }
    o.push_str("    uint s0 = iv.x & 0xFFFFu, s1 = iv.x >> 16u, s2 = iv.y & 0xFFFFu, s3 = iv.y >> 16u, s4 = iv.z & 0xFFFFu, s5 = iv.z >> 16u, s6 = iv.w & 0xFFFFu, s7 = iv.w >> 16u;\n");
    let dv = dvar();
    if dv == "c" {
        o.push_str("    ulong acc = ulong(w[0]) | (ulong(w[32]) << 32u); uint ab = 64u, nx = w[64]; w += 96;\n");
    } else {
        o.push_str("    uint lo = w[0], hi = w[32], nx = w[64], bp = 0u; w += 96;\n");
    }
    writeln!(o, "    const uint P0 = ti * {TW}u;").unwrap();
    if gemv {
        writeln!(
            o,
            "    uint Rc = P0 / {k}u; float a = 0.0f;{}",
            if straddle { " float b2 = 0.0f;" } else { "" }
        )
        .unwrap();
    }
    writeln!(o, "    for (uint r = 0u; r < {NSTEP}u; r++) {{").unwrap();
    if mode == "alu" {
        // decode-chain cost without the LUT: e = (sym, nb = 3, base = 37 s & 0x1F8) from the slot (same ops after the load)
        for i in 0..8 {
            writeln!(o, "      const uint e{i} = ((s{i} & 31u) << 24u) | (3u << 16u) | ((s{i} * 37u) & 0x1F8u);").unwrap();
        }
    } else {
        o.push_str("      const uint e0 = lut[s0], e1 = lut[s1], e2 = lut[s2], e3 = lut[s3], e4 = lut[s4], e5 = lut[s5], e6 = lut[s6], e7 = lut[s7];\n");
    }
    for i in 0..8 {
        match dv.as_str() {
            // a: conditional word shift before every state, bp < 32
            "a" => writeln!(o, "      if (bp >= 32u) {{ lo = hi; hi = nx; nx = *w; w += 32; bp -= 32u; }}\n      {{ const uint nb = extract_bits(e{i}, 16u, 4u); const uint v = (lo >> bp) | ((hi << (31u - bp)) << 1u); s{i} = (e{i} & 0xFFFFu) + extract_bits(v, 0u, nb); bp += nb; }}").unwrap(),
            // b: shift only before states 0 / 3 / 6 (3 x 9 bits < 33), bp up to 49: select the window half
            "b" | "d" => {
                if i % 3 == 0 {
                    if dv == "b" { o.push_str("      if (bp >= 32u) { lo = hi; hi = nx; nx = *w; w += 32; bp -= 32u; }\n"); }
                    else { o.push_str("      { const bool m = bp >= 32u; lo = m ? hi : lo; hi = m ? nx : hi; w += m ? 32 : 0; bp -= m ? 32u : 0u; nx = *(w - 32); }\n"); }
                }
                writeln!(o, "      {{ const uint nb = extract_bits(e{i}, 16u, 4u); const uint v = bp < 32u ? ((lo >> bp) | ((hi << (31u - bp)) << 1u)) : (hi >> (bp - 32u)); s{i} = (e{i} & 0xFFFFu) + extract_bits(v, 0u, nb); bp += nb; }}").unwrap()
            }
            // c: 64-bit reservoir consumed by shifting, refill before states 0 / 3 / 6 when < 32 bits are left
            _ => {
                if i % 3 == 0 { o.push_str("      if (ab < 32u) { acc |= ulong(nx) << ab; ab += 32u; nx = *w; w += 32; }\n"); }
                writeln!(o, "      {{ const uint nb = extract_bits(e{i}, 16u, 4u); s{i} = (e{i} & 0xFFFFu) + extract_bits(uint(acc), 0u, nb); acc >>= nb; ab -= nb; }}").unwrap()
            }
        }
    }
    o.push_str("      const uint u0 = e0 >> 24u, u1 = e1 >> 24u, u2 = e2 >> 24u, u3 = e3 >> 24u, u4 = e4 >> 24u, u5 = e5 >> 24u, u6 = e6 >> 24u, u7 = e7 >> 24u;\n");
    match mode {
        "dec" => writeln!(o, "      *(device uint2*)(uo + e * {}u + P0 + r * 256u + lane * 8u) = uint2(u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u), u4 | (u5 << 8u) | (u6 << 16u) | (u7 << 24u));", NT * TW).unwrap(),
        "sum" | "alu" => o.push_str("      ck += ((u0 + u1) + (u2 + u3)) + ((u4 + u5) + (u6 + u7));\n"),
        _ => {
            writeln!(o, "      const uint Ps = P0 + r * 256u, P = Ps + lane * 8u, rr = P / {k}u, col = P - rr * {k}u;
      const float off = (((u0 ^ u1) ^ (u2 ^ u3) ^ (u4 ^ u5) ^ (u6 ^ u7)) & 1u) != 0u ? -15.25f : -15.75f;
      const float4 x0 = xs4[col >> 2u], x1 = xs4[(col >> 2u) + 1u];
      const float d = fma(off, xs8[col >> 3u], dot(float4(float(u0), float(u1), float(u2), float(u3)), x0) + dot(float4(float(u4), float(u5), float(u6), float(u7)), x1));
      const float v = float(sc[(col >> 7u) * {r}u + rr]) * d;
      const uint rf = Ps / {k}u;
      if (rf != Rc) {{ const float tsum = simd_sum(a); if (lane == 0u) atomic_fetch_add_explicit(&y[e * {r}u + Rc], tsum, memory_order_relaxed); a = 0.0f; Rc = rf; }}").unwrap();
            if straddle {
                writeln!(o, "      if (rr == Rc) a += v; else b2 += v;
      const uint rl = (Ps + 255u) / {k}u;
      if (rl != Rc) {{ const float tsum = simd_sum(a); if (lane == 0u) atomic_fetch_add_explicit(&y[e * {r}u + Rc], tsum, memory_order_relaxed); a = b2; b2 = 0.0f; Rc = rl; }}").unwrap();
            } else {
                o.push_str("      a += v;\n");
            }
        }
    }
    o.push_str("    }\n");
    match mode {
        "gemv" => writeln!(o, "    {{ const float tsum = simd_sum(a); if (lane == 0u) atomic_fetch_add_explicit(&y[e * {r}u + Rc], tsum, memory_order_relaxed); }}\n  }}\n}}").unwrap(),
        "sum" | "alu" => writeln!(o, "    bad |= (s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7);\n  }}\n  cs[tg * {nth}u + tid] = ck + (bad == 0u ? 0u : 0x80000000u);\n}}").unwrap(),
        _ => o.push_str("  }\n}\n"),
    }
    o
}

struct Shape {
    nm: &'static str,
    k: usize,
    r: usize,
    parts: Vec<&'static str>,
    nd: usize,
    nd1: usize,
    xm: usize,
}

pub fn bench() {
    let dir = std::env::var("Q38_ITANS_TV").expect("Q38_ITANS_TV=<dir with itans_tv.safetensors>");
    let st = crate::st::Store::open(std::path::Path::new(&dir));
    let ncp: usize = std::env::var("Q38_ITANS_COPIES")
        .map(|v| v.parse().unwrap())
        .unwrap_or(256);
    let nb: usize = std::env::var("Q38_ITANS_BENCH")
        .map(|v| v.parse().unwrap())
        .unwrap_or(200);
    let modes: Vec<String> = std::env::var("Q38_ITANS_MODES")
        .unwrap_or("rd,sum,gemv".into())
        .split(',')
        .map(String::from)
        .collect();
    let cf = cfgs();
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let mut src = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    for (k, r) in [(2560usize, 640usize), (640, 2560)] {
        for &(s, t) in &cf {
            for m in ["dec", "sum", "rd", "gemv", "alu"] {
                src.push_str(&msl(k, r, m, s, t));
            }
        }
    }
    if let Ok(p) = std::env::var("Q38_ITANS_MSL") {
        std::fs::write(p, &src).unwrap();
    }
    let lib = dev
        .new_library_with_source(&src, &opts)
        .unwrap_or_else(|e| panic!("itans MSL: {e}"));
    let pso = |n: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap())
            .unwrap()
    };
    let sh = MTLResourceOptions::StorageModeShared;
    let bb = |b: &[u8]| dev.new_buffer_with_data(b.as_ptr() as *const _, b.len() as u64, sh);
    let lut = bb(st.bytes("lut"));
    let f16v = |b: u16| -> f64 {
        let (e, m) = ((b >> 10) & 31, b & 1023);
        let v = if e == 0 {
            2f64.powi(-14) * (m as f64 / 1024.0)
        } else {
            2f64.powi(e as i32 - 15) * (1.0 + m as f64 / 1024.0)
        };
        if b >> 15 == 1 {
            -v
        } else {
            v
        }
    };
    let f32s = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let f64s = |b: &[u8]| -> Vec<f64> {
        b.chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let mut ok = true;
    let shapes = [
        Shape {
            nm: "egu",
            k: 2560,
            r: 640,
            parts: vec!["gate", "up"],
            nd: 20,
            nd1: 2,
            xm: 1,
        },
        Shape {
            nm: "edn",
            k: 640,
            r: 2560,
            parts: vec!["down"],
            nd: 10,
            nd1: 1,
            xm: 10,
        },
    ];
    let mut summary: Vec<String> = vec![];
    for sp in &shapes {
        let (k, r) = (sp.k, sp.r);
        // replica stride: max rows of the parts + 3 rows (the decoder prefetches up to 3 rows past a lane's last word)
        let rows: Vec<usize> = sp
            .parts
            .iter()
            .map(|p| st.bytes(&format!("{p}.bs")).len() / 128)
            .collect();
        let sx = (rows.iter().max().unwrap() + 3) * 32;
        let (sy, sz, sw) = (104usize, NT * 256, (k / 128) * r);
        let (mut bsr, mut trr, mut inr, mut scr) = (
            vec![0u32; ncp * sx],
            vec![0u32; ncp * sy],
            vec![0u16; ncp * sz],
            vec![0u16; ncp * sw],
        );
        for c in 0..ncp {
            let p = sp.parts[c % sp.parts.len()];
            let cast32 = |b: &[u8]| -> Vec<u32> {
                b.chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            };
            let cast16 = |b: &[u8]| -> Vec<u16> {
                b.chunks_exact(2)
                    .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            };
            let (b, t, i, s) = (
                cast32(st.bytes(&format!("{p}.bs"))),
                cast32(st.bytes(&format!("{p}.tro"))),
                cast16(st.bytes(&format!("{p}.ini"))),
                cast16(st.bytes(&format!("{p}.sc"))),
            );
            assert!(t.len() == NT + 1 && i.len() == sz && s.len() == sw);
            bsr[c * sx..c * sx + b.len()].copy_from_slice(&b);
            trr[c * sy..c * sy + NT + 1].copy_from_slice(&t);
            inr[c * sz..(c + 1) * sz].copy_from_slice(&i);
            scr[c * sw..(c + 1) * sw].copy_from_slice(&s);
        }
        let u8b = |v: &[u32]| {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, 4 * v.len()) }.to_vec()
        };
        let u16b = |v: &[u16]| {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, 2 * v.len()) }.to_vec()
        };
        let (bsb, trb, inb, scb) = (
            bb(&u8b(&bsr)),
            bb(&u8b(&trr)),
            bb(&u16b(&inr)),
            bb(&u16b(&scr)),
        );
        let sgb = bb(st.bytes(&format!("sign{k}")));
        let str_ = [sx as u32, sy as u32, sz as u32, sw as u32];
        // bytes one expert-projection actually reads: its stream rows + init slots + tile offsets + scales (average over parts)
        let bytes_ep = rows
            .iter()
            .map(|&n| (n * 128 + sz * 2 + (NT + 1) * 4 + sw * 2) as f64)
            .sum::<f64>()
            / rows.len() as f64;
        let e8p5_ep = (r * k * 5 / 8 + sw * 2) as f64; // E8P5 5-plane layout + f16 scales (moe3bench egu: 20.99 MB / 10 experts)
        let e8p3_ep = (r * k * 3 / 8 + sw * 2) as f64; // v3 E8P 3-plane (12.80 MB)
        let go = |name: &str,
                  out: &Buffer,
                  xb: &Buffer,
                  xm: usize,
                  ne: usize,
                  base: usize,
                  tgp: usize,
                  nth: usize| {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&pso(name));
            for (i, b) in [&bsb, &trb, &inb, &lut, &scb, xb, &sgb, out]
                .iter()
                .enumerate()
            {
                e.set_buffer(i as u64, Some(b), 0);
            }
            let prm = [base as u32, ncp as u32, xm as u32, 0u32];
            e.set_bytes(8, 16, prm.as_ptr() as *const _);
            e.set_bytes(9, 16, str_.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((ne * tgp) as u64, 1, 1),
                MTLSize::new(nth as u64, 1, 1),
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        // ---- Gate-0 per part: bit-exact decode, terminal slots, fused GEMV vs the exporter's f64 y_ref and the f64 contract
        for (pi, p) in sp.parts.iter().enumerate() {
            let u = st.bytes(&format!("{p}.u"));
            let x = f32s(st.bytes(&format!("{p}.x")));
            let yref = f64s(st.bytes(&format!("{p}.y")));
            let xb = bb(st.bytes(&format!("{p}.x")));
            let sg = f32s(st.bytes(&format!("sign{k}")));
            let sc16: Vec<u16> = st
                .bytes(&format!("{p}.sc"))
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            // f64 contract from the reference codes
            let mut xr: Vec<f64> = (0..k)
                .map(|i| x[i] as f64 * sg[i] as f64 / 128f64.sqrt())
                .collect();
            for blk in xr.chunks_mut(128) {
                let mut h = 1;
                while h < 128 {
                    for i in 0..128 {
                        if i & h == 0 {
                            let (a, b) = (blk[i], blk[i + h]);
                            blk[i] = a + b;
                            blk[i + h] = a - b;
                        }
                    }
                    h <<= 1;
                }
            }
            let yc: Vec<f64> = (0..r)
                .map(|row| {
                    (0..k / 8)
                        .map(|b8| {
                            let blk = &u[row * k + 8 * b8..][..8];
                            let off = if blk.iter().map(|&v| v as u32).sum::<u32>() & 1 == 1 {
                                -15.25
                            } else {
                                -15.75
                            };
                            f16v(sc16[(8 * b8 / 128) * r + row])
                                * blk
                                    .iter()
                                    .enumerate()
                                    .map(|(i, &c)| (c as f64 + off) * xr[8 * b8 + i])
                                    .sum::<f64>()
                        })
                        .sum()
                })
                .collect();
            let e_c_ref = yc
                .iter()
                .zip(&yref)
                .map(|(a, b)| (a - b).abs())
                .fold(0f64, f64::max);
            for &(s, t) in &cf {
                let (tgp, nth) = (NT / (s * t), s * 32);
                let uo = dev.new_buffer((NT * TW) as u64, sh);
                go(
                    &format!("k_it_dec{k}_s{s}t{t}"),
                    &uo,
                    &xb,
                    1,
                    1,
                    pi,
                    tgp,
                    nth,
                );
                let got =
                    unsafe { std::slice::from_raw_parts(uo.contents() as *const u8, NT * TW) };
                let bad = got.iter().zip(u).filter(|(a, b)| a != b).count();
                let cs = dev.new_buffer((4 * tgp * nth) as u64, sh);
                go(
                    &format!("k_it_sum{k}_s{s}t{t}"),
                    &cs,
                    &xb,
                    1,
                    1,
                    pi,
                    tgp,
                    nth,
                );
                let csv =
                    unsafe { std::slice::from_raw_parts(cs.contents() as *const u32, tgp * nth) };
                let unterm = csv.iter().filter(|&&v| v & 0x80000000 != 0).count();
                let ck: u64 = csv.iter().map(|&v| (v & 0x7FFFFFFF) as u64).sum();
                let ck_ref: u64 = u.iter().map(|&v| v as u64).sum();
                let yb = dev.new_buffer((4 * r) as u64, sh);
                unsafe {
                    std::ptr::write_bytes(yb.contents() as *mut u8, 0, 4 * r);
                }
                go(
                    &format!("k_it_gemv{k}_s{s}t{t}"),
                    &yb,
                    &xb,
                    1,
                    1,
                    pi,
                    tgp,
                    nth,
                );
                let y = unsafe { std::slice::from_raw_parts(yb.contents() as *const f32, r) };
                let e_ref = y
                    .iter()
                    .zip(&yref)
                    .map(|(a, b)| (*a as f64 - b).abs())
                    .fold(0f64, f64::max);
                let e_con = y
                    .iter()
                    .zip(&yc)
                    .map(|(a, b)| (*a as f64 - b).abs())
                    .fold(0f64, f64::max);
                let ymax = yref.iter().fold(0f64, |m, v| m.max(v.abs()));
                let pass = bad == 0
                    && unterm == 0
                    && ck == ck_ref
                    && e_ref <= 1e-3
                    && y.iter().all(|v| v.is_finite());
                ok &= pass;
                println!("itans g0 {p} [{r} x {k}] cfg {s}x{t}: decode mismatches {bad}/{}, unterminated lanes {unterm}, checksum {}, GEMV max|y_ref| {ymax:.4e} max|y - y_ref_f64| {e_ref:.3e} max|y - f64 contract| {e_con:.3e} (contract vs y_ref {e_c_ref:.3e}) {}",
                    NT * TW, if ck == ck_ref { "ok" } else { "BAD" }, if pass { "PASS" } else { "FAIL" });
            }
        }
        // ---- Gate-1 bench
        let xall: Vec<u8> = (0..sp.xm)
            .flat_map(|_| st.bytes(&format!("{}.x", sp.parts[0])).to_vec())
            .collect();
        let xb = bb(&xall);
        let ysb = dev.new_buffer((4 * sp.nd * r) as u64, sh);
        for &(s, t) in &cf {
            let (tgp, nth) = (NT / (s * t), s * 32);
            let csb = dev.new_buffer((4 * sp.nd * tgp * nth) as u64, sh);
            for m in &modes {
                let name = format!("k_it_{m}{k}_s{s}t{t}");
                let ps = pso(&name);
                for (nd, lab) in [(sp.nd, "10e"), (sp.nd1, "1e")] {
                    for (pass, rot) in [("cold", true), ("warm", false), ("cold", true)] {
                        let out = if m == "gemv" { &ysb } else { &csb };
                        let cb = q.new_command_buffer();
                        let e = cb.new_compute_command_encoder();
                        e.set_compute_pipeline_state(&ps);
                        for (i, b) in [&bsb, &trb, &inb, &lut, &scb, &xb, &sgb, out]
                            .iter()
                            .enumerate()
                        {
                            e.set_buffer(i as u64, Some(b), 0);
                        }
                        e.set_bytes(9, 16, str_.as_ptr() as *const _);
                        for i in 0..nb {
                            let base = if rot { (i * nd) % ncp } else { 0 };
                            let prm = [base as u32, ncp as u32, sp.xm.min(nd) as u32, 0u32];
                            e.set_bytes(8, 16, prm.as_ptr() as *const _);
                            e.dispatch_thread_groups(
                                MTLSize::new((nd * tgp) as u64, 1, 1),
                                MTLSize::new(nth as u64, 1, 1),
                            );
                        }
                        e.end_encoding();
                        let t0 = std::time::Instant::now();
                        cb.commit();
                        cb.wait_until_completed();
                        let us = t0.elapsed().as_secs_f64() * 1e6 / nb as f64;
                        let (mb, gb, g5, g3) = (
                            nd as f64 * bytes_ep / 1e6,
                            nd as f64 * bytes_ep / us / 1e3,
                            nd as f64 * e8p5_ep / us / 1e3,
                            nd as f64 * e8p3_ep / us / 1e3,
                        );
                        let line = format!("itansbench {} {m} cfg {s}x{t} {lab} {pass}: {nd} ep/dispatch, {us:.2} us, {mb:.2} MB compressed -> {gb:.0} GB/s; E8P5-equiv {g5:.0} GB/s, E8P3-equiv {g3:.0} GB/s, {:.1} Gsym/s, TG mem {} B",
                            sp.nm, (nd * NT * TW) as f64 / us / 1e3, ps.static_threadgroup_memory_length());
                        println!("{line}");
                        summary.push(line);
                    }
                }
            }
        }
    }
    if let Ok(p) = std::env::var("Q38_ITANS_SUMMARY") {
        std::fs::write(p, summary.join("\n") + "\n").unwrap();
    }
    assert!(ok, "itans FAIL");
    println!("itans ALL PASS");
}
