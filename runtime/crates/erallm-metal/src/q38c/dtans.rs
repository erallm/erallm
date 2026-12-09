//! R71-3 `q38c dtans`: Metal micro-benchmark of the EC-E8P3 16-way L = 512 tANS expert stream (runs/r70_wave1
//! ec_e8p3_dtans_testvec.npz via mk_dtans.py; `Q38_DTANS_TV=<dir>`). Contract (r70_task1a encode_16way_tans_tile):
//! a tile = 16384 consecutive row-major codes; lane j (0..15) holds tile positions 16 r + j, r = 0..1023, decoded in
//! order: e = lut[slot], u = e >> 24, nb = (e >> 16) & 255, bits = next nb stream bits (LSB-first from the lane's byte
//! offset), slot = (e & 0xFFFF) + bits; the last step lands on slot 0. Weights (rotated space, as E8P5 with 3 bits):
//! w' = sc[row][col / 128] (u - 3.5 + δ), δ = +1/4 when the 8-block's code sum is odd (8 adjacent lanes, same r).
//! One thread per (tile, lane); the LUT (2 KB) and x' (K floats) in threadgroup memory.
//! Kernels: k_dtans_dec{K} (codes out, bit-exact check), k_dtans_sum{K} (decode only, checksum: the decode ceiling),
//! k_dtans_gemv{K} (decode + dequant + y = W' x', per-lane row partials flushed with float atomics).
//! Bench (Q38_DTANS_BENCH=N dispatches, default 200): each dispatch = NCOPY_D experts of one projection shape
//! (gate|up: 20 = 10 experts x 2, down: 10), experts rotating over Q38_DTANS_COPIES (default 256) replicas (DRAM, not SLC).
use metal::*;
use std::fmt::Write;

const TW: usize = 16384;
const NT: usize = 100;
/// threadgroup size: 320 = 10 simdgroups (NT * 16 = 1600 lanes per expert-projection = 5 TGs; 256 does not divide 2 x 1600)
const TGS: usize = 320;

fn msl(k: usize) -> String {
    let rows = NT * TW / k;
    let mut s = String::new();
    for mode in ["dec", "sum", "gemv"] {
        let out = match mode {
            "dec" => "device uchar* uo [[buffer(6)]]",
            "sum" => "device uint* cs [[buffer(6)]]",
            _ => "device atomic_float* y [[buffer(6)]]",
        };
        writeln!(s, "kernel void k_dtans_{mode}{k}(device const uint* bs [[buffer(0)]], device const uint* lo [[buffer(1)]], device const uint* ini [[buffer(2)]], device const uint* lutg [[buffer(3)]],
  device const half* scg [[buffer(4)]], device const float* xg [[buffer(5)]], {out}, constant uint4& prm [[buffer(7)]],
  uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {{
  threadgroup uint lut[512]; threadgroup float xs[{k}];
  for (uint i = tid; i < 512u; i += 320u) lut[i] = lutg[i];
  for (uint i = tid; i < {k}u; i += 320u) xs[i] = xg[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint e = gid / {lanes}u, q = gid - e * {lanes}u, ti = q >> 4, lane = q & 15u;
  const uint c = (prm.x + e) % prm.y;   // replica
  device const uint* w = bs + c * prm.z; device const half* sc = scg + c * prm.w;
  const uint p = lo[q] * 8u; uint wi = p >> 5u; const uint sh = p & 31u;
  ulong acc = (ulong(w[wi]) | (ulong(w[wi + 1u]) << 32u)) >> sh; uint accb = 64u - sh; wi += 2u;
  uint slot = ini[q];
  const uint pos0 = ti * {TW}u; uint row = pos0 / {k}u, col = pos0 - row * {k}u;
  float a = 0.0f; uint ck = 0u;", lanes = NT * 16).unwrap();
        // 128 chunks of 8 steps: one scale group per chunk (cols 16 r + lane advance by 128 per chunk; tile starts are 128-aligned)
        s.push_str("  for (uint ch = 0u; ch < 128u; ch++) {\n    float d = 0.0f;\n");
        s.push_str("    for (uint j = 0u; j < 8u; j++) {\n");
        s.push_str(
            "      const uint en = lut[slot]; const uint u = en >> 24u, nb = (en >> 16u) & 255u;\n",
        );
        s.push_str(
            "      const uint bits = uint(acc) & ((1u << nb) - 1u); acc >>= nb; accb -= nb;\n",
        );
        s.push_str("      if (accb < 32u) { acc |= ulong(w[wi]) << accb; accb += 32u; wi++; }\n");
        s.push_str("      slot = (en & 0xFFFFu) + bits;\n");
        match mode {
            "dec" => s.push_str(&format!(
                "      uo[e * {}u + pos0 + (ch * 8u + j) * 16u + lane] = uchar(u);\n",
                NT * TW
            )),
            "sum" => s.push_str("      ck += u;\n"),
            _ => {
                s.push_str("      uint pr = u & 1u; pr ^= simd_shuffle_xor(pr, ushort(1)); pr ^= simd_shuffle_xor(pr, ushort(2)); pr ^= simd_shuffle_xor(pr, ushort(4));\n");
                s.push_str("      d = fma(float(u) + (pr != 0u ? -3.25f : -3.75f), xs[col + j * 16u + lane], d);\n");
            }
        }
        s.push_str("    }\n");
        if mode == "gemv" {
            writeln!(
                s,
                "    a = fma(float(sc[row * {}u + (col >> 7u)]), d, a); col += 128u;",
                k / 128
            )
            .unwrap();
            writeln!(s, "    if (col == {k}u) {{ atomic_fetch_add_explicit(&y[e * {rows}u + row], a, memory_order_relaxed); a = 0.0f; col = 0u; row++; }}").unwrap();
        } else {
            writeln!(
                s,
                "    col += 128u; if (col == {k}u) {{ col = 0u; row++; }}"
            )
            .unwrap();
        }
        s.push_str("  }\n");
        match mode {
            "gemv" => writeln!(s, "  if (col != 0u) atomic_fetch_add_explicit(&y[e * {rows}u + row], a, memory_order_relaxed);").unwrap(),
            "sum" => s.push_str("  cs[gid] = ck + (slot == 0u ? 0u : 0x80000000u);\n"),
            _ => {}
        }
        s.push_str("}\n");
    }
    s
}

pub fn bench() {
    let dir = std::env::var("Q38_DTANS_TV").expect("Q38_DTANS_TV=<dir with dtans_tv.safetensors>");
    let st = crate::st::Store::open(std::path::Path::new(&dir));
    let ncp: usize = std::env::var("Q38_DTANS_COPIES")
        .map(|v| v.parse().unwrap())
        .unwrap_or(256);
    let nb: usize = std::env::var("Q38_DTANS_BENCH")
        .map(|v| v.parse().unwrap())
        .unwrap_or(200);
    let dev = Device::system_default().unwrap();
    let q = dev.new_command_queue();
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(false);
    let src = format!(
        "#include <metal_stdlib>\nusing namespace metal;\n{}{}",
        msl(2560),
        msl(640)
    );
    let lib = dev
        .new_library_with_source(&src, &opts)
        .unwrap_or_else(|e| panic!("dtans MSL: {e}"));
    let pso = |n: &str| {
        dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap())
            .unwrap()
    };
    let sh = MTLResourceOptions::StorageModeShared;
    let bb = |b: &[u8]| dev.new_buffer_with_data(b.as_ptr() as *const _, b.len() as u64, sh);
    let lut = bb(st.bytes("lut"));
    let mut z = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        z
    };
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
    let mut ok = true;
    for (p, k, nd) in [
        ("gate", 2560usize, 20usize),
        ("up", 2560, 20),
        ("down", 640, 10),
    ] {
        let rows = NT * TW / k;
        let bs = st.bytes(&format!("{p}.bs"));
        let scb = st.bytes(&format!("{p}.sc"));
        let u = st.bytes(&format!("{p}.u"));
        assert!(bs.len() % 4 == 0 && scb.len() == rows * (k / 128) * 2 && u.len() == NT * TW);
        // ncp replicas of the stream and the scales
        let (mut bsr, mut scr) = (
            Vec::with_capacity(ncp * bs.len()),
            Vec::with_capacity(ncp * scb.len()),
        );
        for _ in 0..ncp {
            bsr.extend_from_slice(bs);
            scr.extend_from_slice(scb);
        }
        let (bsb, scbb, lob, inb) = (
            bb(&bsr),
            bb(&scr),
            bb(st.bytes(&format!("{p}.lo"))),
            bb(st.bytes(&format!("{p}.init"))),
        );
        let x: Vec<f32> = (0..k)
            .map(|_| ((rnd() % 20001) as f32 / 10000.0 - 1.0) * 2.0)
            .collect();
        let xb = bb(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, 4 * k) });
        let lanes = NT * 16;
        let go = |name: &str, out: &Buffer, ne: usize, base: u32| {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&pso(name));
            for (i, b) in [&bsb, &lob, &inb, &lut, &scbb, &xb, out].iter().enumerate() {
                e.set_buffer(i as u64, Some(b), 0);
            }
            let prm = [
                base,
                ncp as u32,
                (bs.len() / 4) as u32,
                (scb.len() / 2) as u32,
            ];
            e.set_bytes(7, 16, prm.as_ptr() as *const _);
            e.dispatch_thread_groups(
                MTLSize::new((ne * lanes / TGS) as u64, 1, 1),
                MTLSize::new(TGS as u64, 1, 1),
            );
            e.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        assert!(lanes * nd % TGS == 0 && lanes * 2 % TGS == 0);
        // 1. bit-exact decode (2 replicas)
        let uo = dev.new_buffer((2 * NT * TW) as u64, sh);
        go(&format!("k_dtans_dec{k}"), &uo, 2, 0);
        let got = unsafe { std::slice::from_raw_parts(uo.contents() as *const u8, 2 * NT * TW) };
        let bad = (0..2)
            .map(|r| {
                got[r * NT * TW..(r + 1) * NT * TW]
                    .iter()
                    .zip(u)
                    .filter(|(a, b)| a != b)
                    .count()
            })
            .sum::<usize>();
        let cs = dev.new_buffer((4 * 2 * lanes) as u64, sh);
        go(&format!("k_dtans_sum{k}"), &cs, 2, 0);
        let csv = unsafe { std::slice::from_raw_parts(cs.contents() as *const u32, 2 * lanes) };
        let unterminated = csv.iter().filter(|&&v| v & 0x80000000 != 0).count();
        // 2. GEMV vs f64 host (W' x' with the E8 coset rule)
        let yb = dev.new_buffer((4 * 2 * rows) as u64, sh);
        unsafe {
            std::ptr::write_bytes(yb.contents() as *mut u8, 0, 8 * rows);
        }
        go(&format!("k_dtans_gemv{k}"), &yb, 2, 0);
        let y = unsafe { std::slice::from_raw_parts(yb.contents() as *const f32, 2 * rows) };
        let sc16: Vec<u16> = scb
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let (mut emax, mut ymax) = (0f64, 0f64);
        for r in 0..rows {
            let mut acc = 0f64;
            for b8 in 0..k / 8 {
                let blk = &u[r * k + 8 * b8..r * k + 8 * b8 + 8];
                let par = blk.iter().map(|&v| v as u32).sum::<u32>() & 1;
                for (i, &c) in blk.iter().enumerate() {
                    let col = 8 * b8 + i;
                    acc += f16v(sc16[r * (k / 128) + col / 128])
                        * (c as f64 - 3.5 + if par == 1 { 0.25 } else { -0.25 })
                        * x[col] as f64;
                }
            }
            for rep in 0..2 {
                emax = emax.max((y[rep * rows + r] as f64 - acc).abs());
            }
            ymax = ymax.max(acc.abs());
        }
        let tol = 2e-5 * ymax.max(1.0);
        let pass = bad == 0 && unterminated == 0 && emax <= tol && y.iter().all(|v| v.is_finite());
        ok &= pass;
        println!("dtans {p} [{rows} x {k}]: decode mismatches {bad}/{} , unterminated lanes {unterminated}, GEMV max|y| {ymax:.4e} max err {emax:.3e} tol {tol:.1e} {}", 2 * NT * TW, if pass { "PASS" } else { "FAIL" });
        // 3. bench: nd experts per dispatch rotating over ncp replicas
        let ys = dev.new_buffer((4 * nd * rows) as u64, sh);
        let css = dev.new_buffer((4 * nd * lanes) as u64, sh);
        let bytes_e = (bs.len() + scb.len()) as f64; // stream + scales per expert-projection (headers lo / init: 12.8 KB, shared)
        for kind in ["sum", "gemv", "sum", "gemv"] {
            let name = format!("k_dtans_{kind}{k}");
            let ps = pso(&name);
            let out = if kind == "sum" { &css } else { &ys };
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&ps);
            for (i, b) in [&bsb, &lob, &inb, &lut, &scbb, &xb, out].iter().enumerate() {
                e.set_buffer(i as u64, Some(b), 0);
            }
            for i in 0..nb {
                let prm = [
                    ((i * nd) % ncp) as u32,
                    ncp as u32,
                    (bs.len() / 4) as u32,
                    (scb.len() / 2) as u32,
                ];
                e.set_bytes(7, 16, prm.as_ptr() as *const _);
                e.dispatch_thread_groups(
                    MTLSize::new((nd * lanes / TGS) as u64, 1, 1),
                    MTLSize::new(TGS as u64, 1, 1),
                );
            }
            e.end_encoding();
            let t0 = std::time::Instant::now();
            cb.commit();
            cb.wait_until_completed();
            let us = t0.elapsed().as_secs_f64() * 1e6 / nb as f64;
            let gb = nd as f64 * bytes_e / us / 1e3;
            println!("dtansbench {p} {kind}: {nd} experts/dispatch, {us:.2} us/dispatch, {:.2} MB (stream + sc) -> {gb:.0} GB/s, {:.1} Gweights/s, TG mem {} B, max threads {}",
                nd as f64 * bytes_e / 1e6, (nd * NT * TW) as f64 / us / 1e3, ps.static_threadgroup_memory_length(), ps.max_total_threads_per_threadgroup());
        }
    }
    assert!(ok, "dtans FAIL");
}
