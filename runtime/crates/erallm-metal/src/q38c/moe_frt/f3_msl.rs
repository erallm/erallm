use super::*;

/// rotation of KB inputs at `x` (device, float4-aligned; sign at `g`) into threadgroup xs, then the signed half-sum tables
/// T[c * 128 + g * 16 + m] = 1/2 sum_{i<4} (m_i ? +x'_i : -x'_i) (frt.rs, hb = 128 simdgroup FWHT);
/// E8P: also xq[j] = sum_{i<8} xs[8j + i] (unnormalised, like xs) for the per-8-block correction
fn emit_rot_tables(s: &mut String, kb: usize, nt: usize, x: &str, g: &str, f: F3) {
    assert!(kb % 128 == 0 && nt % 32 == 0);
    if f.is_s4d() {
        return emit_rot_s4d(s, kb, nt, x, g, f);
    }
    let ek = e8p_kf(f);
    let nsg = nt / 32;
    writeln!(
        s,
        "  for (uint b0 = sg * 128u; b0 < {kb}u; b0 += {}u) {{",
        nsg * 128
    )
    .unwrap();
    writeln!(s, "    const uint e0 = b0 + 4u * lane; float4 v = *(device const float4*)({x} + e0) * *(device const float4*)({g} + e0);").unwrap();
    // R74 Q38_F3_NOROT=1 (timing probe only, wrong output): no FWHT (x * sgn straight into xs) = the r23 upper bound of an
    // upstream-rotated x (the producer-epilogue Had128 absorption)
    let norot = std::env::var("Q38_F3_NOROT").is_ok_and(|v| v != "0");
    if !norot {
        s.push_str("    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w); v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);\n");
    }
    let mut m = if norot { 128 } else { 1 };
    while 4 * m < 128 {
        writeln!(s, "    {{ const float4 o = simd_shuffle_xor(v, ushort({m})); v = (lane & {m}u) ? (o - v) : (v + o); }}").unwrap();
        m *= 2;
    }
    s.push_str("    *(threadgroup float4*)(xs + e0) = v; }\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    let half = format!("{:.9e}f", 0.5 / 128f64.sqrt());
    writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{ const uint g = e >> 4, m = e & 15u; threadgroup const float* xp = xs + 4u * g;", kb * 4).unwrap();
    if let F3::Zn(np) = f {
        // E8P5 / E8P4: -1/4 S8' per block folded into T (plane weights 1 + .. + 2^(np-1) = W per 4-group: -S4' / 4W per entry,
        // W = 31 (E8P5: -S4' / 124) | 15 (E8P4: -S4' / 60)); xq[j] = 1/2 sum8 of block j (unnormalised), added for odd-parity blocks
        let w = ((1usize << np) - 1) as f64;
        writeln!(s, "    T[e] = fma({:.9e}f, (xp[0] + xp[1]) + (xp[2] + xp[3]), {half} * (((m & 1u) ? xp[0] : -xp[0]) + ((m & 2u) ? xp[1] : -xp[1]) + ((m & 4u) ? xp[2] : -xp[2]) + ((m & 8u) ? xp[3] : -xp[3]))); }}", -1.0 / (4.0 * w) / 128f64.sqrt()).unwrap();
        writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{ threadgroup const float* xp = xs + 8u * e; xq[e] = 0.5f * (((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]))); }}", kb / 8).unwrap();
    } else if ek == 2 {
        // E8P K2: the per-block constant -1/4 sum8(x') folded into the tables: every entry of group g gets -1/28 sum4_g(x')
        // (the dot reads 4 T + 2 T + 1 T per group); xq2[j] = (1/2 sum8 - x_7, x_7) of block j (unnormalised)
        writeln!(s, "    T[e] = fma({:.9e}f, (xp[0] + xp[1]) + (xp[2] + xp[3]), {half} * (((m & 1u) ? xp[0] : -xp[0]) + ((m & 2u) ? xp[1] : -xp[1]) + ((m & 4u) ? xp[2] : -xp[2]) + ((m & 8u) ? xp[3] : -xp[3]))); }}", -0.25 / 7.0 / 128f64.sqrt()).unwrap();
        writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{ threadgroup const float* xp = xs + 8u * e; float q = 0.0f; for (uint j = 0; j < 8u; j++) q += xp[j]; xq2[e] = float2(fma(0.5f, q, -xp[7]), xp[7]); }}", kb / 8).unwrap();
    } else {
        writeln!(s, "    T[e] = {half} * (((m & 1u) ? xp[0] : -xp[0]) + ((m & 2u) ? xp[1] : -xp[1]) + ((m & 4u) ? xp[2] : -xp[2]) + ((m & 8u) ? xp[3] : -xp[3])); }}").unwrap();
    }
    if ek == 1 {
        writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{ threadgroup const float* xp = xs + 8u * e; float q = 0.0f; for (uint j = 0; j < 8u; j++) q += xp[j]; xq[e] = q; }}", kb / 8).unwrap();
    }
    if f == F3::E8p && dpa().is_some() && ek == 2 {
        // DPA 2-plane slots under K2: the T entries carry -1/28 sum4 each, 4 T + 2 T leaves -3/14 sum32 per chunk: xc adds it back
        writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{ threadgroup const float* xp = xs + 32u * e; float q = 0.0f; for (uint j = 0; j < 32u; j++) q += xp[j]; xc[e] = {:.9e}f * q; }}", kb / 32, 3.0 / 14.0 / 128f64.sqrt()).unwrap();
    }
    s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
}
/// R76 S4D prologue: the same Had128 rotation of x * sgn into xs (unnormalised), the threadgroup LUT staging (tg variant), and
/// the lane-resident sign-xor masks (lane m & 15 holds the half4 sign mask of pattern m), one barrier
fn emit_rot_s4d(s: &mut String, kb: usize, nt: usize, x: &str, g: &str, f: F3) {
    let F3::S4d { cst, .. } = f else {
        unreachable!()
    };
    let nsg = nt / 32;
    writeln!(
        s,
        "  for (uint b0 = sg * 128u; b0 < {kb}u; b0 += {}u) {{",
        nsg * 128
    )
    .unwrap();
    writeln!(s, "    const uint e0 = b0 + 4u * lane; float4 v = *(device const float4*)({x} + e0) * *(device const float4*)({g} + e0);").unwrap();
    s.push_str("    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w); v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);\n");
    let mut m = 1;
    while 4 * m < 128 {
        writeln!(s, "    {{ const float4 o = simd_shuffle_xor(v, ushort({m})); v = (lane & {m}u) ? (o - v) : (v + o); }}").unwrap();
        m *= 2;
    }
    s.push_str("    *(threadgroup float4*)(xs + e0) = v; }\n");
    if !cst {
        writeln!(
            s,
            "  for (uint i = tid; i < {}u; i += {nt}u) L[i] = LUTG[i];",
            f.lut().unwrap().1
        )
        .unwrap();
    }
    let msk = |m: &str| {
        format!("uint2((({m} & 1u) ? 0x8000u : 0u) | (({m} & 2u) ? 0x80000000u : 0u), (({m} & 4u) ? 0x8000u : 0u) | (({m} & 8u) ? 0x80000000u : 0u))")
    };
    match s4d_msk() {
        "shfl" => writeln!(
            s,
            "  const uint mq = lane & 15u;\n  const uint2 MSK = {};",
            msk("mq")
        )
        .unwrap(),
        "tg" => writeln!(s, "  if (tid < 16u) SM[tid] = {};", msk("tid")).unwrap(),
        _ => {}
    }
    s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    if s4d_rot(f) == "xr" {
        // R76 r1: the 4 rotations of x' (XR_r[4v + k] = x'[4v + (k + r) & 3], row stride kb + 4: the 4 copies on distinct banks),
        // so roll(C, r) . x' = C . XR_r without moving the codeword
        writeln!(s, "  for (uint e = tid; e < {}u; e += {nt}u) {{ const uint r = e / {kb}u, i = e - r * {kb}u; XR[r * {}u + i] = xs[(i & ~3u) | ((i + r) & 3u)]; }}", 4 * kb, kb + 4).unwrap();
        s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    }
}
/// R76 Gate-1 codegen probes (all variants share them): Q38_S4D_MSK = mul (default, R76 round 2: 2-bit field x (2^15 + 2^30) & 0x80008000,
/// layer 0.911 x the same-run E8P4 arm) | shfl (lane-resident masks + simd_shuffle, the spec: 1.356 x) | tg (16-entry uint2 threadgroup
/// table: 1.031 x) | alu (constant shifts / masks: 0.932 x)
pub fn s4d_msk() -> &'static str {
    static V: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    V.get_or_init(|| match std::env::var("Q38_S4D_MSK").as_deref() {
        Ok("tg") => "tg",
        Ok("alu") => "alu",
        Ok("mul") | Err(_) => "mul",
        Ok("shfl") => "shfl",
        Ok(v) => panic!("Q38_S4D_MSK={v}: mul | shfl | tg | alu"),
    })
}
/// Q38_S4D_ROT (Z4 only) = sel (2 half4 selects, the spec, default) | u32 (packed-word funnel + swap, = sel within noise) | u64 (64-bit
/// rotate by 16 hi: 1.3-1.6 x slower) | xr (timing probe only, WRONG output: pre-rotated x' tables without rotating the sign nibble)
pub fn s4d_rot(f: F3) -> &'static str {
    if !matches!(f, F3::S4d { full: false, .. }) {
        return "none";
    }
    static V: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    V.get_or_init(|| match std::env::var("Q38_S4D_ROT").as_deref() {
        Ok("u64") => "u64",
        Ok("u32") => "u32",
        Ok("xr") => "xr",
        Ok("sel") | Err(_) => "sel",
        Ok(v) => panic!("Q38_S4D_ROT={v}: sel | u32 | u64 | xr"),
    })
}
/// the S4D chunk dot: acc += sc / sqrt 128 sum_v (s_v (x) C[idx_v]) . x'_v (sc, P_e, d_e, NCT, NE_ROW, c_base in scope)
fn emit_f3_dots4d(s: &mut String, ncb: usize, sgk: usize, acc: &str, f: F3) {
    let F3::S4d { full, cst } = f else {
        unreachable!()
    };
    let lut = if cst { "LUTG" } else { "L" };
    writeln!(
        s,
        "    for (uint cl = sgl; cl < {ncb}u; cl += {sgk}u) {{ const uint cg = c_base + cl;"
    )
    .unwrap();
    s.push_str("      const uint sw = P_e[cg * NE_ROW + row];\n");
    s.push_str(
        "      const uint2 il = ((device const uint2*)(P_e + NCT * NE_ROW))[cg * NE_ROW + row];\n",
    );
    s.push_str(
        "      const uint ih = P_e[(3u * NCT + (cg >> 1u)) * NE_ROW + row] >> ((cg & 1u) << 4u);\n",
    );
    writeln!(
        s,
        "      const float sc = {:.9e}f * float(d_e[(cg >> 2) * NE_ROW + row]); float d = 0.0f;",
        1.0 / 128f64.sqrt()
    )
    .unwrap();
    s.push_str(
        "      threadgroup const float4* xv = (threadgroup const float4*)(xs + cl * 32u);\n",
    );
    let rot = s4d_rot(f);
    // constant shift (left n >= 0, right otherwise)
    let sh = |n: i32| {
        if n >= 0 {
            format!("(sw << {n}u)")
        } else {
            format!("(sw >> {}u)", -n)
        }
    };
    for v in 0..8 {
        let w = if v < 4 { "il.x" } else { "il.y" };
        writeln!(
            s,
            "      {{ const uint lo = extract_bits({w}, {}u, 8u), hi = extract_bits(ih, {}u, 2u);",
            8 * (v & 3),
            2 * v
        )
        .unwrap();
        match (full, rot) {
            (true, _) => writeln!(s, "        half4 c = {lut}[lo | (hi << 8u)];").unwrap(),
            (false, "u64") => writeln!(s, "        half4 c = as_type<half4>(rotate(as_type<ulong>({lut}[lo]), ulong(hi << 4u)));").unwrap(),
            (false, "xr") => writeln!(s, "        half4 c = {lut}[lo];").unwrap(),
            // roll on the packed words (lo = x | y << 16, hi = z | w << 16): r & 1 = funnel by 16, r & 2 = word swap
            (false, "u32") => writeln!(s, "        uint2 u = as_type<uint2>({lut}[lo]); u = (hi & 1u) ? uint2((u.x << 16u) | (u.y >> 16u), (u.y << 16u) | (u.x >> 16u)) : u; u = (hi & 2u) ? u.yx : u; half4 c = as_type<half4>(u);").unwrap(),
            _ => writeln!(s, "        half4 c = {lut}[lo]; c = (hi & 1u) ? c.wxyz : c; c = (hi & 2u) ? c.zwxy : c;").unwrap(),
        }
        let v4 = 4 * v as i32;
        match s4d_msk() {
            "tg" => writeln!(s, "        const uint2 mk = SM[extract_bits(sw, {}u, 4u)];", 4 * v).unwrap(),
            "alu" => writeln!(s, "        const uint2 mk = uint2(({} & 0x8000u) | ({} & 0x80000000u), ({} & 0x8000u) | ({} & 0x80000000u));", sh(15 - v4), sh(30 - v4), sh(13 - v4), sh(28 - v4)).unwrap(),
            // 2-bit field e times 2^15 + 2^30 (no carries): bit 0 -> 15, bit 1 -> 31
            "mul" => writeln!(s, "        const uint2 mk = uint2(extract_bits(sw, {}u, 2u), extract_bits(sw, {}u, 2u)) * 0x40008000u & 0x80008000u;", 4 * v, 4 * v + 2).unwrap(),
            _ => writeln!(s, "        const uint2 mk = simd_shuffle(MSK, ushort(extract_bits(sw, {}u, 4u)));", 4 * v).unwrap(),
        }
        s.push_str("        c = as_type<half4>(as_type<uint2>(c) ^ mk);\n");
        if rot == "xr" {
            writeln!(s, "        const float4 x = *(threadgroup const float4*)(XR + hi * {}u + cl * 32u + {}u);", 32 * ncb + 4, 4 * v).unwrap();
        } else {
            writeln!(s, "        const float4 x = xv[{v}u];").unwrap();
        }
        s.push_str("        d = fma(float(c.x), x.x, fma(float(c.y), x.y, fma(float(c.z), x.z, fma(float(c.w), x.w, d)))); }\n");
    }
    writeln!(s, "      {acc} = fma(sc, d, {acc}); }}").unwrap();
}
/// the S4D LUT buffer argument (buffer 6)
fn s4d_arg(f: F3) -> &'static str {
    if f.is_s4d() {
        " constant half4* LUTG [[buffer(6)]],"
    } else {
        ""
    }
}
/// threadgroup declaration of the E8P block sums (empty for FRT3); S4D: the staged LUT (tg variant)
fn xq_decl(kb: usize, f: F3) -> String {
    if let F3::S4d { cst, .. } = f {
        let mut d = if cst {
            String::new()
        } else {
            format!(" threadgroup half4 L[{}];", f.lut().unwrap().1)
        };
        if s4d_msk() == "tg" {
            d += " threadgroup uint2 SM[16];";
        }
        if s4d_rot(f) == "xr" {
            d += &format!(" threadgroup float XR[{}];", 4 * (kb + 4));
        }
        return d;
    }
    if let F3::Zn(_) = f {
        return format!(" threadgroup float xq[{}];", kb / 8);
    }
    let mut d = match e8p_kf(f) {
        1 => format!(" threadgroup float xq[{}];", kb / 8),
        2 => format!(" threadgroup float2 xq2[{}];", kb / 8),
        _ => String::new(),
    };
    if f == F3::E8p && dpa().is_some() && e8p_kf(f) == 2 {
        d += &format!(" threadgroup float xc[{}];", kb / 32);
    }
    d
}
/// Q38_E8P_DPA_RANK=r (E8P only, 1..9; unset / 0 = off): DPA-MoE tail truncation. Router slots >= r skip plane 0 (the top-k
/// lists experts by descending weight, so slot = rank): w' = g sc (4 b2 + 2 b1 - 3), i.e. b0 and the coset offset at their
/// means (the 2-plane dot is 4 T[p2] + 2 T[p1], no parity / coset correction, no p0 load); g = Q38_E8P_DPA_G (default 1;
/// R61 experiment A: 0.9274). r = 7: ranks 8..10 (30 % of the expert slots), r = 6: ranks 7..10 (40 %)
pub fn dpa() -> Option<(u32, f32)> {
    if !e8p_on() {
        return None;
    }
    static V: std::sync::OnceLock<Option<(u32, f32)>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let r: u32 = std::env::var("Q38_E8P_DPA_RANK")
            .map(|v| v.parse().unwrap())
            .unwrap_or(0);
        assert!(
            r < TOPK as u32,
            "Q38_E8P_DPA_RANK={r}: 0 (off) .. {}",
            TOPK - 1
        );
        let g: f32 = std::env::var("Q38_E8P_DPA_G")
            .map(|v| v.parse().unwrap())
            .unwrap_or(1.0);
        (r > 0).then_some((r, g))
    })
}
/// E8P correction variant (0 = FRT3): Q38_E8P_K=1 per-block popcount + 2 fma; 2 (default) = constant folded into T, SWAR
/// parity of the 4 blocks, 2 selects per block
pub fn e8p_k() -> u32 {
    if e8p_on() {
        e8p_kf(F3::E8p)
    } else {
        0
    }
}
/// the E8P correction variant of format f (0 unless E8P v3; Q38_E8P_K)
pub fn e8p_kf(f: F3) -> u32 {
    if f != F3::E8p {
        return 0;
    }
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let k = std::env::var("Q38_E8P_K")
            .map(|v| v.parse().unwrap())
            .unwrap_or(2);
        assert!(k == 1 || k == 2, "Q38_E8P_K={k}: 1 | 2");
        k
    })
}

/// one expert's rows over the TG's chunks (P_e / d_e / NCT / NE_ROW / c_base / slot in scope); Q38_E8P_DPA_RANK: slots >= r
/// take the 2-plane dot
fn emit_f3_dot(s: &mut String, ncb: usize, sgk: usize, acc: &str, f: F3) {
    let Some((r, g)) = dpa().filter(|_| f == F3::E8p) else {
        return emit_f3_dot3(s, ncb, sgk, acc, f);
    };
    writeln!(s, "    if (slot < {r}u) {{").unwrap();
    emit_f3_dot3(s, ncb, sgk, acc, f);
    s.push_str("    } else {\n");
    writeln!(
        s,
        "    for (uint cl = sgl; cl < {ncb}u; cl += {sgk}u) {{ const uint cg = c_base + cl;"
    )
    .unwrap();
    s.push_str("      const uint p1 = P_e[(NCT + cg) * NE_ROW + row], p2 = P_e[(2u * NCT + cg) * NE_ROW + row];\n");
    writeln!(
        s,
        "      const float sc = {:.9e}f * float(d_e[(cg >> 2) * NE_ROW + row]); float d = {};",
        g,
        if e8p_kf(f) == 2 { "xc[cl]" } else { "0.0f" }
    )
    .unwrap();
    if std::env::var("Q38_F3_BO").map(|v| v != "0").unwrap_or(true) {
        s.push_str(
            "      threadgroup const uchar* tb = (threadgroup const uchar*)(T + cl * 128u);\n",
        );
        for g in 0..8 {
            let bo = |p: &str| match g {
                0 => format!("(({p} << 2u) & 60u)"),
                _ => format!("(({p} >> {}u) & 60u)", 4 * g - 2),
            };
            let ld = |p: &str| {
                format!(
                    "*(threadgroup const float*)(tb + ({}u + {}))",
                    64 * g,
                    bo(p)
                )
            };
            writeln!(
                s,
                "      d += fma(4.0f, {}, 2.0f * {});",
                ld("p2"),
                ld("p1")
            )
            .unwrap();
        }
    } else {
        for g in 0..8 {
            let sh = 4 * g;
            let nb = |p: &str| {
                if sh == 0 {
                    format!("({p} & 15u)")
                } else {
                    format!("(({p} >> {sh}u) & 15u)")
                }
            };
            writeln!(s, "      {{ threadgroup const float* t = T + (cl * 8u + {g}u) * 16u; d += fma(4.0f, t[{}], 2.0f * t[{}]); }}", nb("p2"), nb("p1")).unwrap();
        }
    }
    writeln!(s, "      {acc} = fma(sc, d, {acc}); }}\n    }}").unwrap();
}
/// the E8P5 / E8P4 np-plane dot: acc += sc (sum_b 2^b T[nib_b] + 1/2 S8 of the odd-parity blocks / sqrt 128)
fn emit_f3_dotz(s: &mut String, ncb: usize, sgk: usize, acc: &str, np: usize) {
    assert!(np == 4 || np == 5);
    writeln!(
        s,
        "    for (uint cl = sgl; cl < {ncb}u; cl += {sgk}u) {{ const uint cg = c_base + cl;"
    )
    .unwrap();
    s.push_str("      const uint p0 = P_e[cg * NE_ROW + row], p1 = P_e[(NCT + cg) * NE_ROW + row], p2 = P_e[(2u * NCT + cg) * NE_ROW + row], p3 = P_e[(3u * NCT + cg) * NE_ROW + row]");
    s.push_str(if np == 5 {
        ", p4 = P_e[(4u * NCT + cg) * NE_ROW + row];\n"
    } else {
        ";\n"
    });
    s.push_str("      const float sc = float(d_e[(cg >> 2) * NE_ROW + row]); float d = 0.0f;\n");
    s.push_str("      threadgroup const uchar* tb = (threadgroup const uchar*)(T + cl * 128u);\n");
    for g in 0..8 {
        let bo = |p: &str| match g {
            0 => format!("(({p} << 2u) & 60u)"),
            _ => format!("(({p} >> {}u) & 60u)", 4 * g - 2),
        };
        let ld = |p: &str| {
            format!(
                "*(threadgroup const float*)(tb + ({}u + {}))",
                64 * g,
                bo(p)
            )
        };
        if np == 5 {
            writeln!(
                s,
                "      d += fma(16.0f, {}, fma(8.0f, {}, fma(4.0f, {}, fma(2.0f, {}, {}))));",
                ld("p4"),
                ld("p3"),
                ld("p2"),
                ld("p1"),
                ld("p0")
            )
            .unwrap();
        } else {
            writeln!(
                s,
                "      d += fma(8.0f, {}, fma(4.0f, {}, fma(2.0f, {}, {})));",
                ld("p3"),
                ld("p2"),
                ld("p1"),
                ld("p0")
            )
            .unwrap();
        }
    }
    // byte parity of p0 (bit 8b of the xor fold = parity of the 8 code lsbs of block b)
    s.push_str(
        "      uint pv = p0 ^ (p0 >> 4u); pv ^= pv >> 2u; pv ^= pv >> 1u; float cr = 0.0f;\n",
    );
    for b in 0..4 {
        writeln!(
            s,
            "      cr += ((pv >> {}u) & 1u) ? xq[cl * 4u + {b}u] : 0.0f;",
            8 * b
        )
        .unwrap();
    }
    writeln!(s, "      d = fma({:.9e}f, cr, d);", 1.0 / 128f64.sqrt()).unwrap();
    writeln!(s, "      {acc} = fma(sc, d, {acc}); }}").unwrap();
}
/// the 3-plane dot: acc += sc (sum_b 2^b T[nib_b] + E8P correction)
fn emit_f3_dot3(s: &mut String, ncb: usize, sgk: usize, acc: &str, f: F3) {
    if let F3::Zn(np) = f {
        return emit_f3_dotz(s, ncb, sgk, acc, np);
    }
    if f.is_s4d() {
        return emit_f3_dots4d(s, ncb, sgk, acc, f);
    }
    writeln!(
        s,
        "    for (uint cl = sgl; cl < {ncb}u; cl += {sgk}u) {{ const uint cg = c_base + cl;"
    )
    .unwrap();
    s.push_str("      const uint p0 = P_e[cg * NE_ROW + row], p1 = P_e[(NCT + cg) * NE_ROW + row], p2 = P_e[(2u * NCT + cg) * NE_ROW + row];\n");
    let e8p = f == F3::E8p;
    if e8p {
        s.push_str(
            "      const float sc = float(d_e[(cg >> 2) * NE_ROW + row]); float d = 0.0f;\n",
        );
    } else {
        s.push_str("      const float sc = 36.0f * float(d_e[(cg >> 2) * NE_ROW + row]); float d = 0.0f;\n");
    }
    // Q38_F3_BO (default on; =0 old path; in-model M=3 f3 -1.3%, M=1 -1%, bit-exact): byte offsets extracted directly ((p >> (4g - 2)) & 60) into a byte-addressed T row (same values, same order)
    if std::env::var("Q38_F3_BO").map(|v| v != "0").unwrap_or(true) {
        s.push_str(
            "      threadgroup const uchar* tb = (threadgroup const uchar*)(T + cl * 128u);\n",
        );
        for g in 0..8 {
            let bo = |p: &str| match g {
                0 => format!("(({p} << 2u) & 60u)"),
                _ => format!("(({p} >> {}u) & 60u)", 4 * g - 2),
            };
            let ld = |p: &str| {
                format!(
                    "*(threadgroup const float*)(tb + ({}u + {}))",
                    64 * g,
                    bo(p)
                )
            };
            writeln!(
                s,
                "      d += fma(4.0f, {}, fma(2.0f, {}, {}));",
                ld("p2"),
                ld("p1"),
                ld("p0")
            )
            .unwrap();
        }
    } else {
        for g in 0..8 {
            let sh = 4 * g;
            let nb = |p: &str| {
                if sh == 0 {
                    format!("({p} & 15u)")
                } else {
                    format!("(({p} >> {sh}u) & 15u)")
                }
            };
            writeln!(s, "      {{ threadgroup const float* t = T + (cl * 8u + {g}u) * 16u; d += fma(4.0f, t[{}], fma(2.0f, t[{}], t[{}])); }}", nb("p2"), nb("p1"), nb("p0")).unwrap();
        }
    }
    if e8p && e8p_kf(f) == 2 {
        // (par - h) x7 + (h ? 1/4 : -1/4) S8 = h (S8 / 2 - x7) + par x7 - S8 / 4 (the last term is in T); par of all 4 blocks at
        // once: bit 8b of the xor-fold of p0 & 0x7F7F7F7F (shifts 4, 2, 1 stay inside each byte)
        s.push_str("      uint pv = p0 & 0x7F7F7F7Fu; pv ^= pv >> 4; pv ^= pv >> 2; pv ^= pv >> 1; float cr = 0.0f;\n");
        for b in 0..4 {
            writeln!(s, "      {{ const float2 q = xq2[cl * 4u + {b}u]; cr += ((p0 >> {}u) & 1u) ? q.x : 0.0f; cr += ((pv >> {}u) & 1u) ? q.y : 0.0f; }}", 8 * b + 7, 8 * b).unwrap();
        }
        writeln!(s, "      d = fma({:.9e}f, cr, d);", 1.0 / 128f64.sqrt()).unwrap();
    } else if e8p {
        // per 8-block b: h = plane-0 bit 8b+7, par = parity of plane-0 bits 8b..8b+6; xs / xq unnormalised (x' = xs / sqrt 128)
        s.push_str("      float cr = 0.0f;\n");
        for b in 0..4 {
            writeln!(s, "      {{ const uint hb = (p0 >> {}u) & 1u; const float pc = float(popcount(p0 & {:#x}u) & 1u) - float(hb); cr = fma(pc, xs[cl * 32u + {}u], fma(hb ? 0.25f : -0.25f, xq[cl * 4u + {b}u], cr)); }}",
                8 * b + 7, 0x7Fu32 << (8 * b), 8 * b + 7).unwrap();
        }
        writeln!(s, "      d = fma({:.9e}f, cr, d);", 1.0 / 128f64.sqrt()).unwrap();
    }
    writeln!(s, "      {acc} = fma(sc, d, {acc}); }}").unwrap();
}

/// FRT3 egu (buffers: P, D3, x [2560], partials [ks][10][1280], eid [10], sgn [2560])
pub fn gen_egu_f3(c: &EguCfg) -> String {
    gen_egu_f3_as(c, f3_fmt(), &egu_f3_name(c))
}
/// the f3 egu of format f under kernel name `name`
pub fn gen_egu_f3_as(c: &EguCfg, f: F3, name: &str) -> String {
    let kk = D / c.ks;
    assert!(
        !c.u4 && !c.dyn_p && kk == c.kb && D % c.ks == 0 && kk % 128 == 0,
        "egu f3: one block per K slice"
    );
    assert!(TOPK % c.e_tg == 0 && N_EGU % (32 * c.rg) == 0);
    let (ncb, nt, rt_n, eg_n) = (c.kb / 32, c.threads(), N_EGU / (32 * c.rg), TOPK / c.e_tg);
    let mut s = String::new();
    writeln!(s, "kernel void {name}(device const uint* P [[buffer(0)]], device const half* D3 [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]], device const uint* eid [[buffer(4)]], device const float* sgn [[buffer(5)]],{}", s4d_arg(f)).unwrap();
    s.push_str("  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {\n");
    writeln!(s, "  const uint RT = {rt_n}u, EG = {eg_n}u, sl = tg / (RT * EG), rem = tg - sl * (RT * EG), eg = rem / RT, rt = rem - eg * RT;").unwrap();
    writeln!(
        s,
        "  const uint rgi = sg / {}u, sgl = sg - rgi * {}u, row = (rt * {}u + rgi) * 32u + lane;",
        c.sgk, c.sgk, c.rg
    )
    .unwrap();
    writeln!(
        s,
        "  constexpr uint NE_ROW = {N_EGU}u, NCT = {}u, NGT = {}u;",
        D / 32,
        D / 128
    )
    .unwrap();
    let td = if f.is_s4d() {
        String::new()
    } else {
        format!("threadgroup float T[{}]; ", c.kb * 4)
    };
    writeln!(
        s,
        "  {td}threadgroup float xs[{}]; threadgroup float red[{nt}];{}",
        c.kb,
        xq_decl(c.kb, f)
    )
    .unwrap();
    writeln!(s, "  const uint k_base = sl * {kk}u, c_base = k_base >> 5;").unwrap();
    emit_rot_tables(&mut s, c.kb, nt, "x0 + k_base", "sgn + k_base", f);
    writeln!(s, "  for (uint ee = 0; ee < {}u; ee++) {{", c.e_tg).unwrap();
    writeln!(
        s,
        "    const uint slot = eg * {}u + ee; const ulong ex_ = (ulong)eid[slot];",
        c.e_tg
    )
    .unwrap();
    writeln!(s, "    device const uint* P_e = P + ex_ * ({}u * NE_ROW); device const half* d_e = D3 + ex_ * (NGT * NE_ROW);\n    float a = 0.0f;", f.rows(D / 32)).unwrap();
    emit_f3_dot(&mut s, ncb, c.sgk, "a", f);
    s.push_str("    red[sg * 32u + lane] = a; threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    writeln!(s, "    if (sgl == 0) {{ float t = 0.0f; for (uint k = 0; k < {}u; k++) t += red[(rgi * {}u + k) * 32u + lane]; y0[(sl * 10u + slot) * NE_ROW + row] = t; }}", c.sgk, c.sgk).unwrap();
    writeln!(
        s,
        "    if (ee + 1u < {}u) threadgroup_barrier(mem_flags::mem_threadgroup);\n  }}\n}}",
        c.e_tg
    )
    .unwrap();
    s
}

/// bench only (q38c moe3chk, Q38_MOE3_MT=mt): the upper bound of an M-token fused egu when all mt tokens route to the same 10
/// experts: per-token tables T_t (same values as gen_egu_f3), weights loaded and byte offsets extracted once, per-token
/// gathers / fma in the single-token order (bit-identical per token). x [mt][2560], partials [mt][ks][10][1280]
pub fn gen_egu_f3_mt(c: &EguCfg, mt: usize) -> String {
    assert!(
        !e8p_on() && !e8p5_on(),
        "k_egu_f3_mt: FRT3 only (no E8P correction)"
    );
    let kk = D / c.ks;
    let (ncb, nt, rt_n, eg_n) = (c.kb / 32, c.threads(), N_EGU / (32 * c.rg), TOPK / c.e_tg);
    let mut s = String::new();
    writeln!(s, "kernel void k_egu_f3_mt{mt}(device const uint* P [[buffer(0)]], device const half* D3 [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]], device const uint* eid [[buffer(4)]], device const float* sgn [[buffer(5)]],").unwrap();
    s.push_str("  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {\n");
    writeln!(s, "  const uint RT = {rt_n}u, EG = {eg_n}u, sl = tg / (RT * EG), rem = tg - sl * (RT * EG), eg = rem / RT, rt = rem - eg * RT;").unwrap();
    writeln!(
        s,
        "  const uint rgi = sg / {}u, sgl = sg - rgi * {}u, row = (rt * {}u + rgi) * 32u + lane;",
        c.sgk, c.sgk, c.rg
    )
    .unwrap();
    writeln!(
        s,
        "  constexpr uint NE_ROW = {N_EGU}u, NCT = {}u, NGT = {}u;",
        D / 32,
        D / 128
    )
    .unwrap();
    writeln!(
        s,
        "  threadgroup float TA[{}]; threadgroup float xs[{}]; threadgroup float red[{nt}];",
        mt * c.kb * 4,
        c.kb
    )
    .unwrap();
    writeln!(s, "  const uint k_base = sl * {kk}u, c_base = k_base >> 5;").unwrap();
    for t in 0..mt {
        writeln!(s, "  {{ threadgroup float* T = TA + {}u;", t * c.kb * 4).unwrap();
        emit_rot_tables(
            &mut s,
            c.kb,
            nt,
            &format!("x0 + {}u + k_base", t * D),
            "sgn + k_base",
            F3::Frt3,
        );
        s.push_str("  }\n");
    }
    writeln!(s, "  for (uint ee = 0; ee < {}u; ee++) {{", c.e_tg).unwrap();
    writeln!(
        s,
        "    const uint slot = eg * {}u + ee; const ulong ex_ = (ulong)eid[slot];",
        c.e_tg
    )
    .unwrap();
    s.push_str("    device const uint* P_e = P + ex_ * (3u * NCT * NE_ROW); device const half* d_e = D3 + ex_ * (NGT * NE_ROW);\n");
    for t in 0..mt {
        writeln!(s, "    float a{t} = 0.0f;").unwrap();
    }
    writeln!(
        s,
        "    for (uint cl = sgl; cl < {ncb}u; cl += {}u) {{ const uint cg = c_base + cl;",
        c.sgk
    )
    .unwrap();
    s.push_str("      const uint p0 = P_e[cg * NE_ROW + row], p1 = P_e[(NCT + cg) * NE_ROW + row], p2 = P_e[(2u * NCT + cg) * NE_ROW + row];\n");
    s.push_str("      const float sc = 36.0f * float(d_e[(cg >> 2) * NE_ROW + row]);\n");
    for t in 0..mt {
        writeln!(s, "      float d{t} = 0.0f; threadgroup const uchar* tb{t} = (threadgroup const uchar*)(TA + {}u + cl * 128u);", t * c.kb * 4).unwrap();
    }
    for g in 0..8 {
        let bo = |p: &str| match g {
            0 => format!("(({p} << 2u) & 60u)"),
            _ => format!("(({p} >> {}u) & 60u)", 4 * g - 2),
        };
        writeln!(
            s,
            "      {{ const uint o0 = {}u + {}, o1 = {}u + {}, o2 = {}u + {};",
            64 * g,
            bo("p0"),
            64 * g,
            bo("p1"),
            64 * g,
            bo("p2")
        )
        .unwrap();
        for t in 0..mt {
            let ld = |o: &str| format!("*(threadgroup const float*)(tb{t} + {o})");
            writeln!(
                s,
                "        d{t} += fma(4.0f, {}, fma(2.0f, {}, {}));",
                ld("o2"),
                ld("o1"),
                ld("o0")
            )
            .unwrap();
        }
        s.push_str("      }\n");
    }
    for t in 0..mt {
        writeln!(s, "      a{t} = fma(sc, d{t}, a{t});").unwrap();
    }
    s.push_str("    }\n");
    for t in 0..mt {
        writeln!(
            s,
            "    red[sg * 32u + lane] = a{t}; threadgroup_barrier(mem_flags::mem_threadgroup);"
        )
        .unwrap();
        writeln!(s, "    if (sgl == 0) {{ float q = 0.0f; for (uint k = 0; k < {}u; k++) q += red[(rgi * {}u + k) * 32u + lane]; y0[{}u + (sl * 10u + slot) * NE_ROW + row] = q; }}", c.sgk, c.sgk, t * c.ks * TOPK * N_EGU).unwrap();
        s.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    }
    s.push_str("  }\n}\n");
    s
}

/// FRT3 edn (buffers: P, D3, act [10][640], pd [10][2560], eid [10], sgn [640])
pub fn gen_edn_f3(c: &EdnCfg) -> String {
    gen_edn_f3_as(c, f3_fmt(), &edn_f3_name(c))
}
/// the f3 edn of format f under kernel name `name`
pub fn gen_edn_f3_as(c: &EdnCfg, f: F3, name: &str) -> String {
    assert!(
        !c.u4 && !c.dyn_p && c.kb == INTER && N_EDN % (32 * c.rg) == 0,
        "edn f3: one block"
    );
    let (ncb, nt, rt_n) = (c.kb / 32, c.threads(), N_EDN / (32 * c.rg));
    let mut s = String::new();
    writeln!(s, "kernel void {name}(device const uint* P [[buffer(0)]], device const half* D3 [[buffer(1)]], device const float* x0 [[buffer(2)]], device float* y0 [[buffer(3)]], device const uint* eid [[buffer(4)]], device const float* sgn [[buffer(5)]],{}", s4d_arg(f)).unwrap();
    s.push_str("  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {\n");
    writeln!(
        s,
        "  const uint RT = {rt_n}u, slot = tg / RT, rt = tg - slot * RT;"
    )
    .unwrap();
    writeln!(
        s,
        "  const uint rgi = sg / {}u, sgl = sg - rgi * {}u, row = (rt * {}u + rgi) * 32u + lane;",
        c.sgk, c.sgk, c.rg
    )
    .unwrap();
    writeln!(
        s,
        "  constexpr uint NE_ROW = {N_EDN}u, NCT = {}u, NGT = {}u, c_base = 0u;",
        INTER / 32,
        INTER / 128
    )
    .unwrap();
    let td = if f.is_s4d() {
        String::new()
    } else {
        format!("threadgroup float T[{}]; ", c.kb * 4)
    };
    writeln!(
        s,
        "  {td}threadgroup float xs[{}]; threadgroup float red[{nt}];{}",
        c.kb,
        xq_decl(c.kb, f)
    )
    .unwrap();
    writeln!(s, "  const ulong ex = (ulong)eid[slot];").unwrap();
    emit_rot_tables(&mut s, c.kb, nt, &format!("x0 + slot * {INTER}u"), "sgn", f);
    writeln!(s, "  device const uint* P_e = P + ex * ({}u * NE_ROW); device const half* d_e = D3 + ex * (NGT * NE_ROW);\n  float acc = 0.0f;", f.rows(INTER / 32)).unwrap();
    emit_f3_dot(&mut s, ncb, c.sgk, "acc", f);
    s.push_str("  red[sg * 32u + lane] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    writeln!(s, "  if (sgl == 0) {{ float a = 0.0f; for (uint k = 0; k < {}u; k++) a += red[(rgi * {}u + k) * 32u + lane]; y0[slot * NE_ROW + row] = a; }}\n}}", c.sgk, c.sgk).unwrap();
    s
}
