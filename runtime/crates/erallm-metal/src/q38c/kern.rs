//! Codegen: MSL GEMV templates specialized on (bits, K, gs, R). One template, many instances: shapes and strides
//! are compile-time constants, the matrix loop is not unrolled per layer (offset tables pick the layer).
//!
//! Decode GEMV (M = 1), affine quantization w = s*q + b per group of 64:
//!   y_r = sum_g s_g * (sum_{j in g} q_j x_j) + b_g * (sum_{j in g} x_j)
//! Each simdgroup owns R rows per round (grid-stride over row groups, persistent grid); lane l reads 16-byte
//! chunks l, l+32, ... of the row. x sits in threadgroup memory (loaded once per threadgroup).

pub fn gemv_name(bits: usize, k: usize, r: usize) -> String {
    format!("k_gemv_b{bits}_k{k}_r{r}")
}

pub fn gemv_msl(bits: usize, k: usize, gs: usize, r: usize) -> String {
    let rb = k * bits / 8; // row bytes
    let nc = rb / 16; // 16-byte chunks per row
    let wpc = 16 * 8 / bits; // weights per chunk (16 for 8-bit, 32 for 4-bit)
    let cpg = gs / wpc; // chunks per group
    let u = nc.div_ceil(32);
    let ng = k / gs;
    let name = gemv_name(bits, k, r);
    let mut s = String::new();
    s += &format!("kernel void {name}(device const uint4* qs [[buffer(0)]], device const uint* sb [[buffer(1)]], device const float* x [[buffer(2)]],\n");
    s += "  device float* y [[buffer(3)]], constant uint& rows [[buffer(4)]],\n";
    s += "  uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],\n";
    s += "  uint nsgt [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], uint ntid [[threads_per_threadgroup]]) {\n";
    s += &format!("  threadgroup float xs[{k}];\n");
    s += &format!("  for (uint i = tid; i < {k}u; i += ntid) xs[i] = x[i];\n");
    s += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    s += &format!("  const uint nrg = rows / {r}u, gsid = tg * nsgt + sg, nsg = ntg * nsgt;\n");
    s += "  for (uint g = gsid; g < nrg; g += nsg) {\n";
    for i in 0..r {
        s += &format!("    float a{i} = 0.0f;\n");
    }
    for uu in 0..u {
        let full = (uu + 1) * 32 <= nc;
        s += &format!("    {{ const uint c = lane + {}u;\n", uu * 32);
        if !full {
            s += &format!("      if (c < {nc}u) {{\n");
        } else {
            s += "      {\n";
        }
        s += &format!(
            "      threadgroup const float4* xp = (threadgroup const float4*)(xs + c * {wpc}u);\n"
        );
        for j in 0..wpc / 4 {
            s += &format!("      float4 x{j} = xp[{j}];\n");
        }
        let sum = (0..wpc / 4)
            .map(|j| format!("x{j}"))
            .collect::<Vec<_>>()
            .join(" + ");
        s += &format!("      float4 xt = {sum}; float xsum = (xt.x + xt.y) + (xt.z + xt.w);\n");
        s += &format!("      const uint gi = c / {cpg}u;\n");
        for i in 0..r {
            s += &format!("      {{ const uint row = g * {r}u + {i}u; uint4 w = qs[row * {nc}u + c]; uint sbv = sb[row * {ng}u + gi];\n");
            s += "        float sc = as_type<float>(sbv << 16), bi = as_type<float>(sbv & 0xffff0000u);\n";
            if bits == 8 {
                s += "        float d = dot(float4(as_type<uchar4>(w.x)), x0) + dot(float4(as_type<uchar4>(w.y)), x1) + dot(float4(as_type<uchar4>(w.z)), x2) + dot(float4(as_type<uchar4>(w.w)), x3);\n";
            } else {
                s += "        const uint m = 0x0f0f0f0fu;\n";
                s += "        float d = dot(float4(as_type<uchar4>(w.x & m)), x0) + dot(float4(as_type<uchar4>((w.x >> 4) & m)), x1)\n";
                s += "                + dot(float4(as_type<uchar4>(w.y & m)), x2) + dot(float4(as_type<uchar4>((w.y >> 4) & m)), x3)\n";
                s += "                + dot(float4(as_type<uchar4>(w.z & m)), x4) + dot(float4(as_type<uchar4>((w.z >> 4) & m)), x5)\n";
                s += "                + dot(float4(as_type<uchar4>(w.w & m)), x6) + dot(float4(as_type<uchar4>((w.w >> 4) & m)), x7);\n";
            }
            s += &format!("        a{i} = fma(sc, d, fma(bi, xsum, a{i})); }}\n");
        }
        s += "      } }\n";
    }
    for i in 0..r {
        s += &format!(
            "    {{ float v = simd_sum(a{i}); if (lane == 0) y[g * {r}u + {i}u] = v; }}\n"
        );
    }
    s += "  }\n}\n";
    s
}
