//! Wave 6G-1 / Wave 6J-1 GPU-free verification:
//! 1. Exact CPU mirror of baseline `k_gdn_prefill_pf_fp32_r4` vs single-pass software-pipelined
//!    GDN (`k_gdn_conv_prep_w6g` + `k_gdn_pipe_recur_w6g`) across `mc in {1, 2, 3, 7, 12, 13, 31, 32, 33, 64, 100, 257}`,
//!    35B (`hv/hk=2`) & 125B (`hv/hk=3`) GQA ratios, extreme `g -> 0` / `g -> 1`, `beta = 0 / 1`,
//!    and multi-chunk `cs_in` / `cs_out` chaining (`max_rel < 2e-3`, `cs_out` 0-ULP, 0 NaN/Inf).
//! 2. Strict raw toggle, preflight conflicts, shape & checked overflow bounds, loaded-model gates,
//!    source wiring order, and MSL structural checks.

use super::*;

#[path = "tests_cfg.rs"]
mod cfg;

#[inline]
fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline]
fn f32_to_bf16_trunc(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

#[inline]
fn silu(v: f32) -> f32 {
    v / (1.0f32 + (-v).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    x.max(0.0f32) + (1.0f32 + (-x.abs()).exp()).ln()
}

struct GdnCase {
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    mc: usize,
    proj: Vec<f32>,
    cw: Vec<u16>,
    alog: Vec<u16>,
    dtb: Vec<u16>,
    cs_in: Vec<f32>,
    s_init: Vec<f32>,
}

impl GdnCase {
    fn key(&self) -> usize {
        self.hk * self.dk
    }
    fn ch(&self) -> usize {
        2 * self.key() + self.hv * self.dv
    }
    fn gy(&self) -> usize {
        self.hv * self.dv
    }
    fn gproj(&self) -> usize {
        self.ch() + self.gy() + 2 * self.hv
    }
    fn conv4_tap(&self, idx: isize, c: usize) -> f32 {
        if idx < 0 {
            self.cs_in[(idx + 3) as usize * self.ch() + c]
        } else {
            self.proj[idx as usize * self.gproj() + c]
        }
    }
    fn conv4_pf(&self, t: usize, c: usize) -> f32 {
        let ti = t as isize;
        let acc = ((bf16_to_f32(self.cw[4 * c]) * self.conv4_tap(ti - 3, c)
            + bf16_to_f32(self.cw[4 * c + 1]) * self.conv4_tap(ti - 2, c))
            + bf16_to_f32(self.cw[4 * c + 2]) * self.conv4_tap(ti - 1, c))
            + bf16_to_f32(self.cw[4 * c + 3]) * self.proj[t * self.gproj() + c];
        silu(acc)
    }
    fn conv_roll_pf(&self, cs_out: &mut [f32], c: usize) {
        let mci = self.mc as isize;
        let ch = self.ch();
        cs_out[c] = self.conv4_tap(mci - 3, c);
        cs_out[ch + c] = self.conv4_tap(mci - 2, c);
        cs_out[2 * ch + c] = self.conv4_tap(mci - 1, c);
    }
}

/// Token-by-token CPU mirror of `k_gdn_prefill_pf_fp32_r4` (`S: [HV][DV][DK]`).
fn run_baseline_gdn(case: &GdnCase) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (hk, hv, dk, dv, mc) = (case.hk, case.hv, case.dk, case.dv, case.mc);
    let (key, ch, gy, gproj) = (case.key(), case.ch(), case.gy(), case.gproj());
    let qscale = 1.0f32 / (dk as f32).sqrt();
    let mut s = case.s_init.clone();
    let mut y = vec![0.0f32; mc * gy];
    let mut cs_out = vec![0.0f32; 3 * ch];

    for h in 0..hv {
        let kh = h / (hv / hk);
        let ea = bf16_to_f32(case.alog[h]).exp();
        let dtbh = bf16_to_f32(case.dtb[h]);
        for t in 0..mc {
            let mut q = vec![0.0f32; dk];
            let mut k = vec![0.0f32; dk];
            let (mut sq, mut sk) = (0.0f32, 0.0f32);
            for d in 0..dk {
                q[d] = case.conv4_pf(t, kh * dk + d);
                k[d] = case.conv4_pf(t, key + kh * dk + d);
                sq += q[d] * q[d];
                sk += k[d] * k[d];
            }
            let rq = (1.0f32 / (sq + 1e-6f32).sqrt()) * qscale;
            let rk = 1.0f32 / (sk + 1e-6f32).sqrt();
            for d in 0..dk {
                q[d] *= rq;
                k[d] *= rk;
            }
            let a = case.proj[t * gproj + ch + gy + h];
            let b = case.proj[t * gproj + ch + gy + hv + h];
            let gt = (-ea * softplus(a + dtbh)).exp();
            let bt = 1.0f32 / (1.0f32 + (-b).exp());
            for dvr in 0..dv {
                let v = case.conv4_pf(t, 2 * key + h * dv + dvr);
                let s_row = &mut s[(h * dv + dvr) * dk..(h * dv + dvr + 1) * dk];
                let mut kv = 0.0f32;
                for d in 0..dk {
                    s_row[d] *= gt;
                    kv += s_row[d] * k[d];
                }
                let delta = (v - kv) * bt;
                let mut o = 0.0f32;
                for d in 0..dk {
                    s_row[d] += k[d] * delta;
                    o += s_row[d] * q[d];
                }
                y[t * gy + h * dv + dvr] = o;
            }
        }
    }
    for c in 0..ch {
        case.conv_roll_pf(&mut cs_out, c);
    }
    (y, s, cs_out)
}

/// Exact IEEE-754 binary16 round-to-nearest-even bits (`65504` -> `0x7bff`, `65520`/`65536` -> `0x7c00` +inf).
#[inline]
pub(super) fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp_raw = (bits >> 23) & 0xff;
    let mant = bits & 0x7fffff;
    if exp_raw == 0xff {
        return if mant == 0 {
            (sign | 0x7c00) as u16
        } else {
            (sign | 0x7e00 | (mant >> 13)) as u16
        };
    }
    let exp = exp_raw as i32 - 127;
    if exp > 15 {
        (sign | 0x7c00) as u16
    } else if exp < -14 {
        let shift = -14 - exp;
        if shift > 11 {
            sign as u16
        } else {
            let m = 0x800000 | mant;
            let rshift = (13 + shift) as u32;
            let q = m >> rshift;
            let rem = m & ((1 << rshift) - 1);
            let half = 1 << (rshift - 1);
            let q = q + u32::from(rem > half || (rem == half && (q & 1) != 0));
            (sign | q) as u16
        }
    } else {
        let e = (exp + 15) as u32;
        let q = mant >> 13;
        let rem = mant & 0x1fff;
        let q = q + u32::from(rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0));
        if q == 0x400 {
            (sign | ((e + 1) << 10)) as u16
        } else {
            (sign | (e << 10) | q) as u16
        }
    }
}

/// Exact IEEE-754 binary16 decode to `f32` (preserving subnormals, `+/-inf`, and `NaN`).
#[inline]
pub(super) fn f16_bits_to_f32(h: u16) -> f32 {
    let hs = ((h as u32) & 0x8000) << 16;
    let he = ((h as u32) >> 10) & 0x1f;
    let hm = (h as u32) & 0x3ff;
    if he == 0x1f {
        if hm == 0 {
            f32::from_bits(hs | 0x7f80_0000)
        } else {
            f32::from_bits(hs | 0x7fc0_0000 | (hm << 13))
        }
    } else if he == 0 {
        if hm == 0 {
            f32::from_bits(hs)
        } else {
            let mut m = hm;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            f32::from_bits(hs | (((e + 127) as u32) << 23) | (m << 13))
        }
    } else {
        f32::from_bits(hs | ((he + 112) << 23) | (hm << 13))
    }
}

/// Exact IEEE-754 binary16 round-trip (`f32 -> f16 -> f32`) mirroring Metal `float(half(x))`.
#[inline]
pub(super) fn f32_to_f16_rtne(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

/// Exact CPU mirror of Wave 6L-1 Chunkwise WY (`k_gdn_conv_prep_w6g` + `k_gdn_pipe_recur_w6g`).
fn run_pipelined_gdn(case: &GdnCase) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (hk, hv, dk, dv, mc) = (case.hk, case.hv, case.dk, case.dv, case.mc);
    let (key, ch, gy, gproj) = (case.key(), case.ch(), case.gy(), case.gproj());
    let qscale = 1.0f32 / (dk as f32).sqrt();
    let n_chunks = mc.div_ceil(W6G_BT);
    let mut s = case.s_init.clone();
    let mut y = vec![0.0f32; mc * gy];
    let mut cs_out = vec![0.0f32; 3 * ch];

    for h in 0..hv {
        let kh = h / (hv / hk);
        let owns_kh = h % (hv / hk) == 0;
        let ea = bf16_to_f32(case.alog[h]).exp();
        let dtbh = bf16_to_f32(case.dtb[h]);
        for c in 0..n_chunks {
            let t0 = c * W6G_BT;
            let rem = W6G_BT.min(mc - t0);
            let mut pref = [0.0f32; W6G_BT];
            let mut rid = [0u32; W6G_BT];
            let mut b = [0.0f32; W6G_BT];
            let (mut acc_lg, mut acc_rid) = (0.0f32, 0u32);
            for r in 0..W6G_BT {
                if r < rem {
                    let t = t0 + r;
                    let a = case.proj[t * gproj + ch + gy + h];
                    let bv = case.proj[t * gproj + ch + gy + hv + h];
                    let lg = -ea * softplus(a + dtbh);
                    let is_zero = lg.exp() == 0.0f32;
                    if is_zero {
                        acc_rid += 1;
                    } else {
                        acc_lg += lg;
                    }
                    b[r] = 1.0f32 / (1.0f32 + (-bv).exp());
                }
                pref[r] = acc_lg;
                rid[r] = acc_rid;
            }
            let (pref_last, rid_last) = (pref[W6G_BT - 1], rid[W6G_BT - 1]);
            let glast = if rid_last == 0 {
                pref_last.exp()
            } else {
                0.0f32
            };
            let mut gp = [0.0f32; W6G_BT];
            let mut gs = [0.0f32; W6G_BT];
            for r in 0..rem {
                gp[r] = if rid[r] == 0 { pref[r].exp() } else { 0.0f32 };
                gs[r] = if rid[r] == rid_last {
                    (pref_last - pref[r]).exp()
                } else {
                    0.0f32
                };
            }
            let mut k_h = vec![0.0f32; W6G_BT * dk];
            let mut q_h = vec![0.0f32; W6G_BT * dk];
            let mut v_f = vec![0.0f32; W6G_BT * dv];
            for r in 0..rem {
                let t = t0 + r;
                let (mut sq, mut sk) = (0.0f32, 0.0f32);
                let mut qv = vec![0.0f32; dk];
                let mut kv = vec![0.0f32; dk];
                for d in 0..dk {
                    qv[d] = case.conv4_pf(t, kh * dk + d);
                    kv[d] = case.conv4_pf(t, key + kh * dk + d);
                    sq += qv[d] * qv[d];
                    sk += kv[d] * kv[d];
                }
                let rq = 1.0f32 / (sq + 1e-6f32).sqrt();
                let rk = 1.0f32 / (sk + 1e-6f32).sqrt();
                for d in 0..dk {
                    q_h[r * dk + d] = f32_to_f16_rtne(qv[d] * rq);
                    k_h[r * dk + d] = f32_to_f16_rtne(kv[d] * rk);
                }
                for dvr in 0..dv {
                    v_f[r * dv + dvr] = case.conv4_pf(t, 2 * key + h * dv + dvr) * b[r];
                }
            }
            // Per-8-row-block FP16 staging scale vv_sc[kb] = max(max|v| / 32768, 1) (prep step 6).
            let vv_sc: [f32; 4] = std::array::from_fn(|kb| {
                let blk = &v_f[kb * 8 * dv..(kb + 1) * 8 * dv];
                (blk.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 32768.0f32).max(1.0f32)
            });
            let v_h: Vec<f32> = v_f
                .iter()
                .enumerate()
                .map(|(i, &v)| f32_to_f16_rtne(v / vv_sc[i / (8 * dv)]))
                .collect();
            let mut mqk = [0.0f32; W6G_BT * W6G_BT];
            let mut m_mat = [0.0f32; W6G_BT * W6G_BT];
            for i in 0..W6G_BT {
                m_mat[i * W6G_BT + i] = 1.0f32;
                if i >= rem {
                    continue;
                }
                for j in 0..=i {
                    let dec = if rid[i] == rid[j] {
                        (pref[i] - pref[j]).exp()
                    } else {
                        0.0f32
                    };
                    let (mut qk, mut kk) = (0.0f32, 0.0f32);
                    for d in 0..dk {
                        qk += q_h[i * dk + d] * k_h[j * dk + d];
                        kk += k_h[i * dk + d] * k_h[j * dk + d];
                    }
                    mqk[i * W6G_BT + j] = f32_to_f16_rtne(qscale * dec * qk);
                    if j < i {
                        m_mat[i * W6G_BT + j] = b[i] * dec * kk;
                    }
                }
            }
            let mut t_f = [0.0f32; W6G_BT * W6G_BT];
            for col in 0..W6G_BT {
                t_f[col * W6G_BT + col] = 1.0f32;
                for row in (col + 1)..W6G_BT {
                    let mut sum = 0.0f32;
                    for k in col..row {
                        sum += m_mat[row * W6G_BT + k] * t_f[k * W6G_BT + col];
                    }
                    t_f[row * W6G_BT + col] = -sum;
                }
            }
            let t_h = t_f.map(f32_to_f16_rtne);
            let mut w_h = vec![0.0f32; W6G_BT * dk];
            let mut w_sc = [1.0f32; W6G_BT];
            let mut u_f32 = vec![0.0f32; W6G_BT * dv];
            for i in 0..W6G_BT {
                // W = w_rs * (f16(T * beta * G_pref / w_rs) @ K) in FP32 -> w_h = f16(W / w_sc), w_sc = max|W| / 1024.
                let tc: Vec<f32> = (0..=i)
                    .map(|k| t_f[i * W6G_BT + k] * (b[k] * gp[k]))
                    .collect();
                let w_rs = tc.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let t_inv = if w_rs >= f32::MIN_POSITIVE {
                    1.0f32 / w_rs
                } else {
                    0.0
                };
                let w_hat: Vec<f32> = (0..dk)
                    .map(|d| {
                        (0..=i)
                            .map(|k| f32_to_f16_rtne(tc[k] * t_inv) * k_h[k * dk + d])
                            .sum()
                    })
                    .collect();
                let wmax = w_hat.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                // Mirror: w_sc floored at FLT_MIN, w_inv = min(w_rs * 2^126, 1024 / wmax).
                let w_inv = if wmax > 0.0 {
                    (w_rs * 2.0f32.powi(126)).min(1024.0f32 / wmax)
                } else {
                    0.0
                };
                if wmax > 0.0 {
                    w_sc[i] = ((w_rs * wmax) / 1024.0f32).max(f32::MIN_POSITIVE);
                }
                for d in 0..dk {
                    w_h[i * dk + d] = f32_to_f16_rtne(w_hat[d] * w_inv);
                }
                for dvr in 0..dv {
                    let mut acc = 0.0f32;
                    for kb in 0..=(i / 8) {
                        let mut part = 0.0f32;
                        for k in (kb * 8)..((kb + 1) * 8).min(i + 1) {
                            part += t_h[i * W6G_BT + k] * v_h[k * dv + dvr];
                        }
                        acc += part * vv_sc[kb];
                    }
                    u_f32[i * dv + dvr] = acc;
                }
            }
            // Recurrence: per-SG s_sc and per-8-row v_sc matching k_gdn_pipe_recur_w6g.
            for dvr0 in (0..dv).step_by(8) {
                let mut smax = [0.0f32; 2];
                for dr in 0..8 {
                    let s_row = &s[(h * dv + dvr0 + dr) * dk..(h * dv + dvr0 + dr + 1) * dk];
                    for (half_i, sl) in s_row.chunks_exact(dk / 2).enumerate() {
                        for &v in sl {
                            smax[half_i] = smax[half_i].max(v.abs());
                        }
                    }
                }
                let s_sc = [
                    (smax[0] / 32768.0f32).max(1.0f32),
                    (smax[1] / 32768.0f32).max(1.0f32),
                ];
                let mut vn_f = [[0.0f32; W6G_BT]; 8];
                let mut vmax = 0.0f32;
                for dr in 0..8 {
                    let dvr = dvr0 + dr;
                    let s_row = &s[(h * dv + dvr) * dk..(h * dv + dvr + 1) * dk];
                    for r in 0..W6G_BT {
                        let (mut p0, mut p1) = (0.0f32, 0.0f32);
                        for d in 0..(dk / 2) {
                            p0 += f32_to_f16_rtne(s_row[d] / s_sc[0]) * w_h[r * dk + d];
                            p1 += f32_to_f16_rtne(s_row[dk / 2 + d] / s_sc[1])
                                * w_h[r * dk + dk / 2 + d];
                        }
                        let v = u_f32[r * dv + dvr] - (p0 * s_sc[0] + p1 * s_sc[1]) * w_sc[r];
                        vn_f[dr][r] = v;
                        vmax = vmax.max(v.abs());
                    }
                }
                let v_sc = (vmax / 32768.0f32).max(1.0f32);
                for dr in 0..8 {
                    let dvr = dvr0 + dr;
                    let s_row = &mut s[(h * dv + dvr) * dk..(h * dv + dvr + 1) * dk];
                    let vn_h: [f32; W6G_BT] =
                        std::array::from_fn(|r| f32_to_f16_rtne(vn_f[dr][r] / v_sc));
                    for r in 0..rem {
                        let (mut y0, mut y1) = (0.0f32, 0.0f32);
                        for d in 0..(dk / 2) {
                            y0 += f32_to_f16_rtne(s_row[d] / s_sc[0]) * q_h[r * dk + d];
                            y1 += f32_to_f16_rtne(s_row[dk / 2 + d] / s_sc[1])
                                * q_h[r * dk + dk / 2 + d];
                        }
                        let mut mv = 0.0f32;
                        for j in 0..=r {
                            mv += mqk[r * W6G_BT + j] * vn_h[j];
                        }
                        y[(t0 + r) * gy + h * dv + dvr] =
                            (y0 * s_sc[0] + y1 * s_sc[1]) * (qscale * gp[r]) + mv * v_sc;
                    }
                    for d in 0..dk {
                        let mut ds = 0.0f32;
                        for j in 0..W6G_BT {
                            ds += f32_to_f16_rtne(vn_h[j] * gs[j]) * k_h[j * dk + d];
                        }
                        s_row[d] = s_row[d] * glast + ds * v_sc;
                    }
                }
            }
        }
        for d in 0..dv {
            case.conv_roll_pf(&mut cs_out, 2 * key + h * dv + d);
        }
        if owns_kh {
            for d in 0..dk {
                case.conv_roll_pf(&mut cs_out, kh * dk + d);
                case.conv_roll_pf(&mut cs_out, key + kh * dk + d);
            }
        }
    }
    (y, s, cs_out)
}

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f32) / (u32::MAX as f32);
        lo + u * (hi - lo)
    }
}

fn make_case(hk: usize, hv: usize, dk: usize, dv: usize, mc: usize, seed: u64) -> GdnCase {
    let mut rng = Rng(seed);
    let key = hk * dk;
    let ch = 2 * key + hv * dv;
    let gy = hv * dv;
    let gproj = ch + gy + 2 * hv;
    let proj = (0..mc * gproj).map(|_| rng.f32(-1.5, 1.5)).collect();
    let cw = (0..4 * ch)
        .map(|_| f32_to_bf16_trunc(rng.f32(-0.5, 0.5)))
        .collect();
    let alog = (0..hv)
        .map(|_| f32_to_bf16_trunc(rng.f32(-2.0, 0.5)))
        .collect();
    let dtb = (0..hv)
        .map(|_| f32_to_bf16_trunc(rng.f32(-1.5, 1.5)))
        .collect();
    let cs_in = (0..3 * ch).map(|_| rng.f32(-1.2, 1.2)).collect();
    let s_init = (0..hv * dv * dk).map(|_| rng.f32(-0.4, 0.4)).collect();
    GdnCase {
        hk,
        hv,
        dk,
        dv,
        mc,
        proj,
        cw,
        alog,
        dtb,
        cs_in,
        s_init,
    }
}

fn assert_pipe_matches_baseline(case: &GdnCase, rel_tol: f32, label: &str) -> (f32, f32) {
    let (y_ref, s_ref, cs_ref) = run_baseline_gdn(case);
    let (y_got, s_got, cs_got) = run_pipelined_gdn(case);
    assert_eq!(y_ref.len(), y_got.len(), "{label}: y len");
    assert_eq!(s_ref.len(), s_got.len(), "{label}: s len");
    assert_eq!(cs_ref.len(), cs_got.len(), "{label}: cs_out len");
    let (mut max_y, mut mag_y) = (0.0f32, 0.0f32);
    for (i, (&a, &b)) in y_ref.iter().zip(&y_got).enumerate() {
        assert!(b.is_finite(), "{label}: y[{i}] non-finite ({b})");
        max_y = max_y.max((a - b).abs());
        mag_y = mag_y.max(a.abs());
    }
    let (mut max_s, mut mag_s) = (0.0f32, 0.0f32);
    for (i, (&a, &b)) in s_ref.iter().zip(&s_got).enumerate() {
        assert!(b.is_finite(), "{label}: S[{i}] non-finite ({b})");
        max_s = max_s.max((a - b).abs());
        mag_s = mag_s.max(a.abs());
    }
    for (i, (&a, &b)) in cs_ref.iter().zip(&cs_got).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: cs_out[{i}] not bit-exact ({a} vs {b})"
        );
    }
    let rel_y = max_y / mag_y.max(1e-12);
    let rel_s = max_s / mag_s.max(1e-12);
    assert!(rel_y < rel_tol, "{label}: rel_y={rel_y:e} >= {rel_tol:e}");
    assert!(rel_s < rel_tol, "{label}: rel_s={rel_s:e} >= {rel_tol:e}");
    (rel_y, rel_s)
}

#[test]
fn pipelined_gdn_matches_baseline_across_mc_and_head_ratios() {
    let mut worst_y = 0.0f32;
    let mut worst_s = 0.0f32;
    for &mc in &[1usize, 2, 3, 7, 12, 13, 31, 32, 33, 64, 100, 257] {
        for &(hk, hv) in &[(1usize, 2usize), (1, 3)] {
            let case = make_case(hk, hv, 128, 128, mc, (mc as u64) * 97 + hv as u64);
            let (dy, ds) = assert_pipe_matches_baseline(&case, 2e-3, &format!("mc={mc} hv={hv}"));
            worst_y = worst_y.max(dy);
            worst_s = worst_s.max(ds);
        }
    }
    eprintln!("wave6j GDN pipe CPU parity: worst_rel_y={worst_y:.3e} worst_rel_s={worst_s:.3e}");
    assert!(worst_y < 2e-3 && worst_s < 2e-3);
}

#[test]
fn pipelined_gdn_extreme_gates_beta_and_cross_chunk_chaining() {
    let (hk, hv, dk, dv, mc) = (1, 2, 128, 128, 67);
    let mut case = make_case(hk, hv, dk, dv, mc, 4242);
    let (ch, gy, gproj) = (case.ch(), case.gy(), case.gproj());
    case.alog[0] = f32_to_bf16_trunc(1.0);
    case.alog[1] = f32_to_bf16_trunc(-4.0);
    for t in 0..mc {
        case.proj[t * gproj + ch + gy + 0] = if t % 5 == 0 { 80.0 } else { -40.0 };
        case.proj[t * gproj + ch + gy + hv + 0] = match t % 3 {
            0 => -100.0,
            1 => 100.0,
            _ => 0.0,
        };
        case.proj[t * gproj + ch + gy + 1] = -50.0;
        case.proj[t * gproj + ch + gy + hv + 1] = 50.0;
    }
    assert_pipe_matches_baseline(&case, 2e-3, "extreme_gates_and_beta");

    let mut zcase = make_case(1, 2, 128, 128, 35, 999);
    zcase.alog[0] = f32_to_bf16_trunc(6.0);
    let (zgp, zch, zgy) = (zcase.gproj(), zcase.ch(), zcase.gy());
    for t in 0..35 {
        zcase.proj[t * zgp + zch + zgy] = if t == 5 || t == 31 { 500.0 } else { -1.0 };
    }
    assert_pipe_matches_baseline(&zcase, 2e-3, "hard_zero_decay_no_nan");

    // Cross-chunk chaining: mc=37 + mc=29 matches single 66-token baseline.
    let full = make_case(1, 2, 128, 128, 66, 7777);
    let (y_full, s_full, cs_full) = run_baseline_gdn(&full);
    let gp = full.gproj();
    let part_a = GdnCase {
        mc: 37,
        proj: full.proj[..37 * gp].to_vec(),
        cw: full.cw.clone(),
        alog: full.alog.clone(),
        dtb: full.dtb.clone(),
        cs_in: full.cs_in.clone(),
        s_init: full.s_init.clone(),
        ..full
    };
    let (y_a, s_a, cs_a) = run_pipelined_gdn(&part_a);
    let part_b = GdnCase {
        mc: 29,
        proj: full.proj[37 * gp..].to_vec(),
        cw: full.cw.clone(),
        alog: full.alog.clone(),
        dtb: full.dtb.clone(),
        cs_in: cs_a,
        s_init: s_a,
        ..full
    };
    let (y_b, s_b, cs_b) = run_pipelined_gdn(&part_b);
    let mut y_cat = y_a;
    y_cat.extend_from_slice(&y_b);
    let max_y = y_full
        .iter()
        .zip(&y_cat)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let mag_y = y_full.iter().map(|a| a.abs()).fold(0.0f32, f32::max);
    let max_s = s_full
        .iter()
        .zip(&s_b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let mag_s = s_full.iter().map(|a| a.abs()).fold(0.0f32, f32::max);
    assert!(
        max_y / mag_y.max(1e-12) < 2e-3 && max_s / mag_s.max(1e-12) < 2e-3,
        "chain: rel_y={:e} rel_s={:e}",
        max_y / mag_y.max(1e-12),
        max_s / mag_s.max(1e-12)
    );
    for (i, (&a, &b)) in cs_full.iter().zip(&cs_b).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "chain cs_out[{i}]");
    }
}

#[test]
fn ieee754_f16_and_exact_decay_and_overflow_cpu_regressions() {
    assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
    assert_eq!(f32_to_f16_rtne(65504.0), 65504.0);
    assert_eq!(f32_to_f16_bits(65519.0), 0x7bff);
    assert_eq!(f32_to_f16_bits(65520.0), 0x7c00);
    assert!(f32_to_f16_rtne(65520.0).is_infinite() && f32_to_f16_rtne(65520.0).is_sign_positive());
    assert_eq!(f32_to_f16_bits(65536.0), 0x7c00);
    assert!(f32_to_f16_rtne(65536.0).is_infinite());
    assert_eq!(f32_to_f16_bits(-65520.0), 0xfc00);
    assert!(
        f32_to_f16_rtne(-65536.0).is_infinite() && f32_to_f16_rtne(-65536.0).is_sign_negative()
    );
    assert!(f32_to_f16_rtne(f32::NAN).is_nan());

    // Major 4 CPU regression: zero k & v, S_init=1, alog=0, a+dtb=40 -> retained state matches exp(-40).
    let (hk, hv, dk, dv) = (1usize, 2usize, 128usize, 128usize);
    let (key, gy) = (hk * dk, hv * dv);
    let ch = 2 * key + gy;
    let gproj = ch + gy + 2 * hv;
    let mut proj = vec![0.0f32; gproj];
    for h in 0..hv {
        proj[ch + gy + h] = 40.0;
    }
    let decay_case = GdnCase {
        hk,
        hv,
        dk,
        dv,
        mc: 1,
        proj,
        cw: vec![0; 4 * ch],
        alog: vec![f32_to_bf16_trunc(0.0); hv],
        dtb: vec![f32_to_bf16_trunc(0.0); hv],
        cs_in: vec![0.0; 3 * ch],
        s_init: vec![1.0; hv * dv * dk],
    };
    let (_, s_ref, _) = run_baseline_gdn(&decay_case);
    let (_, s_got, _) = run_pipelined_gdn(&decay_case);
    let want = (-40.0f32).exp();
    assert!(
        (s_got[0] - want).abs() / want < 1e-5,
        "got={} want={want}",
        s_got[0]
    );
    assert!((s_got[0] - s_ref[0]).abs() / s_ref[0] < 1e-5);

    // Major 4 zero-gate reset CPU regression (exp(lg) == 0 mid-chunk -> finite exact reset, 0 NaN).
    let mut reset_case = make_case(hk, hv, dk, dv, 8, 0x40_0E5E7);
    reset_case.alog = vec![f32_to_bf16_trunc(6.0); hv];
    for t in [2usize, 5] {
        for h in 0..hv {
            reset_case.proj[t * gproj + ch + gy + h] = 500.0;
        }
    }
    assert_pipe_matches_baseline(&reset_case, 2e-3, "major4_zero_gate_reset_cpu");

    // Blocker 2 CPU regression: 2-token opposite unit keys, |v| = 32768, gates = 1 -> finite + parity.
    let mut cw_id = vec![0u16; 4 * ch];
    for c in 0..ch {
        cw_id[4 * c + 3] = f32_to_bf16_trunc(1.0);
    }
    let mut ov_proj = vec![0.0f32; 2 * gproj];
    for t in 0..2 {
        let kv = if t == 0 { 10.0 } else { -1.2784645 };
        for d in 0..key {
            ov_proj[t * gproj + d] = 1.0;
            ov_proj[t * gproj + key + d] = kv;
        }
        for d in 0..gy {
            ov_proj[t * gproj + 2 * key + d] = 32768.0;
        }
        for h in 0..hv {
            ov_proj[t * gproj + ch + gy + h] = -50.0;
            ov_proj[t * gproj + ch + gy + hv + h] = 50.0;
        }
    }
    let ov_case = GdnCase {
        hk,
        hv,
        dk,
        dv,
        mc: 2,
        proj: ov_proj,
        cw: cw_id,
        alog: vec![f32_to_bf16_trunc(0.0); hv],
        dtb: vec![f32_to_bf16_trunc(0.0); hv],
        cs_in: vec![0.0; 3 * ch],
        s_init: vec![0.0; hv * dv * dk],
    };
    assert_pipe_matches_baseline(&ov_case, 2e-3, "blocker2_2tok_v32768_cpu");

    // R2 Blocker 1 CPU regression: same fixture with cw=2 -> post-conv v = 65536 > FP16 max before u_out / v_sc.
    let two = f32_to_bf16_trunc(2.0);
    let cw2 = ov_case
        .cw
        .iter()
        .map(|&w| if w == 0 { 0 } else { two })
        .collect();
    let ov2 = GdnCase { cw: cw2, ..ov_case };
    assert_pipe_matches_baseline(&ov2, 2e-3, "r2_blocker1_cw2_v65536_cpu");

    // R2 Major 3 CPU regression: mc=1, lg=-18 (exp(-18) < FP16 min subnormal), beta=1, unit key e_0, V=0,
    // S_init=32768 along e_0 -> the decayed 32768*exp(-18) = 4.99e-4 must be removed (baseline residual ~0).
    let mut wd_proj = vec![0.0f32; gproj];
    wd_proj[key] = 1.0;
    for h in 0..hv {
        wd_proj[ch + gy + h] = 18.0;
        wd_proj[ch + gy + hv + h] = 50.0;
    }
    let mut wd_s = vec![0.0f32; hv * dv * dk];
    for row in 0..hv * dv {
        wd_s[row * dk] = 32768.0;
    }
    let wd_case = GdnCase {
        mc: 1,
        proj: wd_proj,
        alog: vec![f32_to_bf16_trunc(0.0); hv],
        s_init: wd_s,
        ..ov2
    };
    let (_, s_ref, _) = run_baseline_gdn(&wd_case);
    let (_, s_got, _) = run_pipelined_gdn(&wd_case);
    let worst = s_got
        .iter()
        .zip(&s_ref)
        .fold(0.0f32, |m, (&g, &r)| m.max((g - r).abs()));
    assert!(
        s_ref[0].abs() < 1e-6 && s_got[0].abs() < 1e-6 && worst < 1e-6,
        "R2 Major3 W decay retained: got={:e} ref={:e} worst={worst:e}",
        s_got[0],
        s_ref[0]
    );
}
