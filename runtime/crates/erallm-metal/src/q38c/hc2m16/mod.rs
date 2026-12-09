//! Parameterized hardware `simdgroup_float8x8` MMA8 (`M = 1..8`) and MMA16 (`M = 1..16`) HC2 `a8` (`nd` + `mo`) kernels.
//!
//! Replaces the untracked 125B-hardcoded `pipeline/kernels/q38_hc2_a8_mma8.metal` so BOTH
//! `Qwen3.8-Flash-Next` (`FD=2560, FH=10240, FLOW=320`) and `Qwen4-35B-A3B` (`FD=2048, FH=8192, FLOW=256`)
//! generate self-contained Metal 3.2 code with zero external `.metal` dependencies.
use std::fmt::Write;

pub const ND1: &str = "k_hc2_nd_a8_m1";
pub const MO1: &str = "k_hc2_mo_a8_m1";
pub const ND8: &str = "k_hc2_nd_a8_mma8";
pub const MO8: &str = "k_hc2_mo_a8_mma8";
pub const ND: &str = "k_hc2_nd_a8_mma16";
pub const MO: &str = "k_hc2_mo_a8_mma16";
pub const ND_PF: &str = "k_hc2_nd_a8_pf";
pub const MO_PF: &str = "k_hc2_mo_a8_pf";
/// Q38_HC2MMA16 (default on with Q38_HC2MMA=1): 8 < M <= 16 through the 16-column pair
pub fn on() -> bool {
    std::env::var("Q38_HC2MMA16")
        .map(|v| v != "0")
        .unwrap_or(true)
}

mod chk;
mod mma16;
mod mma8;
#[cfg(test)]
mod tests_wave6_hc;
#[cfg(test)]
mod tests_wave6_hc_cfg;
#[cfg(test)]
mod tests_wave6c_r1;
#[cfg(test)]
mod tests_wave6e3;
pub mod wave6_hc;
pub mod wave6_hc_cfg;
pub use chk::chk;
pub use mma16::{msl, msl_for};
pub use mma8::{msl_mma8, msl_mma8_for};
pub(crate) use wave6_hc_cfg::{w6c_mtp_gate, w6c_open_check, w6c_open_gate, w6c_preflight_stq};
