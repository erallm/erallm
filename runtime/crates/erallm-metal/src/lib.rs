//! L2 Apple Silicon Metal backend migrated verbatim from `q38c` (`eb9b8ce`).
//!
//! Preserves `Q38_HC2MMA_M1=0` default, `PREFILL_M=256`, 19 additive `*_pf` kernels, `MTP`,
//! and `Q4PLES1\0` compatibility with byte-for-byte identical MSL codegen. On non-macOS targets,
//! compiles cleanly as an unsupported-platform stub returning `RuntimeError::BackendUnavailable`.

// Required solely for `objc 0.2.7`'s `msg_send!` macro (`#[cfg(feature = "cargo-clippy")]`)
// inside verbatim migrated `q38c` Metal benchmark helpers on macOS.
#![cfg_attr(target_os = "macos", allow(unexpected_cfgs))]

pub mod backend;

#[cfg(target_os = "macos")]
pub use backend::MetalStepDevice;
pub use backend::{
    dump_msl_for_audit, dump_stq_msl_for_audit, factory, hc2mma_m1_enabled, prefill_m_max,
    DumpedMslFile, DEFAULT_PREFILL_M,
};

// Verbatim migrated `q38c` (`eb9b8ce`), `metalkern`, and `lmh38` modules (macOS only).
// Targeted `#[allow(...)]` is strictly scoped to these verbatim legacy trees so verified
// Metal kernel math and MSL emitters stay untouched.
#[cfg(target_os = "macos")]
const PFX: &str = eng::PFX;

#[cfg(target_os = "macos")]
#[allow(
    dead_code,
    unexpected_cfgs,
    unused_assignments,
    unused_imports,
    unused_mut,
    unused_parens,
    unused_qualifications,
    unused_variables,
    nonstandard_style,
    rust_2018_idioms,
    clippy::all,
    clippy::large_enum_variant,
    clippy::manual_while_let_some,
    clippy::needless_collect,
    clippy::redundant_clone,
    clippy::too_many_lines
)]
mod metalkern;

#[cfg(target_os = "macos")]
#[allow(
    dead_code,
    unexpected_cfgs,
    unused_assignments,
    unused_imports,
    unused_mut,
    unused_parens,
    unused_qualifications,
    unused_variables,
    nonstandard_style,
    rust_2018_idioms,
    clippy::all,
    clippy::large_enum_variant,
    clippy::manual_while_let_some,
    clippy::needless_collect,
    clippy::redundant_clone,
    clippy::too_many_lines
)]
mod lmh38;

#[cfg(target_os = "macos")]
#[allow(
    dead_code,
    unexpected_cfgs,
    unused_assignments,
    unused_imports,
    unused_mut,
    unused_parens,
    unused_qualifications,
    unused_variables,
    nonstandard_style,
    rust_2018_idioms,
    clippy::all,
    clippy::large_enum_variant,
    clippy::manual_while_let_some,
    clippy::needless_collect,
    clippy::redundant_clone,
    clippy::too_many_lines
)]
mod q38c;

#[cfg(target_os = "macos")]
use q38c::*;

#[cfg(test)]
mod tests;
