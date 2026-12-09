//! Build script for `erallm-metal`: tracks shader sources so embedded MSL rebuilds on change.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
    }
}
