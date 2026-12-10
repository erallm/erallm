//! Safe Unix signal handling (`SIGINT` / `SIGTERM`) for graceful server shutdown.

use std::io;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Install `SIGINT` and `SIGTERM` handlers that flip the returned flag to `true`.
///
/// On non-Unix targets where POSIX signals are unavailable, returns an initially-false flag.
#[cfg(unix)]
pub fn install_shutdown_flag() -> io::Result<Arc<AtomicBool>> {
    let shutdown = Arc::new(AtomicBool::new(false));
    signal_hook::flag::register(signal_hook::consts::signal::SIGINT, Arc::clone(&shutdown))?;
    signal_hook::flag::register(signal_hook::consts::signal::SIGTERM, Arc::clone(&shutdown))?;
    Ok(shutdown)
}

/// Install a graceful-shutdown flag (no-op on non-Unix platforms).
#[cfg(not(unix))]
pub fn install_shutdown_flag() -> io::Result<Arc<AtomicBool>> {
    Ok(Arc::new(AtomicBool::new(false)))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;

    #[test]
    fn shutdown_flag_installs_and_starts_false() {
        let flag = install_shutdown_flag().expect("install signal handlers");
        assert!(!flag.load(Ordering::Acquire));
    }
}
