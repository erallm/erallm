//! Safe cross-platform shutdown signal handling (`SIGINT`/`SIGTERM` on Unix, console Ctrl+C /
//! close events via `SetConsoleCtrlHandler` on Windows).

use std::io;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Install `SIGINT` and `SIGTERM` handlers that flip the returned flag to `true`.
#[cfg(unix)]
pub fn install_shutdown_flag() -> io::Result<Arc<AtomicBool>> {
    let shutdown = Arc::new(AtomicBool::new(false));
    signal_hook::flag::register(signal_hook::consts::signal::SIGINT, Arc::clone(&shutdown))?;
    signal_hook::flag::register(signal_hook::consts::signal::SIGTERM, Arc::clone(&shutdown))?;
    Ok(shutdown)
}

/// Install Windows console control handlers (`CTRL_C`, `CTRL_BREAK`, `CTRL_CLOSE`, `CTRL_SHUTDOWN`)
/// that flip the returned flag to `true`.
///
/// Safe to invoke multiple times in the same process (e.g., across tests or restarts): the process
/// console handler is installed once and fans out to every registered flag.
#[cfg(windows)]
pub fn install_shutdown_flag() -> io::Result<Arc<AtomicBool>> {
    use std::sync::atomic::Ordering;
    use std::sync::{Mutex, OnceLock};

    static FLAGS: Mutex<Vec<Arc<AtomicBool>>> = Mutex::new(Vec::new());
    static INIT: OnceLock<Result<(), String>> = OnceLock::new();

    let init_res = INIT.get_or_init(|| {
        ctrlc::set_handler(|| {
            let flags = FLAGS
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for flag in flags.iter() {
                flag.store(true, Ordering::Release);
            }
        })
        .map_err(|err| err.to_string())
    });

    if let Err(msg) = init_res {
        return Err(io::Error::other(msg.clone()));
    }

    let shutdown = Arc::new(AtomicBool::new(false));
    let mut flags = FLAGS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    flags.push(Arc::clone(&shutdown));
    Ok(shutdown)
}

/// Install a graceful-shutdown flag (no-op on platforms without Unix signals or Windows console).
#[cfg(not(any(unix, windows)))]
pub fn install_shutdown_flag() -> io::Result<Arc<AtomicBool>> {
    Ok(Arc::new(AtomicBool::new(false)))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;

    #[test]
    fn shutdown_flag_installs_idempotently_and_starts_false() {
        let first = install_shutdown_flag().expect("install first signal handler");
        let second = install_shutdown_flag().expect("install second signal handler");
        assert!(!first.load(Ordering::Acquire));
        assert!(!second.load(Ordering::Acquire));
    }
}
