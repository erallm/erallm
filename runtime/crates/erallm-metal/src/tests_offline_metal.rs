//! Shared offline `xcrun metal` compiler helper for Metal shader hygiene tests.

use std::io;
use std::path::Path;
use std::process::{Command, Output};

/// Default compiler flags matching `check_hygiene.sh`.
pub(crate) const DEFAULT_FLAGS: &[&str] = &[
    "-std=metal3.2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fno-fast-math",
];

const PROBE_ARGS: &[&str] = &["-sdk", "macosx", "--find", "metal"];

fn probe_command() -> Command {
    let mut cmd = Command::new("xcrun");
    cmd.args(PROBE_ARGS);
    cmd
}

fn compile_command(src: &Path, flags: &[&str], out: &Path) -> Command {
    let mut cmd = Command::new("xcrun");
    cmd.args(["-sdk", "macosx", "metal"])
        .args(flags)
        .arg("-c")
        .arg(src)
        .arg("-o")
        .arg(out);
    cmd
}

fn run_with<F>(src: &Path, flags: &[&str], out: &Path, mut run: F) -> Option<(bool, String)>
where
    F: FnMut(&mut Command) -> io::Result<Output>,
{
    let probe = run(&mut probe_command()).ok()?;
    if !probe.status.success() {
        return None;
    }
    let compiled = run(&mut compile_command(src, flags, out)).ok()?;
    Some((
        compiled.status.success(),
        String::from_utf8_lossy(&compiled.stderr).into_owned(),
    ))
}

/// Run offline `xcrun metal` on `src` with ordered `flags` and output path `out`.
///
/// Returns `None` when the toolchain probe fails or either `xcrun` invocation fails to spawn,
/// preserving the existing `.ok()?` skip contract across callers.
pub(crate) fn compile_with(src: &Path, flags: &[&str], out: &Path) -> Option<(bool, String)> {
    run_with(src, flags, out, Command::output)
}

/// Run offline `xcrun metal` with [`DEFAULT_FLAGS`] and output `src.with_extension("air")`.
pub(crate) fn compile(src: &Path) -> Option<(bool, String)> {
    compile_with(src, DEFAULT_FLAGS, &src.with_extension("air"))
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::os::unix::process::ExitStatusExt;
    use std::process::ExitStatus;

    use super::*;

    fn status(code: i32) -> ExitStatus {
        ExitStatus::from_raw(code << 8)
    }

    fn output(code: i32, stderr: &[u8]) -> Output {
        Output {
            status: status(code),
            stdout: Vec::new(),
            stderr: stderr.to_vec(),
        }
    }

    fn argv(cmd: &Command) -> Vec<&OsStr> {
        cmd.get_args().collect()
    }

    #[test]
    fn builds_probe_and_compile_commands_with_exact_flag_order() {
        let probe = probe_command();
        assert_eq!(probe.get_program(), "xcrun");
        assert_eq!(argv(&probe), ["-sdk", "macosx", "--find", "metal"]);

        let src = Path::new("target/ref_audit/in.metal");
        let default_cmd = compile_command(src, DEFAULT_FLAGS, &src.with_extension("air"));
        assert_eq!(default_cmd.get_program(), "xcrun");
        assert_eq!(
            argv(&default_cmd),
            [
                "-sdk",
                "macosx",
                "metal",
                "-std=metal3.2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fno-fast-math",
                "-c",
                "target/ref_audit/in.metal",
                "-o",
                "target/ref_audit/in.air",
            ]
        );

        let custom_flags = ["-std=metal3.1", "-Wall", "-Werror", "-ferror-limit=0"];
        let custom_out = Path::new("target/ref_audit/in.metal3.1.air");
        let custom_cmd = compile_command(src, &custom_flags, custom_out);
        assert_eq!(
            argv(&custom_cmd),
            [
                "-sdk",
                "macosx",
                "metal",
                "-std=metal3.1",
                "-Wall",
                "-Werror",
                "-ferror-limit=0",
                "-c",
                "target/ref_audit/in.metal",
                "-o",
                "target/ref_audit/in.metal3.1.air",
            ]
        );
    }

    #[test]
    fn unavailable_when_probe_fails_or_either_spawn_errors() {
        let src = Path::new("target/ref_audit/in.metal");
        let out = Path::new("target/ref_audit/in.air");

        let mut calls = 0;
        let res = run_with(src, DEFAULT_FLAGS, out, |_| {
            calls += 1;
            Err(io::Error::new(io::ErrorKind::NotFound, "missing xcrun"))
        });
        assert_eq!((res, calls), (None, 1));

        let mut calls = 0;
        let res = run_with(src, DEFAULT_FLAGS, out, |_| {
            calls += 1;
            Ok(output(1, b"xcrun: error: unable to find utility\n"))
        });
        assert_eq!((res, calls), (None, 1));

        let mut calls = 0;
        let res = run_with(src, DEFAULT_FLAGS, out, |_| {
            calls += 1;
            if calls == 1 {
                Ok(output(0, b""))
            } else {
                Err(io::Error::new(io::ErrorKind::PermissionDenied, "spawn"))
            }
        });
        assert_eq!((res, calls), (None, 2));
    }

    #[test]
    fn compile_failure_returns_false_with_lossy_stderr() {
        let src = Path::new("target/ref_audit/bad.metal");
        let out = Path::new("target/ref_audit/bad.air");
        let mut seen = Vec::new();
        let res = run_with(src, DEFAULT_FLAGS, out, |cmd| {
            seen.push(
                argv(cmd)
                    .into_iter()
                    .map(OsStr::to_os_string)
                    .collect::<Vec<_>>(),
            );
            if seen.len() == 1 {
                Ok(output(0, b""))
            } else {
                Ok(output(1, b"bad.metal:1: error: boom\xff\n"))
            }
        });
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], ["-sdk", "macosx", "--find", "metal"]);
        assert_eq!(
            seen[1].last().map(AsRef::as_ref),
            Some(OsStr::new("target/ref_audit/bad.air"))
        );
        assert_eq!(
            res,
            Some((false, "bad.metal:1: error: boom\u{fffd}\n".into()))
        );
    }

    #[test]
    fn compile_success_returns_true_and_preserves_stderr() {
        let src = Path::new("target/ref_audit/ok.metal");
        let out = Path::new("target/ref_audit/ok.metal3.2.air");
        let flags = [
            "-std=metal3.2",
            "-Wall",
            "-Werror",
            "-Wextra",
            "-fno-fast-math",
        ];

        for stderr in [b"".as_slice(), b"warning: trailing note\n".as_slice()] {
            let mut calls = 0;
            let res = run_with(src, &flags, out, |_| {
                calls += 1;
                if calls == 1 {
                    Ok(output(0, b""))
                } else {
                    Ok(output(0, stderr))
                }
            });
            assert_eq!(calls, 2);
            assert_eq!(
                res,
                Some((true, String::from_utf8_lossy(stderr).into_owned()))
            );
        }
    }
}
