//! Safe checkpoint-relative path resolution (rejects traversal, absolute paths, and symlinks).

use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use crate::{FormatError, Result};

/// Validate that `rel` is a safe relative path under `dir`, contains no symlinks, and refers to a
/// regular file contained within `dir`.
pub(crate) fn validate_safe_relative_file(dir: &Path, rel: &str, label: &str) -> Result<PathBuf> {
    if rel.is_empty()
        || rel.contains('\0')
        || rel.contains('\\')
        || rel.starts_with('/')
        || rel.ends_with('/')
        || rel.contains("//")
        || rel
            .split('/')
            .any(|p| p.is_empty() || p == "." || p == "..")
    {
        return Err(FormatError::Contract(format!(
            "{label}: `{rel}` must be a safe relative filename"
        )));
    }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err(FormatError::Contract(format!(
            "{label}: `{rel}` must be a safe relative filename"
        )));
    }

    let mut cur = dir.to_path_buf();
    let mut n_components = 0usize;
    let mut last_is_file = false;
    for comp in rel_path.components() {
        match comp {
            Component::Normal(part) => {
                n_components += 1;
                cur.push(part);
                let meta = match fs::symlink_metadata(&cur) {
                    Ok(m) => m,
                    Err(err) if err.kind() == ErrorKind::NotFound => {
                        return Err(FormatError::Contract(format!(
                            "{label}: missing file `{rel}`"
                        )));
                    }
                    Err(err) => return Err(FormatError::Io(err)),
                };
                if meta.file_type().is_symlink() {
                    return Err(FormatError::Contract(format!(
                        "{label}: symlink forbidden in relative path `{rel}`"
                    )));
                }
                last_is_file = meta.file_type().is_file();
            }
            Component::ParentDir
            | Component::CurDir
            | Component::RootDir
            | Component::Prefix(_) => {
                return Err(FormatError::Contract(format!(
                    "{label}: `{rel}` must be a safe relative filename"
                )));
            }
        }
    }

    if n_components == 0 || !last_is_file {
        return Err(FormatError::Contract(format!(
            "{label}: `{rel}` must refer to an existing regular file"
        )));
    }

    let canon_dir = fs::canonicalize(dir)?;
    let canon_target = fs::canonicalize(&cur)?;
    if !canon_target.starts_with(&canon_dir) {
        return Err(FormatError::Contract(format!(
            "{label}: `{rel}` escapes checkpoint directory"
        )));
    }

    Ok(cur)
}
