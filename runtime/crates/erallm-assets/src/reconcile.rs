//! Fail-closed reconciliation of **Manifest** tensor declarations against Safetensors headers.
//!
//! The **Manifest** is authoritative: every declared tensor must appear in exactly the declared
//! shard with the codec-implied keys, dtypes, shapes, `rate_n`, and ragged MoE `groups`, and every
//! Safetensors key must be claimed by some declaration. Shards are identified by their
//! normalized checkpoint-relative path, never by basename.

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path};

use erallm_format::{EncodedTensorSpec, FormatError, Manifest, Result, CODEC_AFFINE};

/// The only affine `scales` / `biases` dtype the Backends implement.
pub const AFFINE_SB_DTYPE: &str = "BF16";
pub use erallm_format::CODEC_RAW;

/// One Safetensors header entry keyed by tensor name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeaderEntry {
    /// Normalized checkpoint-relative shard path (see [`normalize_shard_path`]).
    pub shard: String,
    /// Safetensors dtype string (`"U16"`, `"F16"`, `"BF16"`, `"U32"`, ...).
    pub dtype: String,
    /// Tensor shape.
    pub shape: Vec<usize>,
}

/// Normalize a checkpoint-relative shard path to `/`-joined normal components.
///
/// Rejects empty, absolute, and parent-traversing paths.
pub fn normalize_shard_path(rel: &Path) -> Result<String> {
    let mut parts = Vec::new();
    for c in rel.components() {
        match c {
            Component::Normal(p) => parts.push(p.to_string_lossy().into_owned()),
            Component::CurDir => {}
            _ => {
                return Err(FormatError::Contract(format!(
                    "shard path `{}` must be a safe checkpoint-relative path",
                    rel.display()
                )));
            }
        }
    }
    if parts.is_empty() {
        return Err(FormatError::Contract("empty shard path".into()));
    }
    Ok(parts.join("/"))
}

/// Normalized checkpoint-relative key of an absolute shard path under `dir`.
pub fn shard_key(dir: &Path, path: &Path) -> Result<String> {
    let rel = path.strip_prefix(dir).map_err(|_| {
        FormatError::Contract(format!(
            "shard {} is outside checkpoint {}",
            path.display(),
            dir.display()
        ))
    })?;
    normalize_shard_path(rel)
}

struct Checker<'a> {
    headers: &'a HashMap<String, HeaderEntry>,
    claimed: HashSet<&'a str>,
}

impl<'a> Checker<'a> {
    fn expect(
        &mut self,
        key: &str,
        shard: &str,
        dtype: Option<&str>,
        shape: Option<&[usize]>,
    ) -> Result<()> {
        let Some((k, h)) = self.headers.get_key_value(key) else {
            return Err(FormatError::Contract(format!(
                "manifest declares `{key}` but no shard header carries it"
            )));
        };
        if !self.claimed.insert(k.as_str()) {
            return Err(FormatError::Contract(format!(
                "manifest claims physical tensor `{key}` more than once"
            )));
        }
        let want_shard = normalize_shard_path(Path::new(shard))?;
        if h.shard != want_shard {
            return Err(FormatError::Contract(format!(
                "`{key}` lives in shard `{}` but the manifest declares `{want_shard}`",
                h.shard
            )));
        }
        if let Some(dt) = dtype {
            if h.dtype != dt {
                return Err(FormatError::Contract(format!(
                    "`{key}` dtype {} != manifest-implied {dt}",
                    h.dtype
                )));
            }
        }
        if let Some(s) = shape {
            if h.shape != s {
                return Err(FormatError::Contract(format!(
                    "`{key}` shape {:?} != manifest-implied {s:?}",
                    h.shape
                )));
            }
        }
        Ok(())
    }

    fn trellis(
        &mut self,
        base: &str,
        shard: &str,
        lead: &[usize],
        dims: TrellisDims,
    ) -> Result<()> {
        let mut tr = lead.to_vec();
        tr.extend([dims.inn / 16, dims.out / 16, dims.rate_n]);
        let mut suh = lead.to_vec();
        suh.push(dims.inn);
        let mut svh = lead.to_vec();
        svh.push(dims.out);
        self.expect(&format!("{base}.trellis"), shard, Some("U16"), Some(&tr))?;
        self.expect(&format!("{base}.suh"), shard, Some("F16"), Some(&suh))?;
        self.expect(&format!("{base}.svh"), shard, Some("F16"), Some(&svh))
    }
}

#[derive(Clone, Copy)]
struct TrellisDims {
    out: usize,
    inn: usize,
    rate_n: usize,
}

fn need_shard<'s>(name: &str, t: &'s EncodedTensorSpec) -> Result<&'s str> {
    t.shard
        .as_deref()
        .ok_or_else(|| FormatError::Contract(format!("tensor `{name}` declares no shard")))
}

fn check_tensor(c: &mut Checker<'_>, name: &str, t: &EncodedTensorSpec) -> Result<()> {
    if t.codec == CODEC_RAW {
        let shard = need_shard(name, t)?;
        return c.expect(name, shard, t.dtype.as_deref(), Some(&t.shape));
    }
    if t.codec == CODEC_AFFINE {
        let shard = need_shard(name, t)?;
        let (Some(bits), Some(gs), Some((&cols, lead))) =
            (t.bits, t.group_size, t.shape.split_last())
        else {
            return Err(FormatError::Contract(format!(
                "affine tensor `{name}` lacks bits/group_size/shape"
            )));
        };
        let bits = usize::from(bits);
        let total_bits = cols.checked_mul(bits).ok_or_else(|| {
            FormatError::Contract(format!(
                "affine tensor `{name}`: cols {cols} * bits {bits} overflows usize"
            ))
        })?;
        if gs == 0 || cols % gs != 0 || total_bits % 32 != 0 {
            return Err(FormatError::Contract(format!(
                "affine tensor `{name}`: cols {cols} incompatible with bits {bits} / group_size {gs}"
            )));
        }
        let mut w = lead.to_vec();
        w.push(total_bits / 32);
        let mut sb = lead.to_vec();
        sb.push(cols / gs);
        c.expect(&format!("{name}.weight"), shard, Some("U32"), Some(&w))?;
        // Both Backends upload affine scales/biases as BF16 only (CUDA `scales_bf16`, Metal
        // strict BF16 guard); any other dtype fails closed here.
        c.expect(
            &format!("{name}.scales"),
            shard,
            Some(AFFINE_SB_DTYPE),
            Some(&sb),
        )?;
        return c.expect(
            &format!("{name}.biases"),
            shard,
            Some(AFFINE_SB_DTYPE),
            Some(&sb),
        );
    }
    // Trellis codecs: dense `[out, in]` with `rate_n`, or ragged MoE `[E, out, in]` with `groups`.
    if let Some(groups) = &t.groups {
        let &[experts, out, inn] = t.shape.as_slice() else {
            return Err(FormatError::Contract(format!(
                "ragged tensor `{name}` shape {:?} is not [experts, out, in]",
                t.shape
            )));
        };
        let total: usize = groups
            .iter()
            .try_fold(0usize, |acc, g| acc.checked_add(g.count))
            .ok_or_else(|| {
                FormatError::Contract(format!("ragged tensor `{name}`: group counts sum overflow"))
            })?;
        if total != experts {
            return Err(FormatError::Contract(format!(
                "ragged tensor `{name}`: group counts sum to {total} != {experts} experts"
            )));
        }
        // A single group may use the bare `<name>.{trellis,suh,svh}` layout without `.g0`.
        let bare = groups.len() == 1 && !c.headers.contains_key(&format!("{name}.g0.trellis"));
        for g in groups {
            let base = if bare {
                name.to_string()
            } else {
                format!("{name}.g{}", g.group_id)
            };
            let dims = TrellisDims {
                out,
                inn,
                rate_n: g.rate_n,
            };
            c.trellis(&base, &g.shard, &[g.count], dims)?;
        }
        return Ok(());
    }
    let shard = need_shard(name, t)?;
    let (&[out, inn], Some(rate_n)) = (t.shape.as_slice(), t.rate_n) else {
        return Err(FormatError::Contract(format!(
            "dense trellis tensor `{name}` needs shape [out, in] and rate_n (got {:?}, {:?})",
            t.shape, t.rate_n
        )));
    };
    c.trellis(name, shard, &[], TrellisDims { out, inn, rate_n })
}

/// Reconcile every **Manifest** tensor declaration with the Safetensors `headers` (two-way).
pub fn reconcile_headers(
    manifest: &Manifest,
    headers: &HashMap<String, HeaderEntry>,
) -> Result<()> {
    let mut c = Checker {
        headers,
        claimed: HashSet::new(),
    };
    for (name, t) in &manifest.tensors {
        check_tensor(&mut c, name, t)?;
    }
    if c.claimed.len() != headers.len() {
        let mut extra: Vec<&str> = headers
            .keys()
            .map(String::as_str)
            .filter(|k| !c.claimed.contains(k))
            .collect();
        extra.sort_unstable();
        extra.truncate(4);
        return Err(FormatError::Contract(format!(
            "{} shard tensor(s) are not declared by the manifest (e.g. {extra:?})",
            headers.len() - c.claimed.len()
        )));
    }
    Ok(())
}
