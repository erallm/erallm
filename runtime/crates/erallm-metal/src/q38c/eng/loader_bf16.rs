//! Recipe B raw dense (`CODEC_RAW`) matrices: detection, strict per-part metadata validation, and loading.
//!
//! A raw part is `{base}.weight` of rank 2 with no `.scales` / `.trellis`. Unlike affine parts there are no scales whose
//! shape could cross-check the split, so every caller states each part's exact `[N, K]` and every part is validated
//! (BF16 dtype, exact shape, exact payload bytes) before any arena allocation. A `31 + 33` row split of a `32 + 32`
//! pair or an HC weight larger than the fixed HC scratch is a load error, never a silent overrun.
use super::*;

/// Store metadata of one raw dense part (`{base}.weight`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawPartInfo<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub bytes: usize,
}

/// Validates every raw part against its exact expected `[N, K]` (row-major BF16) BEFORE allocation and returns the
/// row-concatenated `(sum N, K)`. All parts share one `K` (`K % 32 == 0`, the BF16 kernels' lane stride).
pub(crate) fn validate_raw_bf16_parts(
    parts: &[RawPartInfo<'_>],
    expected: &[(usize, usize)],
) -> Result<(usize, usize), String> {
    if parts.is_empty() || parts.len() != expected.len() {
        return Err(format!(
            "raw BF16: {} parts vs {} expected [N, K] shapes",
            parts.len(),
            expected.len()
        ));
    }
    let k = expected[0].1;
    if k == 0 || k % 32 != 0 {
        return Err(format!(
            "{}: raw BF16 K = {k} must be a positive multiple of 32",
            parts[0].name
        ));
    }
    let mut n = 0usize;
    for (p, &(en, ek)) in parts.iter().zip(expected) {
        if p.dtype != "BF16" {
            return Err(format!(
                "{}: raw dense dtype {} (expected BF16)",
                p.name, p.dtype
            ));
        }
        if ek != k || en == 0 {
            return Err(format!(
                "{}: expected [{en}, {ek}] does not share K = {k} (or N = 0)",
                p.name
            ));
        }
        if p.shape != [en, ek] {
            return Err(format!(
                "{}: shape {:?}, expected exactly [{en}, {ek}]",
                p.name, p.shape
            ));
        }
        let want = en
            .checked_mul(ek)
            .and_then(|e| e.checked_mul(2))
            .ok_or_else(|| format!("{}: [{en}, {ek}] BF16 byte size overflows", p.name))?;
        if p.bytes != want {
            return Err(format!(
                "{}: {} payload bytes, expected {want} ([{en}, {ek}] BF16)",
                p.name, p.bytes
            ));
        }
        n = n
            .checked_add(en)
            .ok_or_else(|| format!("{}: row count overflows", p.name))?;
    }
    n.checked_mul(k)
        .and_then(|e| e.checked_mul(2))
        .ok_or_else(|| format!("raw BF16 [{n}, {k}] byte size overflows"))?;
    Ok((n, k))
}

/// Validates every quantized (affine or FRT) part's resolved `(N, K)` against its exact expected
/// `[N, K]` shape before row-concatenating parts into one arena buffer.
pub(crate) fn validate_shaped_part_dims(
    kind: &str,
    parts: &[(&str, usize, usize)],
    expected: &[(usize, usize)],
) -> Result<(), String> {
    if parts.is_empty() || parts.len() != expected.len() {
        return Err(format!(
            "{kind}: {} parts vs {} expected [N, K] shapes",
            parts.len(),
            expected.len()
        ));
    }
    for (&(name, n, k), &(en, ek)) in parts.iter().zip(expected) {
        if (n, k) != (en, ek) {
            return Err(format!(
                "{name}: {kind} shape [{n}, {k}], expected exactly [{en}, {ek}]"
            ));
        }
    }
    Ok(())
}

/// Reject conflicting tensor families (e.g. simultaneous `.trellis`/`.suh`/`.svh` and `.weight`/`.scales`/`.biases`,
/// incomplete affine pairs `.scales` without `.biases` or `.biases` without `.scales`, or orphan affine aux without `.weight`).
pub(crate) fn check_tensor_family_conflict(
    base: &str,
    has_weight: bool,
    has_scales: bool,
    has_biases: bool,
    has_stq_any: bool,
) -> Result<(), String> {
    let has_aff_aux = has_scales || has_biases;
    if has_stq_any && (has_weight || has_aff_aux) {
        return Err(format!(
            "{base}: conflicting tensor families (STQ .trellis/.suh/.svh present alongside .weight/.scales/.biases)"
        ));
    }
    if has_scales != has_biases {
        return Err(format!(
            "{base}: incomplete affine companion pair (scales={has_scales}, biases={has_biases})"
        ));
    }
    if has_aff_aux && !has_weight {
        return Err(format!(
            "{base}: orphan affine .scales/.biases without .weight"
        ));
    }
    Ok(())
}

impl<'a> Loader<'a> {
    /// Fail closed if `st` mixes STQ and raw/affine companion suffixes or has an incomplete affine pair for `base`.
    pub(crate) fn assert_single_tensor_family_in(st: &Store, base: &str) {
        let has_weight = st.t.contains_key(&format!("{base}.weight"));
        let has_scales = st.t.contains_key(&format!("{base}.scales"));
        let has_biases = st.t.contains_key(&format!("{base}.biases"));
        let has_stq_any = st.t.contains_key(&format!("{base}.trellis"))
            || st.t.contains_key(&format!("{base}.suh"))
            || st.t.contains_key(&format!("{base}.svh"));
        if let Err(e) =
            check_tensor_family_conflict(base, has_weight, has_scales, has_biases, has_stq_any)
        {
            panic!("{e}");
        }
    }
    /// Fail closed if the selected store (overlay or base) mixes STQ and raw/affine companion suffixes for `base`.
    pub(crate) fn assert_single_tensor_family(&self, base: &str) {
        let wname = format!("{base}.weight");
        let st = self.src(&wname).0;
        Self::assert_single_tensor_family_in(st, base);
        if !std::ptr::eq(st, self.st) {
            Self::assert_single_tensor_family_in(self.st, base);
        }
    }
    /// `CODEC_RAW` dense matrix in the selected store: rank-2 `{base}.weight` with no `.scales` / `.biases` / `.trellis`.
    pub(crate) fn is_raw_dense(&self, base: &str) -> bool {
        let wname = format!("{base}.weight");
        let st = self.src(&wname).0;
        st.t.get(&wname).is_some_and(|i| i.shape.len() == 2)
            && !st.t.contains_key(&format!("{base}.scales"))
            && !st.t.contains_key(&format!("{base}.biases"))
            && !st.t.contains_key(&format!("{base}.trellis"))
    }
    /// Dense trunk projection stored as trellis-w15 STQ or raw BF16 (both load into [`StqM`] through [`Self::stq_mat`]).
    pub(crate) fn has_trunk(&self, base: &str) -> bool {
        self.has_stq(base) || self.is_raw_dense(base)
    }
    /// Row-concatenated raw BF16 parts (`[sum N][K]`, exact bytes) as a `bits == 16` [`M`]; `expected[i]` is part i's
    /// exact `[N, K]`, validated by [`validate_raw_bf16_parts`] before the arena allocation.
    pub(crate) fn raw_bf16_mat(
        &self,
        a: &mut Arena,
        parts: &[String],
        expected: &[(usize, usize)],
    ) -> M {
        let names: Vec<String> = parts.iter().map(|p| format!("{p}.weight")).collect();
        let infos: Vec<RawPartInfo<'_>> = names
            .iter()
            .map(|nm| {
                let i = self.info(nm);
                RawPartInfo {
                    name: nm,
                    dtype: &i.dtype,
                    shape: &i.shape,
                    bytes: i.end - i.start,
                }
            })
            .collect();
        let (n, k) = validate_raw_bf16_parts(&infos, expected).unwrap_or_else(|e| panic!("{e}"));
        let (o, d) = a.alloc(n * k * 2);
        let mut r0 = 0;
        for (nm, &(pn, _)) in names.iter().zip(expected) {
            self.read_into(nm, &mut d[r0 * k * 2..(r0 + pn) * k * 2]);
            r0 += pn;
        }
        M {
            q: o,
            sb: 0,
            n,
            k,
            bits: 16,
            gs: 0,
            sg: 0,
            fr: false,
        }
    }
    /// [`Self::mat`] for sites with known per-part `[N, K]` shapes: validates exact per-part `[N, K]`
    /// for both raw BF16 parts (via [`Self::raw_bf16_mat`]) and affine parts (before [`Self::mat`]).
    pub(crate) fn mat_shaped(
        &self,
        a: &mut Arena,
        parts: &[String],
        shapes: &[(usize, usize)],
        kslice: Option<usize>,
    ) -> M {
        for p in parts {
            self.assert_single_tensor_family(p);
        }
        if !parts.iter().any(|p| self.is_raw_dense(p)) {
            let actual: Vec<(&str, usize, usize)> = parts
                .iter()
                .map(|p| {
                    let (n, k, _, _) = self.meta(p, false);
                    (p.as_str(), n, k)
                })
                .collect();
            validate_shaped_part_dims("affine", &actual, shapes).unwrap_or_else(|e| panic!("{e}"));
            return self.mat(a, parts, false, kslice);
        }
        assert!(
            parts.iter().all(|p| self.is_raw_dense(p)),
            "{parts:?}: mixed raw BF16 / affine parts"
        );
        if let Some(w) = kslice {
            let k = shapes.first().map_or(0, |s| s.1);
            assert!(
                w == 1024 && k % w == 0,
                "{parts:?}: raw BF16 kslice {w} vs K {k}"
            );
        }
        self.raw_bf16_mat(a, parts, shapes)
    }
    /// [`Self::mat_any`] (3-bit route A first) with exact per-part `[N, K]` checks for raw BF16,
    /// FRT route-A overlays, and affine parts alike.
    pub(crate) fn mat_any_shaped(
        &self,
        a: &mut Arena,
        parts: &[String],
        shapes: &[(usize, usize)],
        kslice: Option<usize>,
    ) -> M {
        for p in parts {
            self.assert_single_tensor_family(p);
        }
        if parts.iter().any(|p| self.is_raw_dense(p)) {
            return self.mat_shaped(a, parts, shapes, kslice);
        }
        if !parts.is_empty() && parts.iter().all(|p| self.has3(p)) {
            let ov = &self.ov3.as_ref().unwrap().0;
            let pn = if ov.t.contains_key(&format!("{}.p4", parts[0])) {
                "p4"
            } else {
                "p3"
            };
            let actual: Vec<(&str, usize, usize)> = parts
                .iter()
                .map(|p| {
                    let ps = &self.info(&format!("{p}.{pn}")).shape;
                    assert!(
                        ps.len() == 3,
                        "{p}.{pn}: expected rank-3 FRT plane, got {ps:?}"
                    );
                    let k = ps[1]
                        .checked_mul(32)
                        .unwrap_or_else(|| panic!("{p}.{pn}: FRT K overflow"));
                    (p.as_str(), ps[2], k)
                })
                .collect();
            validate_shaped_part_dims("FRT", &actual, shapes).unwrap_or_else(|e| panic!("{e}"));
            return self.mat3(a, parts);
        }
        assert!(
            !parts.iter().any(|p| self.has3(p)),
            "{parts:?}: mixed 3-bit / 8-bit parts"
        );
        self.mat_shaped(a, parts, shapes, kslice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part<'a>(name: &'a str, dtype: &'a str, shape: &'a [usize]) -> RawPartInfo<'a> {
        RawPartInfo {
            name,
            dtype,
            shape,
            bytes: shape.iter().product::<usize>() * 2,
        }
    }

    #[test]
    fn raw_bf16_parts_accept_exact_shapes() {
        let (a, b) = ([32usize, 2048], [32usize, 2048]);
        let parts = [
            part("in_proj_a.weight", "BF16", &a),
            part("in_proj_b.weight", "BF16", &b),
        ];
        assert_eq!(
            validate_raw_bf16_parts(&parts, &[(32, 2048), (32, 2048)]),
            Ok((64, 2048))
        );
    }

    #[test]
    fn raw_bf16_parts_reject_bad_split_even_with_same_total() {
        let (a, b) = ([31usize, 2048], [33usize, 2048]);
        let parts = [
            part("in_proj_a.weight", "BF16", &a),
            part("in_proj_b.weight", "BF16", &b),
        ];
        let e = validate_raw_bf16_parts(&parts, &[(32, 2048), (32, 2048)]).unwrap_err();
        assert!(
            e.contains("in_proj_a.weight") && e.contains("[32, 2048]"),
            "{e}"
        );
    }

    #[test]
    fn raw_bf16_parts_reject_oversized_hc() {
        // 35B HC: down [hc_lr = 256, h = 8192], up [8192, 256]; one extra row would overrun the fixed HC scratch.
        let down = [257usize, 8192];
        let e = validate_raw_bf16_parts(
            &[part("input_mix_weight_down.weight", "BF16", &down)],
            &[(256, 8192)],
        )
        .unwrap_err();
        assert!(e.contains("expected exactly [256, 8192]"), "{e}");
        let up = [8192usize, 512];
        assert!(validate_raw_bf16_parts(
            &[part("input_mix_weight_up.weight", "BF16", &up)],
            &[(8192, 256)]
        )
        .is_err());
    }

    #[test]
    fn raw_bf16_parts_reject_bad_dtype_rank_and_bytes() {
        let s = [32usize, 2048];
        for dt in ["F16", "F32", "U32", "bf16"] {
            let e =
                validate_raw_bf16_parts(&[part("w.weight", dt, &s)], &[(32, 2048)]).unwrap_err();
            assert!(e.contains("expected BF16"), "{dt}: {e}");
        }
        let r3 = [1usize, 32, 2048];
        assert!(validate_raw_bf16_parts(&[part("w.weight", "BF16", &r3)], &[(32, 2048)]).is_err());
        let mut short = part("w.weight", "BF16", &s);
        short.bytes -= 2;
        let e = validate_raw_bf16_parts(&[short], &[(32, 2048)]).unwrap_err();
        assert!(e.contains("payload bytes"), "{e}");
        // K not a multiple of 32, mismatched K across parts, part-count mismatch
        let k33 = [32usize, 33];
        assert!(validate_raw_bf16_parts(&[part("w.weight", "BF16", &k33)], &[(32, 33)]).is_err());
        let (a, b) = ([32usize, 2048], [32usize, 1024]);
        assert!(validate_raw_bf16_parts(
            &[part("a.weight", "BF16", &a), part("b.weight", "BF16", &b)],
            &[(32, 2048), (32, 1024)]
        )
        .is_err());
        assert!(validate_raw_bf16_parts(&[part("w.weight", "BF16", &s)], &[]).is_err());
    }

    #[test]
    fn tensor_family_conflict_rejects_mixed_stq_and_raw_or_affine() {
        // Clean single families pass
        assert!(check_tensor_family_conflict("m", true, false, false, false).is_ok()); // raw
        assert!(check_tensor_family_conflict("m", true, true, true, false).is_ok()); // affine
        assert!(check_tensor_family_conflict("m", false, false, false, true).is_ok()); // STQ
                                                                                       // Simultaneous STQ (.trellis / .suh / .svh) and raw .weight or affine must fail closed
        assert!(check_tensor_family_conflict("m", true, false, false, true).is_err());
        assert!(check_tensor_family_conflict("m", true, true, true, true).is_err());
        assert!(check_tensor_family_conflict("m", false, true, true, true).is_err());
        // Incomplete affine companion pairs (e.g. raw .weight + orphan .biases or .scales) must fail closed
        assert!(check_tensor_family_conflict("m", true, false, true, false).is_err());
        assert!(check_tensor_family_conflict("m", true, true, false, false).is_err());
        // Orphan affine aux without .weight must fail closed
        assert!(check_tensor_family_conflict("m", false, true, true, false).is_err());
        assert!(check_tensor_family_conflict("m", false, false, true, false).is_err());
    }

    #[test]
    fn shaped_part_dims_reject_misplaced_ple_row_split_with_same_total() {
        let expected = [(8192, 2048), (2048, 2048)];
        assert!(validate_shaped_part_dims(
            "affine",
            &[("ple.key_proj", 8192, 2048), ("ple.value_proj", 2048, 2048)],
            &expected,
        )
        .is_ok());
        for kind in ["affine", "FRT"] {
            let err = validate_shaped_part_dims(
                kind,
                &[("ple.key_proj", 8128, 2048), ("ple.value_proj", 2112, 2048)],
                &expected,
            )
            .unwrap_err();
            assert!(err.contains("expected exactly [8192, 2048]"), "{err}");
        }
        assert!(validate_shaped_part_dims("affine", &[], &expected).is_err());
        assert!(
            validate_shaped_part_dims("affine", &[("ple.key_proj", 8192, 2048)], &expected)
                .is_err()
        );
    }
}
